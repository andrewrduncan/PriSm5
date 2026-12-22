//! What `prism5-os` does without its window (what was the setup app's command line):
//!
//! - `--check <folder, .zar or .pkg>`: the game's check, said; exit 0 when it passes.
//! - `--convert <folder or .pkg> [--out <file.zar>] [--threads N] [--gdeflate]`: Convert to .zar (beside the game
//!   unless `--out` says where; checked byte for byte, the original kept); exit 0 done, 12 stopped
//!   by Ctrl+C, 1 failed.
//! - `--prepare <folder, .zar or .pkg> [--threads N] [--tour]`: the game's shaders prepared, as
//!   Prepare shaders does (its progress printed; its result kept for the page); exit 0 prepared,
//!   12 stopped (run again to resume), 1 failed.
//! - `--play <folder, .zar or .pkg>`: the game started as the home screen starts it (the same
//!   settings, saves and program), without the home screen, waited for; its exit code is this
//!   one's. Steam entries made by Add to Steam start games this way.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

pub fn check(args: &mut impl Iterator<Item = String>) -> ExitCode {
    let Some(dir) = args.next() else {
        eprintln!("--check needs a game folder, .zar archive or .pkg package");
        return ExitCode::from(2);
    };
    let c = setup_core::game::check(Path::new(&dir));
    println!("{}", c.text);
    if c.ok() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

/// `--convert <game folder or .pkg> [--out <file.zar>] [--threads N] [--gdeflate]`: Convert to .zar without the
/// window (`dsconfig::convert`), beside the game unless `--out` says where; its progress printed.
/// The game is checked first and the result printed. Exit 0 converted, 12 stopped (Ctrl+C; nothing
/// kept), 1 failed, 2 usage.
pub fn convert(args: &mut impl Iterator<Item = String>) -> ExitCode {
    use dsconfig::convert::{self as cv, Phase};
    let usage = || {
        eprintln!("usage: prism5-os --convert <game folder or .pkg> [--out <file.zar>] [--threads N] [--gdeflate]");
        ExitCode::from(2)
    };
    let (mut game, mut out, mut threads) = (None::<PathBuf>, None::<PathBuf>, cv::default_threads());
    let mut gdeflate = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gdeflate" => gdeflate = true,
            "--out" => match args.next() {
                Some(o) => out = Some(PathBuf::from(o)),
                None => return usage(),
            },
            "--threads" => match args.next().and_then(|n| n.parse().ok()).filter(|n| (1..=64).contains(n)) {
                Some(n) => threads = n,
                None => return usage(),
            },
            s if s.starts_with("--") => return usage(),
            _ if game.is_none() => game = Some(PathBuf::from(a)),
            _ => return usage(),
        }
    }
    let Some(game) = game else { return usage() };
    // (Checked first and its result said; a game that does not pass is still converted as it is,
    // since the conversion only copies its files.)
    let checked = setup_core::game::check(&game);
    println!("{}", checked.text);
    let src = match &checked.game {
        Ok(g) => g.source.clone(),
        Err(_) => match crate::library::source(&game) {
            Ok(s) => {
                println!("(It is converted as it is.)");
                s
            }
            Err(e) => {
                eprintln!("Nothing to convert: {e}.");
                return ExitCode::FAILURE;
            }
        },
    };
    if !cv::convertible(&src) {
        eprintln!("This game is a .zar archive already.");
        return ExitCode::FAILURE;
    }
    let out = out.unwrap_or_else(|| cv::zar_beside(src.path()));
    println!("Converting {} ({}) into {} with {threads} threads.", src.display(), src.kind(), out.display());
    let stop = setup_core::shaders::stop_on_signals();
    let last = std::sync::Mutex::new((None::<Phase>, std::time::Instant::now()));
    let started = std::time::Instant::now();
    let r = cv::convert_with_gdeflate(&src, &out, threads, gdeflate, &|phase, done, total| {
        let mut l = last.lock().unwrap();
        // (A line when a phase starts, then one every two seconds, and the last.)
        if l.0 != Some(phase) || l.1.elapsed().as_secs() >= 2 || done == total {
            let pct = if total > 0 { 100.0 * done as f64 / total as f64 } else { 100.0 };
            println!("[{:.0} s] {}: {} of {}, {pct:.0}%", started.elapsed().as_secs_f64(), phase.text(), setup_core::gb(done), setup_core::gb(total));
            *l = (Some(phase), std::time::Instant::now());
        }
        !stop.load(std::sync::atomic::Ordering::Relaxed)
    });
    match r {
        Ok(w) => {
            println!("Done in {:.0} s: {} ({} files, {} read, {} written), checked byte for byte against the original. The original was kept.", started.elapsed().as_secs_f64(), out.display(), w.files, setup_core::gb(w.bytes_in), setup_core::gb(w.bytes_out));
            ExitCode::SUCCESS
        }
        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
            eprintln!("Stopped; nothing of the archive was kept.");
            ExitCode::from(12)
        }
        Err(e) => {
            eprintln!("The conversion did not finish: {e}. Nothing of the archive was kept.");
            ExitCode::FAILURE
        }
    }
}

/// `--prepare <game> [--threads N] [--tour]`: Prepare shaders without the window, with the page's
/// choices unless given; exit 0 prepared, 12 stopped (Ctrl+C pauses; run again to resume), 1
/// failed.
pub fn prepare(args: &mut impl Iterator<Item = String>) -> ExitCode {
    use setup_core::shaders as sh;
    let paths = dsconfig::paths::Paths::current();
    if let Some(why) = setup_core::cachemove::problem(&paths) {
        eprintln!("{why} Open PriSm5 to wait for it or to use the default folder.");
        return ExitCode::FAILURE;
    }
    let mut options = sh::Options::load(&paths);
    let mut game = None::<PathBuf>;
    let mut before_play = false;
    let mut wait_all = false;
    let usage = || {
        eprintln!("usage: prism5-os --prepare <game folder, .zar or .pkg> [--threads N] [--tour] [--before-play [--wait-all]]");
        ExitCode::from(2)
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--threads" => match args.next().and_then(|n| n.parse().ok()).filter(|n| (1..=64).contains(n)) {
                Some(n) => options.threads = Some(n),
                None => return usage(),
            },
            "--tour" => options.tour = true,
            // (What Play does first: only when the sessions met shaders no preparation made, only
            // those, threads capped by free memory too, two minutes at most.)
            "--before-play" => before_play = true,
            // (With --before-play: no two-minute cap, all of it prepared; what Play's card does
            // when the player chooses Keep preparing. For measured pairs, MAIN 2026-12-22.)
            "--wait-all" => wait_all = true,
            s if s.starts_with("--") => return usage(),
            _ if game.is_none() => game = Some(PathBuf::from(a)),
            _ => return usage(),
        }
    }
    // (The game chosen in the setup app before 0.3, game.txt, when none is given.)
    let Some(dir) = game.or_else(|| paths.chosen_game()) else { return usage() };
    let dir = std::path::absolute(&dir).unwrap_or(dir);
    let checked = setup_core::game::check(&dir);
    let game = match checked.game {
        Ok(g) => g,
        Err(_) => {
            eprintln!("{}", checked.text);
            return ExitCode::FAILURE;
        }
    };
    if options.tour && !sh::tour_offered(&game) {
        eprintln!("This game has no level tour here; preparing without it.");
    }
    let cfg = crate::config::Config::load(&paths);
    let (game_paths, mut request) = match cfg.preparation(&paths, &dir, &game, &options) {
        Ok(r) => r,
        Err(e) => { eprintln!("{e}"); return ExitCode::FAILURE; }
    };
    if before_play {
        let t = std::time::Instant::now();
        let wants = sh::play_wants_preparing(&game_paths, &request.program);
        println!("Before play: {} ({:.3} ms to decide).", if wants { "the last sessions met shaders no preparation made" } else { "nothing to prepare" }, t.elapsed().as_secs_f64() * 1e3);
        if !wants {
            return ExitCode::SUCCESS;
        }
        request.recorded_only = true;
        request.tour = false;
        request.threads = sh::memory_threads(request.threads);
    }
    let build_stamp = sh::build_stamp(&request.program);
    println!("Preparing shaders for {} with {} threads{}.", game.id, request.threads, if request.tour { " and the level tour" } else { "" });
    let stop_asked = sh::stop_on_signals();
    let mut job = match sh::Job::start(&game_paths, request, || {}) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("Could not start preparing: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (mut eta, mut stage, mut last_line) = (sh::Eta::default(), String::new(), String::new());
    let mut tick = std::time::Instant::now();
    let (code, stderr) = loop {
        if let Some(end) = job.ended() {
            break end;
        }
        if before_play {
            if !wait_all && job.started.elapsed() >= std::time::Duration::from_secs(120) && !job.stopping() {
                println!("Two minutes: stopping, as Play does.");
                job.stop(&game_paths);
            }
            job.enforce_stop(std::time::Duration::from_secs(5));
        }
        if stop_asked.load(std::sync::atomic::Ordering::Relaxed) && !job.stopping() {
            println!("Stopping: the programs being compiled finish; preparing again resumes.");
            job.stop(&game_paths);
        }
        // (A quarter-second wait for a stop, a line every two seconds.)
        std::thread::sleep(std::time::Duration::from_millis(250));
        if tick.elapsed().as_secs() < 2 {
            continue;
        }
        tick = std::time::Instant::now();
        let Some(p) = sh::read_progress(&game_paths, &job.request.title_id) else { continue };
        let (done, all) = p.measure.filter(|m| m.1 > 0).unwrap_or((p.done, p.all));
        if p.stage != stage {
            eta = sh::Eta::default();
            stage = p.stage.clone();
        }
        let t = job.started.elapsed().as_secs_f64();
        eta.push(t, done, all);
        let left = eta.left().map_or(String::new(), |s| format!(", about {} left", sh::duration_text(s)));
        let line = format!("{} (step {} of {}): {} of {}, {:.0}%{left}", sh::stage_text(&p.stage), p.step, p.steps, p.done, p.all, 100.0 * p.fraction());
        if line != last_line {
            println!("[{}] {line}", sh::duration_text(t));
            last_line = line;
        }
    };
    let run = job.finish(&game_paths, code, &stderr);
    let _ = run.save(&paths, &build_stamp);
    if run.result == sh::Result_::Prepared {
        let _ = sh::note_prepared_build(&game_paths, &job.request.program);
    }
    println!("{}", run.text());
    match run.result {
        sh::Result_::Prepared => ExitCode::SUCCESS,
        sh::Result_::Stopped => ExitCode::from(12),
        sh::Result_::Failed(_) => ExitCode::FAILURE,
    }
}

/// `--play <game>`: the game started as the home screen starts it and waited for.
pub fn play(args: &mut impl Iterator<Item = String>) -> ExitCode {
    let Some(path) = args.next() else {
        eprintln!("--play needs a game folder, .zar archive or .pkg package");
        return ExitCode::from(2);
    };
    // (The game runs in the program's folder: a path from the folder this was started in is made
    // whole first.)
    let path = std::path::absolute(&path).unwrap_or_else(|_| PathBuf::from(&path));
    let paths = dsconfig::paths::Paths::current();
    // (A recorded shader cache folder that is not there is never replaced in silence: PriSm5 OS's
    // window asks about it.)
    if let Some(why) = setup_core::cachemove::problem(&paths) {
        return not_played(&format!("{why} Open PriSm5 to wait for it or to use the default folder."));
    }
    let cfg = crate::config::Config::load(&paths);
    let e = crate::library::read_metadata(&path);
    if let Some(p) = &e.problem {
        return not_played(&format!("{} cannot be started: {p}", e.title));
    }
    if e.id.is_empty() || !dsconfig::owned::Owned::load(&paths, &e.id).game {
        return not_played(&format!("{}: say in PriSm5 (the game's options) that you own this game first.", e.title));
    }
    match crate::launch::start(&cfg, &paths, &e, false, false) {
        Ok(mut child) => {
            let code = child.wait().ok().and_then(|s| s.code());
            exit_code(code)
        }
        Err(e) => not_played(&e),
    }
}

/// The game's exit code as this program's: 0 only for 0. (A Windows crash's code, 0xC0000005, is
/// negative; a game ended by a signal has none.)
fn exit_code(code: Option<i32>) -> ExitCode {
    ExitCode::from(code.and_then(|c| u8::try_from(c).ok()).unwrap_or(1))
}

/// Why the game was not started, said where the player sees it: in a message box when Steam or
/// Windows started this (nothing shows what is printed then).
fn not_played(why: &str) -> ExitCode {
    eprintln!("{why}");
    if cfg!(windows) || setup_core::steam::started_by_steam() {
        rfd::MessageDialog::new().set_level(rfd::MessageLevel::Warning).set_title(crate::TITLE).set_description(why).show();
    }
    ExitCode::FAILURE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_crash_is_not_a_success() {
        let is = |c: Option<i32>, n: u8| format!("{:?}", exit_code(c)) == format!("{:?}", ExitCode::from(n));
        assert!(is(Some(0), 0) && is(Some(3), 3) && is(Some(255), 255));
        assert!(is(Some(0xC000_0005u32 as i32), 1) && is(Some(256), 1) && is(None, 1));
    }
}
