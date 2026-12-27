//! The game paused while something else is in front of it, as a PS5's own overlay does for many
//! titles: PriSm5's panel (the advanced setting `pause_panel`, on), or another app's window
//! (`pause_focus`, off: a game on a second screen goes on). `DS_PAUSE_PANEL` and `DS_PAUSE_FOCUS`
//! (0 or 1) take precedence.
//!
//! The title's thread is held at its next frame boundary (`gpu::pace`: `sceAgcSuspendPoint`, or its
//! flip), where a PS5 suspends a title; its clock stands still and the mixer is silent meanwhile
//! (`time::stop_clock`), and the last picture is shown again for what lies over it. The title is
//! told nothing. Its other threads run on until they wait for the held one.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Duration;

static ON_PANEL: AtomicBool = AtomicBool::new(true);
static ON_FOCUS: AtomicBool = AtomicBool::new(false);
static UNFOCUSED: AtomicBool = AtomicBool::new(false);
/// The title's thread is held now.
static HELD: AtomicBool = AtomicBool::new(false);

/// The game's window has the keyboard, or no longer.
pub fn focus(has: bool) {
    UNFOCUSED.store(!has, Relaxed);
}

/// The settings read again from advanced.txt (with the panel's other rows, `shaderprog::reload`);
/// true when one changed.
pub fn reload() -> bool {
    let file = crate::hdr::advanced_file();
    let read = |s: &dsconfig::advanced::Setting, env: &str, on: &AtomicBool| {
        let chosen = file.as_ref().and_then(|f| s.chosen_in(f).map(str::to_string));
        let v = setting(std::env::var(env).ok().as_deref(), chosen.as_deref(), s.automatic);
        on.swap(v, Relaxed) != v
    };
    let panel = read(&dsconfig::advanced::PAUSE_PANEL, "DS_PAUSE_PANEL", &ON_PANEL);
    read(&dsconfig::advanced::PAUSE_FOCUS, "DS_PAUSE_FOCUS", &ON_FOCUS) || panel
}

fn setting(env: Option<&str>, chosen: Option<&str>, automatic: &str) -> bool {
    match env.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => chosen.unwrap_or(automatic) == "on",
    }
}

fn wanted_by(panel: bool, unfocused: bool, on_panel: bool, on_focus: bool) -> bool {
    panel && on_panel || unfocused && on_focus
}

fn wanted() -> bool {
    wanted_by(crate::panel::active(), UNFOCUSED.load(Relaxed), ON_PANEL.load(Relaxed), ON_FOCUS.load(Relaxed))
}

/// Whether the title is held now (its last picture is then shown again).
pub fn held() -> bool {
    HELD.load(Relaxed)
}

/// A frame boundary on a title's thread: returns once nothing asks for a pause.
pub fn boundary() {
    if !wanted() {
        return;
    }
    // (A second thread's boundary waits too; the first one stops and starts the clock.)
    let first = !HELD.swap(true, Relaxed);
    let t = std::time::Instant::now();
    if first {
        crate::hle::kernel::time::stop_clock(crate::hle::kernel::time::Stop::User);
        crate::info!("pause: the game is paused ({})", if crate::panel::active() { "the panel is open" } else { "another window is in front" });
    }
    while wanted() || !first && held() {
        std::thread::sleep(Duration::from_millis(5));
    }
    if first {
        crate::hle::kernel::time::run_clock(crate::hle::kernel::time::Stop::User);
        HELD.store(false, Relaxed);
        crate::info!("pause: the game goes on after {:.1} s", t.elapsed().as_secs_f64());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_cause_pauses_only_with_its_own_setting() {
        assert!(wanted_by(true, false, true, false));
        assert!(!wanted_by(true, false, false, true));
        assert!(wanted_by(false, true, false, true));
        assert!(!wanted_by(false, true, true, false), "another app in front: off by default");
        assert!(!wanted_by(false, false, true, true));
    }

    #[test]
    fn the_environment_wins_over_the_choice_and_the_choice_over_the_default() {
        assert!(setting(None, None, "on") && !setting(None, None, "off"));
        assert!(!setting(None, Some("off"), "on") && setting(None, Some("on"), "off"));
        assert!(!setting(Some("0"), Some("on"), "on") && setting(Some("1"), Some("off"), "off"));
    }
}
