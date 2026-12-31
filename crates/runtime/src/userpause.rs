//! The game paused while something else is in front of it, as a PS5's own overlay does for many
//! titles: PriSm5's panel (the advanced setting `pause_panel`, on), or another app's window
//! (`pause_focus`, off: a game on a second screen goes on). `DS_PAUSE_PANEL` and `DS_PAUSE_FOCUS`
//! (0 or 1) take precedence.
//!
//! The title's clock stands still and the mixer is silent from the vblank thread's next pass on
//! (`tick`, `time::stop_clock`), and the last picture is shown again for what lies over it. Its
//! thread is held when it comes to its next frame boundary (`boundary`, `gpu::pace`:
//! `sceAgcSuspendPoint`, or its flip), where a PS5 suspends a title: a frame under way is finished
//! first, which can take many seconds while shaders are made (GTA VI's opening, 2026-12-27: with
//! the clock stopped only at the boundary, the panel open for 15 s paused nothing). The title is
//! told nothing. Its other threads run on until they wait for the held one, or for the clock.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Duration;

static ON_PANEL: AtomicBool = AtomicBool::new(true);
static ON_FOCUS: AtomicBool = AtomicBool::new(false);
static UNFOCUSED: AtomicBool = AtomicBool::new(false);
/// The title's time stands still now.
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

/// Whether the game is paused now (its last picture is then shown again).
pub fn held() -> bool {
    HELD.load(Relaxed)
}

/// The vblank thread's, each pass: the title's time stops once a pause is asked for, and goes on
/// once nothing asks for one.
pub fn tick() {
    use crate::hle::kernel::time::{Stop, run_clock, stop_clock};
    static SINCE: parking_lot::Mutex<Option<std::time::Instant>> = parking_lot::Mutex::new(None);
    let want = wanted();
    if want == held() {
        return;
    }
    if want {
        stop_clock(Stop::User);
        *SINCE.lock() = Some(std::time::Instant::now());
        crate::info!("pause: the game is paused ({})", if crate::panel::active() { "the panel is open" } else { "another window is in front" });
    } else {
        run_clock(Stop::User);
        let t = SINCE.lock().take().map_or(0.0, |t| t.elapsed().as_secs_f64());
        crate::info!("pause: the game goes on after {t:.1} s");
    }
    HELD.store(want, Relaxed);
}

/// The vblank thread's, each pass after the ticks: reads the pad while the title is held under the
/// panel or by the shader preparation (`gpu::buildfirst`). Both see the pad only in the title's own
/// polls (`input::pad_state`), and a title that polls on the thread held at its frame boundary
/// (Ghost of Yotei) makes none: the panel could be opened but not used or closed. Where the title
/// polls on, a press still counts once (each poll swaps the buttons last seen).
pub fn poll_pad() {
    if held() && crate::panel::active() || crate::gpu::buildfirst::held() {
        let _ = crate::input::pad_state();
    }
}

/// A frame boundary on a title's thread: returns once nothing asks for a pause and the title's
/// time goes on.
pub fn boundary() {
    if !wanted() && !held() {
        return;
    }
    let t = std::time::Instant::now();
    while wanted() || held() {
        std::thread::sleep(Duration::from_millis(5));
    }
    crate::info!("pause: a thread of the title was held at its frame boundary for {:.1} s", t.elapsed().as_secs_f64());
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
