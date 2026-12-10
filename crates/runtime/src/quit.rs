//! Ending a session at the player's word: the window closed (or ⌘Q). The main loop waits for
//! the save being written, if any, before it ends (`wait_for_saves`; saves are committed by
//! renames, `hle::libs::savedata`, so an end never breaks one, but a write still open would be
//! lost). (Until 2026-12-10 the port also added an Exit Game item to the title menu and a Save
//! and Quit to Desktop button to the SETTINGS screen; the port no longer adds content to the
//! game.)

use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// Set when the session should end: the main loop ends it.
pub static REQUESTED: AtomicBool = AtomicBool::new(false);

/// Before the session ends at the player's word (the window closed):
/// waits while the game has a save mounted (`savedata::saves_open`), and until none has been for
/// half a second (a save the game starts right after a settings screen closes), at most ten
/// seconds; a save still mounted then is an error line (its last change may be lost: the next
/// start recovers the save before it).
pub fn wait_for_saves() {
    let start = Instant::now();
    let mut quiet_since: Option<Instant> = None;
    let mut waited = false;
    loop {
        let open = crate::hle::libs::savedata::saves_open();
        if open > 0 {
            quiet_since = None;
            waited = true;
        } else {
            let q = *quiet_since.get_or_insert_with(Instant::now);
            if q.elapsed() >= Duration::from_millis(500) {
                break;
            }
        }
        if start.elapsed() >= Duration::from_secs(10) {
            if open > 0 {
                crate::error!("quit: {open} save(s) still open after 10 s; the session ends anyway (its last change may be lost)");
            }
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    if waited {
        crate::info!("quit: waited {} ms for the game's save to be written", start.elapsed().as_millis());
    }
}
