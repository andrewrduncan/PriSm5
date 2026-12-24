//! The mouse pointer over the game's window: hidden from the start and whenever the pad is used,
//! shown again when the mouse moves (or a button of it is pressed), and hidden after `IDLE`
//! without mouse movement in fullscreen. Outside the window, or with it in the background, the
//! pointer is the system's. Each platform's window asks `visible` and shows or hides it
//! (`platform::unix::window`, `gpu::vk::window` on Windows).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Fullscreen without mouse movement this long hides the pointer.
pub const IDLE: Duration = Duration::from_secs(3);

/// The pad was used after the mouse last moved (true from the start: a game is started with the
/// pointer hidden, until the mouse moves).
static PAD: AtomicBool = AtomicBool::new(true);
/// When the mouse last moved (ms since `epoch`).
static MOUSE_AT: AtomicU64 = AtomicU64::new(0);

fn epoch() -> Instant {
    static E: OnceLock<Instant> = OnceLock::new();
    *E.get_or_init(Instant::now)
}

/// The mouse moved, or one of its buttons or its wheel was used.
pub fn mouse_moved() {
    MOUSE_AT.store(epoch().elapsed().as_millis() as u64, Relaxed);
    PAD.store(false, Relaxed);
}

/// The pad was used (a button, a trigger, a stick past its dead zone: `input::note_device`).
pub fn pad_used() {
    PAD.store(true, Relaxed);
}

/// Whether the pointer shows: `over` the window's picture, the window `focused`, `fullscreen`.
pub fn visible(over: bool, focused: bool, fullscreen: bool) -> bool {
    let idle = epoch().elapsed().saturating_sub(Duration::from_millis(MOUSE_AT.load(Relaxed)));
    rule(over, focused, fullscreen, PAD.load(Relaxed), idle)
}

fn rule(over: bool, focused: bool, fullscreen: bool, pad: bool, idle: Duration) -> bool {
    !over || !focused || (!pad && !(fullscreen && idle >= IDLE))
}

#[cfg(test)]
mod tests {
    use super::{IDLE, rule};
    use std::time::Duration;

    #[test]
    fn the_pointer_hides_for_the_pad_and_shows_for_the_mouse() {
        let now = Duration::ZERO;
        assert!(!rule(true, true, false, true, now), "the pad in use (and at the start): hidden");
        assert!(rule(true, true, false, false, now), "the mouse moved: shown");
        assert!(rule(true, true, false, false, IDLE * 10), "windowed: shown however long it rests");
        assert!(!rule(true, true, true, false, IDLE), "fullscreen and resting: hidden");
        assert!(rule(true, true, true, false, IDLE / 2), "fullscreen, just moved: shown");
        assert!(rule(false, true, true, true, IDLE), "outside the window: the system's");
        assert!(rule(true, false, true, true, IDLE), "the window in the background: the system's");
    }
}
