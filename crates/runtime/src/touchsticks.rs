//! Two-finger touch-pad control and a copyable snapshot for the overlay.
//! Input processing publishes here; drawing never owns or advances input state.

use parking_lot::Mutex;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Finger {
    /// Position across the whole pad, left to right, in 0.0..=1.0.
    pub x: f32,
    /// Position down the whole pad, top to bottom, in 0.0..=1.0.
    pub y: f32,
    pub down: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub open: bool,
    /// Left stick / L2 first; right stick / R2 second.
    pub fingers: [Finger; 2],
}

impl State {
    pub const CLOSED: Self = Self {
        open: false,
        fingers: [
            Finger { x: 0.25, y: 0.5, down: false },
            Finger { x: 0.75, y: 0.5, down: false },
        ],
    };
}

impl Default for State {
    fn default() -> Self { Self::CLOSED }
}

static STATE: Mutex<State> = Mutex::new(State::CLOSED);

/// A consistent snapshot; positions are normalized to the complete 1920x943 pad.
/// The overlay shows it while open. Reading never changes contacts or their ids.
pub fn state() -> State { *STATE.lock() }
