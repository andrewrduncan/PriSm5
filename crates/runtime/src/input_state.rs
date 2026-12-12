pub const BTN_L3: u32 = 0x2;
pub const BTN_R3: u32 = 0x4;
pub const BTN_OPTIONS: u32 = 0x8;
pub const BTN_UP: u32 = 0x10;
pub const BTN_RIGHT: u32 = 0x20;
pub const BTN_DOWN: u32 = 0x40;
pub const BTN_LEFT: u32 = 0x80;
pub const BTN_L2: u32 = 0x100;
pub const BTN_R2: u32 = 0x200;
pub const BTN_L1: u32 = 0x400;
pub const BTN_R1: u32 = 0x800;
pub const BTN_TRIANGLE: u32 = 0x1000;
pub const BTN_CIRCLE: u32 = 0x2000;
pub const BTN_CROSS: u32 = 0x4000;
pub const BTN_SQUARE: u32 = 0x8000;
pub const BTN_TOUCHPAD: u32 = 0x100000;
/// The touch pad's halves: marks beside `BTN_TOUCHPAD` that never reach the game (`devices`
/// takes them off and puts a finger on that half). The game gives each half a mode in its
/// settings (Left / Right TouchPad Mode: the Tool Belt, gestures, messages, photo mode) and tells
/// a click's half by the finger's place: a click with no finger did nothing (the Tool Belt from
/// every device's binding, a Discord report on 0.1.7, 2026-11-25).
pub const TOUCH_LEFT: u32 = 0x2000_0000;
pub const TOUCH_RIGHT: u32 = 0x4000_0000;
pub const TOUCH_SIDES: u32 = TOUCH_LEFT | TOUCH_RIGHT;
/// A click on the touch pad's left half (`touchpad`, `touchpad_l`) and on its right (`touchpad_r`).
pub const TOUCHPAD_L: u32 = BTN_TOUCHPAD | TOUCH_LEFT;
pub const TOUCHPAD_R: u32 = BTN_TOUCHPAD | TOUCH_RIGHT;
/// The controller shaken (`shake`): a mark that never reaches the game as a button; while it is
/// held the motion sensors report a shake (`devices::motion_of`). Titles ask for one in their
/// tutorials (a video showing the pad shaken, waiting for the accelerometer).
pub const SHAKE: u32 = 0x1000_0000;
/// The View button's place in `PAD_BUTTONS` (a PlayStation controller's touch pad click).
pub const PAD_VIEW: usize = 10;

/// Pad state in DS4 terms (sticks 0..255, centre 0x80; y grows downwards).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PadState {
    pub buttons: u32,
    pub lx: u8,
    pub ly: u8,
    pub rx: u8,
    pub ry: u8,
    pub l2: u8,
    pub r2: u8,
}

impl Default for PadState {
    fn default() -> Self {
        PadState { buttons: 0, lx: 0x80, ly: 0x80, rx: 0x80, ry: 0x80, l2: 0, r2: 0 }
    }
}

