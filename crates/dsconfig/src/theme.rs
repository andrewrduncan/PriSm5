//! PriSm5's look: the one palette of PriSm5 OS (`crates/os`, egui) and of everything the runtime
//! draws over a game (the in-game panel, the system dialogs' text box and save list, the
//! performance overlay, the shader progress). A colour is chosen here, by its role, never in the
//! element that draws it: a change here changes them all. (The HDR calibration screen's fields
//! are measured brightness levels, not colours of the look: they stay its own.)
//!
//! Colours are sRGB `[r, g, b]`; the OS turns them into egui's (`Color32::from_rgb`), the runtime
//! draws them as they are (`to_pq` turns them into an HDR10 frame's).

pub type Rgb = [u8; 3];

/// A card or dialog: the panel, the OS's dialogs, the overlays' boxes.
pub const BACK: Rgb = [22, 26, 34];
/// A card's edge, where one is drawn.
pub const EDGE: Rgb = [58, 66, 82];
/// A row or key not selected.
pub const ROW: Rgb = [32, 37, 48];
/// A rule between parts; a bar's empty track.
pub const LINE: Rgb = [46, 52, 64];
/// A button not lit; a key held down (Shift).
pub const BUTTON: Rgb = [48, 55, 70];
/// A text field's inside.
pub const FIELD: Rgb = [12, 14, 19];
/// The selection, a lit button, a bar's filled part (the PlayStation blue).
pub const ACCENT: Rgb = [0, 112, 209];
/// Text on the accent; a title.
pub const INK: Rgb = [255, 255, 255];
/// Body text.
pub const TEXT: Rgb = [214, 219, 228];
/// Secondary text: tabs not shown, notes (the OS's DIM).
pub const MUTED: Rgb = [170, 176, 190];
/// Hints, counts, captions.
pub const HINT: Rgb = [150, 158, 174];
/// A change not applied yet; a warning.
pub const CHANGED: Rgb = [255, 196, 92];
/// A done status.
pub const GOOD: Rgb = [130, 206, 160];
/// A problem.
pub const PROBLEM: Rgb = [255, 170, 150];

/// Rounded corners, in points at 1080 lines: a row's or a button's, and a card's.
pub const RADIUS: f32 = 10.0;
pub const CARD_RADIUS: f32 = 18.0;
