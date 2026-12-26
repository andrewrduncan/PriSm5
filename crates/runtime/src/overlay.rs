//! What the port draws over the game's picture, for the presenters: the system dialogs the PS5
//! itself would show (the text entry, `hle::libs::ime_dialog`; the save list,
//! `hle::libs::savedata`), the performance overlay (`perfhud`), the port's Advanced Settings
//! panel (`panel`), its HDR calibration screen (`hdr`) and the shader progress (`shaderprog`). Each is an opaque picture
//! (top-down BGRA8, display values; PQ values for HDR10 frames) placed in the picture as shown.
//! Both presenters draw these (`gpu::hal::metal::present`, `gpu::vk::present`'s `draw_layers`),
//! in order, each at 1:1.

use std::sync::{Arc, Mutex};

/// A picture to draw over the frame.
pub struct Layer {
    /// Which overlay (a presenter keeps one texture per name).
    pub name: &'static str,
    /// Changes whenever the pixels do.
    pub key: (u64, u64),
    pub w: u32,
    pub h: u32,
    px: Pixels,
    /// Its top-left corner in the target.
    pub x: u32,
    pub y: u32,
}

/// A layer's pixels, shared with where they were made (no copy each frame).
enum Pixels {
    Box(Arc<Vec<u8>>),
    Perf(Arc<crate::perfhud::Picture>),
}

impl Layer {
    /// The pixels: `w`x`h` top-down BGRA8, `w * 4` bytes a row.
    pub fn px(&self) -> &[u8] {
        match &self.px {
            Pixels::Box(v) => v,
            Pixels::Perf(p) => &p.px,
        }
    }
}

/// The `overlay test` control command's sample box is shown (tests of the presenters' overlays
/// without a game dialog open).
pub static TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn test_box() -> (u64, crate::textbox::Content) {
    let c = crate::textbox::Content {
        title: "Overlay test".into(),
        text: "PriSm5".into(),
        placeholder: "Name".into(),
        max_len: 16,
        caret: false,
        hint: "A sample of the system dialogs' box (the overlay test control command)".into(),
        keys: None,
        list: None,
    };
    (1, c)
}

/// The text box's last pixels: (generation, frame height, HDR) and the pixels.
static BOX: Mutex<Option<((u64, u32, bool), Arc<Vec<u8>>)>> = Mutex::new(None);

/// The layers over a frame shown at `picture` (x, y, w, h in the target); `hdr`: HDR10 values.
pub fn layers(picture: (u32, u32, u32, u32), hdr: bool) -> Vec<Layer> {
    let (rx, ry, rw, rh) = picture;
    let mut out = Vec::new();
    crate::hdr::note_frame_hdr(hdr);
    // The HDR calibration screen covers the picture, alone (`crate::hdr`).
    if let Some((key, px)) = crate::hdr::picture(rw, rh, hdr) {
        out.push(Layer { name: "hdr calibration", key, w: rw, h: rh, px: Pixels::Box(px), x: rx, y: ry });
        return out;
    }
    // The text entry's box, or the save list's: centred across the picture at 38% of its height.
    let test = TEST.load(std::sync::atomic::Ordering::Relaxed).then(test_box);
    if let Some((generation, content)) = crate::hle::libs::ime_dialog::overlay().or_else(crate::hle::libs::savedata::overlay).or(test) {
        let (w, h) = crate::textbox::size_for(rh, &content);
        if w <= rw && h <= rh {
            let key = (generation, rh, hdr);
            let mut g = BOX.lock().unwrap();
            let px = match g.as_ref() {
                Some((k, px)) if *k == key => px.clone(),
                _ => {
                    let (mut px, _, _) = crate::textbox::render(&content, rh);
                    if hdr {
                        crate::textbox::to_pq(&mut px, 203.0);
                    }
                    let px = Arc::new(px);
                    *g = Some((key, px.clone()));
                    px
                }
            };
            let x = rx + (rw - w) / 2;
            let y = (ry + rh * 38 / 100).saturating_sub(h / 2).max(ry);
            out.push(Layer { name: "text box", key: (generation, (rh as u64) << 1 | hdr as u64), w, h, px: Pixels::Box(px), x, y });
        }
    }
    // The performance overlay in the picture's bottom-right corner (the HUD keeps its health bar
    // top left, its souls top right and its items bottom left), the shader progress above it.
    let margin = (rh / 90).max(6);
    let mut bottom = ry + rh - margin;
    if let Some(pic) = crate::perfhud::picture(rh, hdr) {
        if pic.w + 2 * margin <= rw && pic.h + 2 * margin <= rh {
            bottom -= pic.h + margin;
            out.push(Layer {
                name: "performance overlay",
                key: (pic.generation, pic.frame as u64),
                w: pic.w,
                h: pic.h,
                x: rx + rw - margin - pic.w,
                y: ry + rh - margin - pic.h,
                px: Pixels::Perf(pic),
            });
        }
    }
    // The shader progress (`crate::shaderprog`): bottom right, above the performance overlay.
    if let Some(p) = crate::shaderprog::picture(rh, hdr)
        && p.w + 2 * margin <= rw
        && p.h + margin <= bottom.saturating_sub(ry)
    {
        out.push(Layer { name: "shader progress", key: p.key, w: p.w, h: p.h, x: rx + rw - margin - p.w, y: bottom - p.h, px: Pixels::Box(p.px.clone()) });
    }
    // The Advanced Settings panel, centred over the picture, over the rest.
    if let Some(p) = crate::panel::picture(rw, rh, hdr)
        && p.w <= rw
        && p.h <= rh
    {
        let (x, y) = (rx + (rw - p.w) / 2, ry + (rh - p.h) / 2);
        crate::panel::placed(x, y);
        out.push(Layer { name: "panel", key: p.key, w: p.w, h: p.h, px: Pixels::Box(p.px), x, y });
    }
    out
}
