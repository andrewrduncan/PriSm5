//! What the port draws over the game's picture, for the presenters: the system dialogs the PS5
//! itself would show (the text entry, `hle::libs::ime_dialog`; the save list,
//! `hle::libs::savedata`), the performance overlay (`perfhud`) and the port's Advanced Settings
//! panel (`panel`). Each is an opaque picture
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
    placed_layers(picture, hdr, true)
}

/// The layers as `layers` places them over a saved picture of `w`x`h` (`shot NAME shown`), in
/// display values: where the panel's buttons are on screen is left as it is.
pub fn shown_layers(w: u32, h: u32) -> Vec<Layer> {
    placed_layers((0, 0, w, h), false, false)
}

/// `layers`; `place`: the panel's place on screen is recorded (for its pointer).
fn placed_layers(picture: (u32, u32, u32, u32), hdr: bool, place: bool) -> Vec<Layer> {
    let (rx, ry, rw, rh) = picture;
    let mut out = Vec::new();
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
    // top left, its souls top right and its items bottom left).
    if let Some(pic) = crate::perfhud::picture(rh, hdr) {
        let margin = (rh / 90).max(6);
        if pic.w + 2 * margin <= rw && pic.h + 2 * margin <= rh {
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
    // The Advanced Settings panel, centred over the picture, over the rest.
    if let Some(p) = crate::panel::picture(rw, rh, hdr)
        && p.w <= rw
        && p.h <= rh
    {
        let (x, y) = (rx + (rw - p.w) / 2, ry + (rh - p.h) / 2);
        if place {
            crate::panel::placed(x, y);
        }
        out.push(Layer { name: "panel", key: p.key, w: p.w, h: p.h, px: Pixels::Box(p.px), x, y });
    }
    out
}

/// Draws `layers` over `rgba` (`w`x`h`, top-down RGBA8) as the presenters do: each opaque, at
/// 1:1, cut where it leaves the picture.
pub fn lay_over(rgba: &mut [u8], w: u32, h: u32, layers: &[Layer]) {
    for l in layers {
        let px = l.px();
        for row in 0..l.h.min(h.saturating_sub(l.y)) {
            let n = l.w.min(w.saturating_sub(l.x)) as usize;
            let src = &px[(row * l.w) as usize * 4..][..n * 4];
            let dst = &mut rgba[((l.y + row) * w + l.x) as usize * 4..][..n * 4];
            for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                d.copy_from_slice(&[s[2], s[1], s[0], 255]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A made-up layer of 3x2 BGRA pixels at (2, 1) over a 4x3 picture: its pixels go in as RGBA,
    /// opaque, and its column past the right edge is cut; the rest of the picture is untouched.
    #[test]
    fn a_layer_is_laid_over_a_saved_picture_where_it_is_shown() {
        let px: Vec<u8> = (0..6u8).flat_map(|i| [10 * i, 1, 2, 0]).collect();
        let l = Layer { name: "test", key: (0, 0), w: 3, h: 2, px: Pixels::Box(Arc::new(px)), x: 2, y: 1 };
        let mut rgba = vec![7u8; 4 * 3 * 4];
        lay_over(&mut rgba, 4, 3, &[l]);
        let at = |x: usize, y: usize| &rgba[(y * 4 + x) * 4..][..4];
        assert_eq!(at(2, 1), [2, 1, 0, 255]);
        assert_eq!(at(3, 1), [2, 1, 10, 255]);
        assert_eq!(at(2, 2), [2, 1, 30, 255]);
        assert_eq!(at(3, 2), [2, 1, 40, 255]);
        assert_eq!(at(1, 1), [7; 4]);
        assert_eq!(at(3, 0), [7; 4]);
        assert!(rgba[..4 * 4].iter().all(|&v| v == 7));
    }
}
