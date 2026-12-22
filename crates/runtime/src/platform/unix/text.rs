//! Host font rasterization for the IME and keyboard/mouse prompt labels. No game font data.
use std::sync::OnceLock;

fn font() -> Option<&'static fontdue::Font> {
    static FONT: OnceLock<Option<fontdue::Font>> = OnceLock::new();
    FONT.get_or_init(|| {
        let path = std::env::var_os("DS_LINUX_FONT")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                let out = std::process::Command::new("fc-match")
                    .args(["-f", "%{file}", "sans"])
                    .output()
                    .ok()?;
                out.status
                    .success()
                    .then(|| std::path::PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()))
            })
            .or_else(|| {
                // Common sans fonts where `fc-match` is missing (macOS has no fontconfig).
                [
                    "/usr/share/fonts/TTF/DejaVuSans.ttf",
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
                    "/System/Library/Fonts/Supplemental/Arial.ttf",
                    "/System/Library/Fonts/Supplemental/Verdana.ttf",
                ]
                .iter()
                .map(std::path::PathBuf::from)
                .find(|p| p.is_file())
            })
            .unwrap_or_else(|| "/usr/share/fonts/TTF/DejaVuSans.ttf".into());
        match std::fs::read(&path)
            .ok()
            .and_then(|data| fontdue::Font::from_bytes(data, fontdue::FontSettings::default()).ok())
        {
            Some(f) => {
                crate::info!("overlay font: {}", path.display());
                Some(f)
            }
            None => {
                crate::warn!(
                    "overlay font unavailable: {}; set DS_LINUX_FONT to a TTF/OTF file",
                    path.display()
                );
                None
            }
        }
    })
    .as_ref()
}

pub fn width(text: &str, size: f32) -> f32 {
    font().map_or(0.0, |f| {
        text.chars().map(|c| f.metrics(c, size).advance_width).sum()
    })
}

/// Coverage fitted to a rectangle, centered on a fixed canvas. Positions are physical pixels.
pub fn mask(text: &str, w: usize, h: usize, rect: (f32, f32, f32, f32)) -> Option<Vec<u8>> {
    let f = font()?;
    let (cx, cy, max_w, max_h) = rect;
    let mut size = max_h.max(1.0);
    let advance = |size| {
        text.chars()
            .map(|c| f.metrics(c, size).advance_width)
            .sum::<f32>()
    };
    let width = advance(size);
    if width > max_w {
        size *= max_w / width;
    }
    let metrics = f.horizontal_line_metrics(size)?;
    let mut x = cx - advance(size) / 2.0;
    let baseline = cy + (metrics.ascent + metrics.descent) / 2.0;
    let mut out = vec![0; w * h];
    for ch in text.chars() {
        let (m, bitmap) = f.rasterize(ch, size);
        let left = x.round() as i32 + m.xmin;
        let top = baseline.round() as i32 - m.ymin - m.height as i32;
        for y in 0..m.height {
            for col in 0..m.width {
                let (dx, dy) = (left + col as i32, top + y as i32);
                if dx >= 0 && dx < w as i32 && dy >= 0 && dy < h as i32 {
                    let p = &mut out[dy as usize * w + dx as usize];
                    *p = (*p).max(bitmap[y * m.width + col]);
                }
            }
        }
        x += m.advance_width;
    }
    Some(out)
}

pub struct Canvas {
    pub pixels: Vec<u8>,
    pub w: usize,
    pub h: usize,
    pub scale: f32,
}
impl Canvas {
    pub fn fill(&mut self, rect: (f32, f32, f32, f32), color: [u8; 3]) {
        let (x, y, w, h) = rect;
        let (a, b, c, d) = (
            (x * self.scale) as usize,
            (y * self.scale) as usize,
            ((x + w) * self.scale) as usize,
            ((y + h) * self.scale) as usize,
        );
        for y in b.min(self.h)..d.min(self.h) {
            for x in a.min(self.w)..c.min(self.w) {
                self.pixels[(y * self.w + x) * 4..(y * self.w + x) * 4 + 4]
                    .copy_from_slice(&[color[2], color[1], color[0], 255]);
            }
        }
    }
    /// `fill` with corners rounded to `radius` (points), their edge blended into what is there.
    pub fn fill_round(&mut self, rect: (f32, f32, f32, f32), radius: f32, color: [u8; 3]) {
        let s = self.scale;
        let (x0, y0, x1, y1) = (rect.0 * s, rect.1 * s, (rect.0 + rect.2) * s, (rect.1 + rect.3) * s);
        let r = (radius * s).min((x1 - x0) / 2.0).min((y1 - y0) / 2.0).max(0.0);
        for py in (y0.max(0.0) as usize)..(y1.min(self.h as f32).ceil() as usize) {
            for px in (x0.max(0.0) as usize)..(x1.min(self.w as f32).ceil() as usize) {
                // (The pixel's centre: its distance past the rounded corner's circle.)
                let (cx, cy) = (px as f32 + 0.5, py as f32 + 0.5);
                let dx = (x0 + r - cx).max(cx - (x1 - r)).max(0.0);
                let dy = (y0 + r - cy).max(cy - (y1 - r)).max(0.0);
                let edge = if dx > 0.0 && dy > 0.0 { (dx * dx + dy * dy).sqrt() - r } else { (x0 - cx).max(cx - x1).max(y0 - cy).max(cy - y1) };
                let cover = (0.5 - edge).clamp(0.0, 1.0);
                if cover <= 0.0 {
                    continue;
                }
                let i = (py * self.w + px) * 4;
                for (k, ch) in [color[2], color[1], color[0]].into_iter().enumerate() {
                    let old = self.pixels[i + k] as f32;
                    self.pixels[i + k] = (old + (ch as f32 - old) * cover).round() as u8;
                }
                self.pixels[i + 3] = 255;
            }
        }
    }
    pub fn text(&mut self, text: &str, rect: (f32, f32, f32, f32), color: [u8; 3]) {
        let (x, y, w, h) = rect;
        if let Some(mask) = mask(
            text,
            self.w,
            self.h,
            (
                (x + w / 2.0) * self.scale,
                (y + h / 2.0) * self.scale,
                w * self.scale,
                h * self.scale,
            ),
        ) {
            for (p, a) in self.pixels.chunks_exact_mut(4).zip(mask) {
                for i in 0..3 {
                    p[i] = ((p[i] as u32 * (255 - a as u32) + color[2 - i] as u32 * a as u32) / 255)
                        as u8;
                }
            }
        }
    }
}

/// Where a label sits in its rectangle.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Align {
    Left,
    Center,
    Right,
}

impl Canvas {
    /// `text` at `size` design units (shrunk to fit the width), aligned in `rect` (design units)
    /// and centred on its height; each glyph is blended where it falls (no mask of the whole
    /// canvas: a panel of many labels draws in a few milliseconds at 4K).
    pub fn label(&mut self, text: &str, rect: (f32, f32, f32, f32), size: f32, color: [u8; 3], align: Align) {
        let Some(f) = font() else { return };
        if text.is_empty() {
            return;
        }
        let s = self.scale;
        let (x, y, w, h) = (rect.0 * s, rect.1 * s, rect.2 * s, rect.3 * s);
        let mut px = (size * s).max(1.0);
        let advance = |px: f32| text.chars().map(|c| f.metrics(c, px).advance_width).sum::<f32>();
        let mut tw = advance(px);
        if tw > w && tw > 0.0 {
            px *= w / tw;
            tw = advance(px);
        }
        let Some(m) = f.horizontal_line_metrics(px) else { return };
        let mut pen = match align {
            Align::Left => x,
            Align::Center => x + (w - tw) / 2.0,
            Align::Right => x + w - tw,
        };
        let baseline = (y + h / 2.0 + (m.ascent + m.descent) / 2.0).round() as i32;
        for ch in text.chars() {
            let (gm, bitmap) = f.rasterize(ch, px);
            let left = pen.round() as i32 + gm.xmin;
            let top = baseline - gm.ymin - gm.height as i32;
            for gy in 0..gm.height {
                let dy = top + gy as i32;
                if dy < 0 || dy >= self.h as i32 {
                    continue;
                }
                for gx in 0..gm.width {
                    let dx = left + gx as i32;
                    let a = bitmap[gy * gm.width + gx] as u32;
                    if a == 0 || dx < 0 || dx >= self.w as i32 {
                        continue;
                    }
                    let p = &mut self.pixels[(dy as usize * self.w + dx as usize) * 4..][..3];
                    for i in 0..3 {
                        p[i] = ((p[i] as u32 * (255 - a) + color[2 - i] as u32 * a) / 255) as u8;
                    }
                }
            }
            pen += gm.advance_width;
        }
    }

    /// A label's width in design units at `size` (before any shrinking to fit).
    pub fn label_width(&self, text: &str, size: f32) -> f32 {
        width(text, size * self.scale) / self.scale
    }

    /// A filled triangle pointing left or right in `rect` (design units): the panel's arrows
    /// (no font has to hold them).
    pub fn arrow(&mut self, rect: (f32, f32, f32, f32), right: bool, color: [u8; 3]) {
        let s = self.scale;
        let (x0, y0, w, h) = (rect.0 * s, rect.1 * s, rect.2 * s, rect.3 * s);
        let rows = h.round().max(1.0) as i32;
        for r in 0..rows {
            let t = (r as f32 + 0.5) / rows as f32;
            // The width at this row: widest at the middle.
            let span = w * (1.0 - (2.0 * t - 1.0).abs());
            let (a, b) = if right { (x0, x0 + span) } else { (x0 + w - span, x0 + w) };
            let y = (y0 + r as f32) as i32;
            if y < 0 || y >= self.h as i32 {
                continue;
            }
            for x in a.round() as i32..b.round() as i32 {
                if x >= 0 && x < self.w as i32 {
                    self.pixels[(y as usize * self.w + x as usize) * 4..][..4].copy_from_slice(&[color[2], color[1], color[0], 255]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn readable_label_coverage() {
        let m = super::mask("Enter / Confirm", 256, 64, (128.0, 32.0, 240.0, 32.0))
            .expect("install a system font or set DS_LINUX_FONT");
        assert!(m.iter().filter(|&&p| p > 128).count() > 100);
        assert!(m[..256].iter().all(|&p| p == 0));
    }
}
