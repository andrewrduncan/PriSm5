//! Depth and stencil planes of rendered depth surfaces as guest memory, for fills of it.
//!
//! The console has one memory for images and buffers, so an engine may clear a depth buffer by
//! filling its planes with a compute shader: the depth plane with a float, the stencil plane, at
//! its own address, with a byte. Images here do not share memory with buffers: a fill whose word
//! is known when it is recorded is made a clear of the planes it covers.

use super::hal;
use super::images::ImageKey;
use super::tiling;
use std::collections::BTreeMap;

/// How a plane lies in memory: DB_Z_INFO's or DB_STENCIL_INFO's swizzle mode and the bytes of a
/// texel (log2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneTiling {
    pub sw: u32,
    pub elem_log2: u32,
}

#[derive(Clone, Copy, Debug)]
struct Plane {
    key: ImageKey,
    stencil: bool,
    elem_log2: u32,
    /// Bytes of one array layer.
    slice: u64,
}

/// The clear a fill makes of one plane of an image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneFill {
    pub key: ImageKey,
    pub stencil: bool,
    /// What the plane holds now (the other plane keeps its contents).
    pub depth: f32,
    pub stencil_value: u32,
    pub base_layer: u32,
    pub layers: u32,
}

impl PlaneFill {
    /// Whether it replaces all the surface's depth: what was written there before matters no more.
    pub fn whole_depth(&self) -> bool {
        !self.stencil && self.base_layer == 0 && self.layers == self.key.layers
    }
}

/// A clear to record for an image (`Exec::clear_images`): `depth` and `stencil` for depth
/// formats, `color` for the others.
#[derive(Clone, Copy)]
pub struct ImageClear {
    pub image: hal::Image,
    pub format: hal::Format,
    pub range: hal::Subresources,
    pub depth: f32,
    pub stencil: u32,
    pub color: hal::ClearColor,
}

impl ImageClear {
    /// All of an image to zeros.
    pub fn zeros(image: hal::Image, format: hal::Format) -> Self {
        ImageClear { image, format, range: hal::Subresources::all(format.aspects()), depth: 0.0, stencil: 0, color: hal::ClearColor::Float([0.0; 4]) }
    }

    /// All of a colour image to `color` (`Images::word_filled`).
    pub fn colour(image: hal::Image, format: hal::Format, color: hal::ClearColor) -> Self {
        ImageClear { color, ..Self::zeros(image, format) }
    }

    /// Records it for a colour image, after all work before and before all after it.
    pub fn record(&self, cmd: hal::CmdBuffer) {
        let before = hal::MemoryBarrier::new(hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE, hal::Access::TRANSFER_WRITE);
        let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
        let c = hal::Cmd::raw(cmd);
        c.barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[before], &[]);
        c.clear_color_image(self.image, hal::Layout::General, self.color, &[self.range]);
        c.barrier(hal::Stages::TRANSFER, hal::Stages::ALL, &[after], &[]);
    }

    /// The clear `f` makes.
    pub fn of_plane(image: hal::Image, f: &PlaneFill) -> Self {
        let aspects = if f.stencil { hal::Aspects::STENCIL } else { hal::Aspects::DEPTH };
        let range = hal::Subresources { base_layer: f.base_layer, layers: f.layers, ..hal::Subresources::all(aspects) };
        ImageClear { image, format: f.key.format, range, depth: f.depth, stencil: f.stencil_value, color: hal::ClearColor::Float([0.0; 4]) }
    }
}

/// The (depth, stencil) a plane of texels of `1 << elem_log2` bytes holds when every dword of it
/// is `word`; None: not one value all over, or no depth.
pub fn plane_value(stencil: bool, elem_log2: u32, word: u32) -> Option<(f32, u32)> {
    match (stencil, elem_log2) {
        (true, _) => (word == (word & 0xFF) * 0x0101_0101).then_some((0.0, word & 0xFF)),
        (false, 1) => (word >> 16 == word & 0xFFFF).then_some(((word & 0xFFFF) as f32 / 65535.0, 0)),
        (false, _) => {
            let d = f32::from_bits(word);
            (0.0..=1.0).contains(&d).then_some((d, 0))
        }
    }
}

/// The planes of the rendered depth surfaces, by address.
#[derive(Default)]
pub struct Planes {
    at: BTreeMap<u64, Vec<Plane>>,
    /// The longest plane seen (how far below a range one over it may start).
    max_span: u64,
}

impl Planes {
    /// Notes where a plane of `key` lies (at every bind of the surface: cheap when known).
    /// Whether it was not known.
    pub fn bind(&mut self, base: u64, key: ImageKey, stencil: bool, t: PlaneTiling) -> bool {
        let same = |p: &Plane| p.key == key && p.stencil == stencil;
        if self.at.get(&base).is_some_and(|v| v.iter().any(same)) {
            return false;
        }
        let Some(lay) = tiling::layout(t.sw, t.elem_log2, key.width, key.height, key.levels, false) else { return false };
        // (A surface's plane may have moved.)
        self.remove(|p| same(p));
        self.max_span = self.max_span.max(lay.size(key.layers));
        self.at.entry(base).or_default().push(Plane { key, stencil, elem_log2: t.elem_log2, slice: lay.slice_size });
        true
    }

    fn remove(&mut self, gone: impl Fn(&Plane) -> bool) {
        self.at.retain(|_, v| {
            v.retain(|p| !gone(p));
            !v.is_empty()
        });
    }

    /// The image is gone.
    pub fn drop_image(&mut self, key: &ImageKey) {
        self.remove(|p| p.key == *key);
    }

    /// Whether fills of the depth plane of `key` are known by `fills`.
    pub fn has_depth(&self, key: &ImageKey) -> bool {
        self.at.get(&key.base).is_some_and(|v| v.iter().any(|p| p.key == *key && !p.stencil))
    }

    /// The complete tracked guest byte range at this plane's current address.
    #[cfg(target_os = "linux")]
    pub(super) fn span(&self, base: u64, key: ImageKey, stencil: bool) -> Option<u64> {
        self.at.get(&base)?.iter().find(|p| p.key == key && p.stencil == stencil)?.slice.checked_mul(u64::from(key.layers))
    }

    /// The clears a fill of [base, base + len) with `word` makes: every whole layer of every
    /// plane in it.
    pub fn fills(&self, base: u64, len: u64, word: u32) -> Vec<PlaneFill> {
        let mut out = Vec::new();
        let end = base.saturating_add(len);
        for (&at, planes) in self.at.range(base.saturating_sub(self.max_span)..end) {
            for p in planes {
                let first = base.saturating_sub(at).div_ceil(p.slice);
                let last = ((end - at) / p.slice).min(p.key.layers as u64);
                if first >= last {
                    continue;
                }
                if let Some((depth, stencil_value)) = plane_value(p.stencil, p.elem_log2, word) {
                    out.push(PlaneFill { key: p.key, stencil: p.stencil, depth, stencil_value, base_layer: first as u32, layers: (last - first) as u32 });
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(base: u64, layers: u32) -> ImageKey {
        ImageKey { base, format: hal::Format::D32_SFLOAT_S8_UINT, width: 1024, height: 1024, layers, levels: 1, ty3d: false, cube: false, samples: 1 }
    }
    const Z: PlaneTiling = PlaneTiling { sw: 24, elem_log2: 2 };
    const S: PlaneTiling = PlaneTiling { sw: 24, elem_log2: 0 };
    const ONE: u32 = 0x3F80_0000;

    /// A glyph atlas' depth buffer cleared by two compute fills: 1.0 in the depth plane and 1 in
    /// the stencil plane, each leaving the other plane alone.
    #[test]
    fn a_fill_clears_the_plane_it_covers_to_its_value() {
        let mut p = Planes::default();
        let k = key(0x10C_0000, 1);
        assert!(p.bind(0x10C_0000, k, false, Z) && p.bind(0x14C_0000, k, true, S));
        assert!(!p.bind(0x14C_0000, k, true, S));
        let one = |stencil, depth, stencil_value| vec![PlaneFill { key: k, stencil, depth, stencil_value, base_layer: 0, layers: 1 }];
        assert_eq!(p.fills(0x10C_0000, 4 << 20, ONE), one(false, 1.0, 0));
        assert_eq!(p.fills(0x14C_0000, 1 << 20, 0x0101_0101), one(true, 0.0, 1));
        assert_eq!(p.fills(0x10C_0000, 4 << 20, 0), one(false, 0.0, 0));
        assert!(p.fills(0x10C_0000, 4 << 20, 0)[0].whole_depth() && !p.fills(0x14C_0000, 1 << 20, 0)[0].whole_depth());
        // A fill over both planes; one of a part of a plane clears nothing.
        assert_eq!(p.fills(0x100_0000, 16 << 20, 0).len(), 2);
        assert!(p.fills(0x10C_0000, 2 << 20, ONE).is_empty());
        assert!(p.fills(0x14C_0000, 1 << 20, 0x0000_0001).is_empty());
        p.drop_image(&k);
        assert!(!p.has_depth(&k) && p.fills(0x100_0000, 16 << 20, 0).is_empty());
    }

    #[test]
    fn a_fill_of_layers_clears_those_it_covers_whole() {
        let mut p = Planes::default();
        let k = key(0x100_0000, 4);
        p.bind(0x100_0000, k, false, Z);
        let f = p.fills(0x100_0000 + (3 << 20), 9 << 20, ONE);
        assert!(!f[0].whole_depth());
        assert_eq!(f.iter().map(|f| (f.base_layer, f.layers)).collect::<Vec<_>>(), [(1, 2)]);
    }

    #[test]
    fn words_as_texels() {
        assert_eq!(plane_value(false, 2, ONE), Some((1.0, 0)));
        assert_eq!(plane_value(false, 1, u32::MAX), Some((1.0, 0)));
        assert_eq!(plane_value(false, 1, 0x0000_FFFF), None);
        // (No depth: a NaN, or outside the range an attachment holds.)
        assert_eq!(plane_value(false, 2, u32::MAX), None);
        assert_eq!(plane_value(false, 2, 0x4000_0000), None);
        assert_eq!(plane_value(true, 0, u32::MAX), Some((0.0, 0xFF)));
    }
}
