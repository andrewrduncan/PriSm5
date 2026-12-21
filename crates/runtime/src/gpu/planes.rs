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
/// formats, zeros for the others.
#[derive(Clone, Copy)]
pub struct ImageClear {
    pub image: hal::Image,
    pub format: hal::Format,
    pub range: hal::Subresources,
    pub depth: f32,
    pub stencil: u32,
}

impl ImageClear {
    /// All of an image to zeros.
    pub fn zeros(image: hal::Image, format: hal::Format) -> Self {
        ImageClear { image, format, range: hal::Subresources::all(format.aspects()), depth: 0.0, stencil: 0 }
    }

    /// The clear `f` makes.
    pub fn of_plane(image: hal::Image, f: &PlaneFill) -> Self {
        let aspects = if f.stencil { hal::Aspects::STENCIL } else { hal::Aspects::DEPTH };
        let range = hal::Subresources { base_layer: f.base_layer, layers: f.layers, ..hal::Subresources::all(aspects) };
        ImageClear { image, format: f.key.format, range, depth: f.depth, stencil: f.stencil_value }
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
    #[cfg(target_os = "linux")]
    stencil_bindings: std::collections::HashSet<(u64, ImageKey)>,
    /// The longest plane seen (how far below a range one over it may start).
    max_span: u64,
}

impl Planes {
    /// Notes where a plane of `key` lies (at every bind of the surface: cheap when known).
    /// Whether it was not known.
    pub fn bind(&mut self, base: u64, key: ImageKey, stencil: bool, t: PlaneTiling) -> bool {
        #[cfg(target_os = "linux")]
        if stencil { self.note_stencil_binding(base, key); }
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
        #[cfg(target_os = "linux")]
        self.stencil_bindings.retain(|&(_, owner)| owner != *key);
    }

    /// Old-size fill records cannot be reused for a promoted image. Keep the
    /// observed addresses as unknown until a new bind establishes the spans.
    pub(super) fn replace_image(&mut self, old: ImageKey, _new: ImageKey) {
        self.remove(|p| p.key == old);
        #[cfg(target_os = "linux")]
        {
            let moved: Vec<_> = self.stencil_bindings.iter().filter_map(|&(base, owner)| (owner == old).then_some((base, _new))).collect();
            self.stencil_bindings.retain(|&(_, owner)| owner != old);
            self.stencil_bindings.extend(moved);
        }
    }

    #[cfg(target_os = "linux")]
    pub(super) fn note_stencil_binding(&mut self, base: u64, key: ImageKey) {
        if base != 0 { self.stencil_bindings.insert((base, key)); }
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

    #[cfg(target_os = "linux")]
    pub(super) fn overlaps(&self, base: u64, len: u64) -> bool {
        if len == 0 { return false; }
        let end = base.saturating_add(len);
        self.at.range(base.saturating_sub(self.max_span)..end).any(|(&at, planes)| {
            planes.iter().any(|p| base < at.saturating_add(p.slice.saturating_mul(u64::from(p.key.layers))))
        })
    }

    /// Include stencil planes of still-cached images even after a newer
    /// owner binds the same guest address.
    #[cfg(target_os = "linux")]
    pub(super) fn stencil_ranges(&self) -> impl Iterator<Item = (u64, Option<u64>)> + '_ {
        self.stencil_bindings.iter().map(|&(base, owner)| (base, self.span(base, owner, true)))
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
        ImageKey { base, format: hal::Format::D32_SFLOAT_S8_UINT, width: 1024, height: 1024, layers, levels: 1, ty3d: false, cube: false }
    }
    const Z: PlaneTiling = PlaneTiling { sw: 24, elem_log2: 2 };
    const S: PlaneTiling = PlaneTiling { sw: 24, elem_log2: 0 };
    const ONE: u32 = 0x3F80_0000;

    #[cfg(target_os = "linux")]
    #[test]
    fn cp_access_detects_the_interior_of_a_separate_stencil_plane() {
        let mut planes = Planes::default();
        let depth = 0x1000_0000;
        let stencil = 0x1800_0000;
        let key = key(depth, 2);
        assert!(planes.bind(depth, key, false, Z));
        assert!(planes.bind(stencil, key, true, S));
        let end = stencil + planes.span(stencil, key, true).unwrap();
        assert!(planes.overlaps(stencil + 0x800, 4));
        assert!(planes.overlaps(end - 4, 8));
        assert!(!planes.overlaps(end, 4));
        assert!(!planes.overlaps(stencil - 4, 4));
    }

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

    #[cfg(target_os = "linux")]
    #[test]
    fn stencil_ranges_keep_a_larger_earlier_owner() {
        let mut p = Planes::default();
        let old = key(0x100_0000, 4);
        let new = key(0x200_0000, 1);
        let stencil = 0x300_0000;
        assert!(p.bind(stencil, old, true, S));
        assert!(p.bind(stencil, new, true, S));
        let mut ranges: Vec<_> = p.stencil_ranges().collect();
        ranges.sort_unstable();
        assert_eq!(ranges, [(stencil, Some(1 << 20)), (stencil, Some(4 << 20))]);
        p.drop_image(&new);
        assert_eq!(p.stencil_ranges().collect::<Vec<_>>(), [(stencil, Some(4 << 20))]);
        let grown = ImageKey { layers: 5, ..old };
        p.replace_image(old, grown);
        assert_eq!(p.stencil_ranges().collect::<Vec<_>>(), [(stencil, None)]);
        assert!(p.bind(stencil, grown, true, S));
        assert_eq!(p.stencil_ranges().collect::<Vec<_>>(), [(stencil, Some(5 << 20))]);
        p.drop_image(&grown);
        assert!(!p.bind(stencil, old, true, PlaneTiling { sw: 31, ..S }));
        assert!(p.bind(stencil, new, true, S));
        p.drop_image(&new);
        assert_eq!(p.stencil_ranges().collect::<Vec<_>>(), [(stencil, None)]);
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
