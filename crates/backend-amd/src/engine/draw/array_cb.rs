//! Simultaneous single-slice MRTs of one R32_UINT image. Bind them as
//! separate linear CBs at slice offsets in the texture table's own storage.
use super::*;
use crate::native_images::{attachments::ColorRegs, GuestTexture, NativeImage};

pub(super) struct ArrayCb {
    words: [u32; 8],
    layers: [Option<u32>; 8],
    target: ColorTarget,
}

impl ArrayCb {
    pub(super) fn find(read: &dyn Fn(u32) -> u32, mask: u32) -> Option<Self> {
        static ENABLE: OnceLock<bool> = OnceLock::new();
        if !*ENABLE.get_or_init(|| std::env::var("DS_NATIVE_GFX12_ARRAY_CB").as_deref() == Ok("1")) {
            return None;
        }
        let regs = std::array::from_fn(|i| color_regs(read, i as u32));
        regs.iter().find_map(|c| Self::group(&regs, mask, *c))
    }

    fn group(regs: &[ColorRegs; 8], mask: u32, first: ColorRegs) -> Option<Self> {
        if first.view != 0 || first.info & 0x1000_077f != 0x410 || first.dcc_base != 0
            || first.attrib3 >> 14 & 31 != 27 || first.attrib3 >> 24 & 3 != 1 {
            return None;
        }
        let last = first.attrib3 & 8191;
        let ((base, width, height, 4), layout) = gfx12_colour_key(ColorRegs {
            attrib3: first.attrib3 & !8191, ..first
        })? else { return None };
        let mut layers = [None; 8];
        let mut seen = 0u32;
        for (i, c) in regs.iter().enumerate() {
            if c.base != base || !colour_slot_bound(mask, c.info, i as u32) {
                continue;
            }
            let layer = c.view & 8191;
            if layer >= 8 || seen & (1 << layer) != 0 || c.view != layer | (layer << 13)
                || c.info != first.info || c.attrib != first.attrib || c.attrib2 != first.attrib2
                || c.attrib3 != first.attrib3 || c.dcc_base != 0 {
                return None;
            }
            seen |= 1 << layer;
            layers[i] = Some(layer);
        }
        // Some guests leave DEPTH zero. Infer it only from a contiguous
        // group starting at zero. An explicit extent must agree.
        let count = seen.count_ones();
        if count < 2 || seen != (1 << count) - 1 || (last != 0 && last != count - 1) {
            return None;
        }
        // Match the single-mip 2D_ARRAY view with X selected and PERF_MOD 7.
        // This descriptor is a texture-table key, never submitted to GFX12.
        let w = width - 1;
        let words = [(base >> 8) as u32, (base >> 40) as u32 | (20 << 20) | (w << 30),
            (w >> 2) | ((height - 1) << 14), (13 << 28) | (27 << 20) | 0x204,
            count - 1, 7 << 20, 0, 0];
        Some(Self { words, layers, target: ColorTarget { va: 0, width, height, layout } })
    }

    pub(super) fn base(&self) -> u64 { reenc::tsharp_base(&self.words) }

    pub(super) fn contains(&self, slot: usize) -> bool { self.layers[slot].is_some() }

    pub(super) fn bind(&self, backend: &NativeBackend, colours: &mut [Option<ColorTarget>; 8],
        table: Option<&PsTable>, spans: &Access) -> Result<Arc<NativeImage>, String> {
        let range = crate::native_images::GuestSurface::plan(GuestTexture::decode(self.words),
            Some(crate::engine::native_table::GUEST_PIPES_LOG2))?.range();
        if !backend.queues.vm().gpu_live(range.start, range.end - range.start) {
            return Err("array CB outside live VM".into());
        }
        if table.is_some_and(|t| t.views.iter().any(|(_, w, _)| reenc::tsharp_base(w) == self.base()))
            || spans.reads.iter().flatten().chain(spans.writes.iter().flatten())
                .any(|&(a, n)| a < range.end && range.start < a.saturating_add(n)) {
            return Err("array CB feedback".into());
        }
        let image = backend.array_colour_shadow(self.words)?;
        if image.guest_range() != range {
            return Err("array CB backing extent mismatch".into());
        }
        for (slot, &layer) in self.layers.iter().enumerate() {
            if let Some(layer) = layer {
                let va = image.array_colour_va(layer).ok_or("array CB stride")?;
                colours[slot] = Some(ColorTarget { va, ..self.target });
            }
        }
        Ok(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn array_cb_matches_texture_storage_and_requires_disjoint_complete_views() {
        let first = ColorRegs { base: 0x38d700000, info: 0x50410, attrib: 0, view: 0,
            attrib2: (2559 << 14) | 1439, attrib3: (1 << 24) | (27 << 14),
            dcc_base: 0, dcc_control: 0x48 };
        let mut regs = [first; 8];
        for (i, c) in regs[..4].iter_mut().enumerate() { c.view = i as u32 * 0x2001; }
        let group = ArrayCb::group(&regs, 0xffff, first).unwrap();
        assert_eq!(group.words, [0x038d7000, 0xc1400000, 0x0167c27f, 0xd1b00204, 3, 0x00700000, 0, 0]);
        let texture = GuestTexture::decode(group.words);
        let plan = crate::native_images::LinearImagePlan::new(GfxLevel::Gfx12, texture,
            Some(crate::engine::native_table::GUEST_PIPES_LOG2)).unwrap();
        assert_eq!(plan.size(), 4 * 2560 * 1440 * 4);
        assert!(plan.guest_range().end - plan.guest_range().start >= plan.size());
        assert!(ArrayCb::group(&regs, 0xff0f, first).is_none());
        assert!(ArrayCb::group(&regs, 0xf, first).is_none());
        regs.swap(1, 3);
        assert_eq!(ArrayCb::group(&regs, 0xffff, first).unwrap().layers[1], Some(3));
        regs[1].view = regs[2].view;
        assert!(ArrayCb::group(&regs, 0xffff, first).is_none());
        regs[1].view = 0x6003;
        regs[2].dcc_base = 0x400000;
        assert!(ArrayCb::group(&regs, 0xffff, first).is_none());
    }
}
