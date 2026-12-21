//! Image use union for consecutive native draw pieces. The recording owner
//! retains the original draw tokens and must issue inter-draw GPU hazards.
//! This plan neither releases nor acquires Vulkan image ownership.
use super::{Images, ImageKey, NativeImageUse, NativeImageLeaseRanges, lease, native_overlap};
use super::native_draw_image_uses_disjoint;

struct PieceImage {
    // Repeated views of one backing remain distinct until descriptor
    // validation. They share one eventual whole-image ownership transfer.
    uses: Vec<NativeImageUse>,
    written: bool,
}

#[derive(Default)]
pub struct NativePieceImages {
    images: Vec<PieceImage>,
    raw_reads: Vec<(u64, u64)>,
    raw_writes: Vec<(u64, u64)>,
}

fn overlaps(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    a.iter().any(|&(base, span)| b.iter().any(|&(other, len)| native_overlap(base, span, other, len)))
}

fn valid_ranges(ranges: &[(u64, u64)]) -> bool {
    ranges.iter().all(|&(base, span)| span != 0 && base.checked_add(span).is_some())
}

fn same_identity(a: &NativeImageUse, b: &NativeImageUse) -> bool {
    a.key == b.key && a.backing_id == b.backing_id && a.generation == b.generation
        && a.unsequenced == b.unsequenced && a.source == b.source && a.guest_ranges == b.guest_ranges && a.metadata == b.metadata
}

impl NativePieceImages {
    /// Add one independently admitted draw, atomically on failure. A
    /// different backing with a guest alias and a writer ends the piece.
    /// A later read of the same written backing is allowed; the caller's GPU
    /// work-list hazards must order the access.
    pub fn append_draw(
        &mut self, reads: &[NativeImageUse], writes: &[NativeImageUse],
        raw_reads: &[(u64, u64)], raw_writes: &[(u64, u64)],
    ) -> Result<(), &'static str> {
        if !native_draw_image_uses_disjoint(reads, writes) {
            return Err("draw image overlap or unknown metadata extent");
        }
        if !valid_ranges(raw_reads) || !valid_ranges(raw_writes) {
            return Err("invalid draw raw range");
        }
        for (index, (image, written)) in reads.iter().map(|image| (image, false)).chain(writes.iter().map(|image| (image, true))).enumerate() {
            if reads.iter().chain(writes).take(index).any(|prior| {
                (prior.key == image.key || prior.backing_id == image.backing_id) && !same_identity(prior, image)
            }) {
                return Err("draw image identity or footprint changed");
            }
            if image.guest_ranges.is_empty() || !valid_ranges(&image.guest_ranges)
                || image.metadata.iter().any(|&(base, span)| span.is_none_or(|span| !image.guest_ranges.contains(&(base, span)))) {
                return Err("incomplete draw image footprint");
            }
            if overlaps(&image.guest_ranges, raw_reads) || overlaps(&image.guest_ranges, raw_writes)
                || overlaps(&image.guest_ranges, &self.raw_reads) || overlaps(&image.guest_ranges, &self.raw_writes) {
                return Err("piece raw/image alias");
            }
            for old in &self.images {
                let prior = &old.uses[0];
                if prior.key == image.key || prior.backing_id == image.backing_id {
                    if !same_identity(prior, image) {
                        return Err("piece image identity or footprint changed");
                    }
                } else if (written || old.written) && overlaps(&image.guest_ranges, &prior.guest_ranges) {
                    return Err("piece writes overlapping distinct images");
                }
            }
        }
        // A raw-only node can also close a graphics piece at an existing image
        // dependency. It must not bypass the check when it declares no images.
        if self.images.iter().any(|old| overlaps(&old.uses[0].guest_ranges, raw_reads) || overlaps(&old.uses[0].guest_ranges, raw_writes)) {
            return Err("piece raw/image alias");
        }
        for (image, written) in reads.iter().map(|image| (image, false)).chain(writes.iter().map(|image| (image, true))) {
            if let Some(old) = self.images.iter_mut().find(|old| old.uses[0].key == image.key) {
                old.written |= written;
                if !old.uses.iter().any(|old| old.view == image.view && old.subresources == image.subresources && old.repage == image.repage) {
                    old.uses.push(image.clone());
                }
            } else {
                self.images.push(PieceImage { uses: vec![image.clone()], written });
            }
        }
        self.raw_reads.extend_from_slice(raw_reads);
        self.raw_writes.extend_from_slice(raw_writes);
        Ok(())
    }

    pub fn image_count(&self) -> usize { self.images.len() }

    pub fn written_keys(&self) -> impl Iterator<Item = ImageKey> + '_ {
        self.images.iter().filter(|entry| entry.written).map(|entry| entry.uses[0].key)
    }

    pub fn guest_ranges(&self) -> NativeImageLeaseRanges {
        let mut planes = Vec::new();
        let mut metadata = Vec::new();
        for entry in &self.images {
            let image = &entry.uses[0];
            for &range in &image.guest_ranges {
                if !image.metadata.contains(&(range.0, Some(range.1))) && !planes.contains(&range) {
                    planes.push(range);
                }
            }
            for &range in &image.metadata {
                if !metadata.contains(&range) { metadata.push(range); }
            }
        }
        NativeImageLeaseRanges { planes, metadata }
    }

    pub fn raw_ranges(&self) -> (&[(u64, u64)], &[(u64, u64)]) {
        (&self.raw_reads, &self.raw_writes)
    }

    /// The final piece exporter calls this with its held image-cache guard and
    /// mapping exclusion. It still validates each original draw's actual
    /// driver descriptors before using the resulting reservation.
    pub(super) fn validated_footprint(&self, im: &Images, mapping: &crate::mem::MappingRead) -> Result<lease::Footprint, &'static str> {
        if self.images.is_empty() { return Err("piece has no image use"); }
        if super::native_buffers_alias_images_locked(im, &self.raw_writes, &self.raw_reads).is_some() {
            return Err("piece raw buffer aliases cached image");
        }
        let mapped = |base: u64, span: u64| {
            let Some(end) = base.checked_add(span) else { return false; };
            let mut at = base;
            for vma in mapping.overlapping(base, end) {
                if vma.start > at || vma.kind == crate::mem::VmaKind::Reserved { return false; }
                at = vma.end().min(end);
            }
            span != 0 && at == end
        };
        let mut footprint = lease::Footprint::default();
        let mut memories = Vec::new();
        for entry in &self.images {
            let first = &entry.uses[0];
            let img = im.map.get(&first.key).ok_or("piece image missing")?;
            let source_current = match first.source {
                None => img.gpu_written && img.source.is_none(),
                Some(source) => img.native_source_gen == Some(source) && super::native_cpu_source_current(img),
            };
            if img.mem.export_id() != Some(first.backing_id) || img.write_gen != first.generation || img.unsequenced_write != first.unsequenced
                || !source_current || img.overwritten || im.refreshing.contains_key(&first.key)
                || im.pending_clears.contains_key(&first.key) || super::super::exec::image_fixes_pending(&[first.key])
                || super::lease::image_reserved(img.image) {
                return Err("piece image identity or ownership changed");
            }
            let known_span = img.span.max(img.volume_guest_span);
            if !first.guest_ranges.iter().any(|&(base, span)| base == first.key.base && span >= known_span) {
                return Err("piece guest span changed");
            }
            let current_meta = im.meta_now.get(&first.key).map(|v| v.0).filter(|&base| base != 0);
            if current_meta.is_some_and(|base| !first.metadata.iter().any(|&(start, span)| start == base && span.is_some()))
                || first.metadata.iter().any(|&(base, _)| Some(base) != current_meta
                    || im.meta_of.get(&base).is_none_or(|v| v.0 != first.key)
                    || im.native_dcc_unknown.contains(&base) || im.loose_fills.contains_key(&base)) {
                return Err("piece metadata ownership changed");
            }
            for image in &entry.uses {
                let r = image.subresources;
                if !img.views.iter().any(|(key, view)| *view == image.view && key.2 == r.base_level && key.3 == r.levels
                    && key.4 == r.base_layer && key.5 == r.layers) {
                    return Err("piece view changed");
                }
                if image.guest_ranges.iter().any(|&(base, span)| !mapped(base, span)
                    || crate::mem::repaged_since(base, base + span, image.repage)) {
                    return Err("piece image remapped");
                }
            }
            if footprint.images.contains(&img.image) || img.mem.memory == ash::vk::DeviceMemory::null()
                || memories.contains(&img.mem.memory) || img.mem.offset != 0 || img.mem.slab().is_some() {
                return Err("piece physical image alias or non-dedicated backing");
            }
            memories.push(img.mem.memory);
            footprint.keys.push(first.key);
            footprint.images.push(img.image);
        }
        if self.raw_reads.iter().chain(&self.raw_writes).any(|&(base, span)| !mapped(base, span)) {
            return Err("piece raw mapping missing");
        }
        let ranges = self.guest_ranges();
        footprint.planes = ranges.planes;
        footprint.metadata = ranges.metadata;
        Ok(footprint)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::hal;
    fn image(base: u64, backing: u64) -> NativeImageUse {
        NativeImageUse {
            key: ImageKey { base, format: hal::Format::R16G16B16A16_SFLOAT,
                width: 64, height: 64, layers: 1, levels: 1, ty3d: false, cube: false },
            backing_id: backing, generation: 3, unsequenced: false, repage: 0, source: None,
            view: hal::ImageView::default(),
            subresources: hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 },
            guest_ranges: vec![(base, 0x8000)], metadata: vec![],
        }
    }

    #[test]
    fn consecutive_draws_share_backing_but_simultaneous_feedback_refuses() {
        let mut piece = NativePieceImages::default();
        let first = image(0x10000, 1);
        let second = image(0x30000, 2);
        piece.append_draw(&[], std::slice::from_ref(&first), &[], &[]).unwrap();
        piece.append_draw(std::slice::from_ref(&first), std::slice::from_ref(&second), &[], &[]).unwrap();
        assert_eq!(piece.image_count(), 2);
        assert_eq!(piece.written_keys().collect::<Vec<_>>(), [first.key, second.key]);
        assert_eq!(piece.guest_ranges().planes, [(0x10000, 0x8000), (0x30000, 0x8000)]);
        assert!(piece.append_draw(std::slice::from_ref(&first), std::slice::from_ref(&first), &[], &[]).is_err());
        assert_eq!(piece.image_count(), 2);
    }

    #[test]
    fn cross_draw_alias_and_identity_changes_refuse_atomically() {
        let mut piece = NativePieceImages::default();
        let first = image(0x10000, 1);
        piece.append_draw(&[], std::slice::from_ref(&first), &[], &[]).unwrap();
        let alias = image(0x14000, 2);
        let unrelated = image(0x30000, 3);
        assert!(piece.append_draw(&[unrelated, alias], &[], &[], &[]).is_err());
        assert_eq!(piece.image_count(), 1);
        let mut changed = first.clone();
        changed.generation += 1;
        assert!(piece.append_draw(&[changed.clone()], &[], &[], &[]).is_err());
        let mut empty = NativePieceImages::default();
        assert!(empty.append_draw(&[first.clone(), changed], &[], &[], &[]).is_err());
        assert_eq!(empty.image_count(), 0);
        assert!(empty.append_draw(&[first.clone(), image(0x30000, 1)], &[], &[], &[]).is_err());
        assert_eq!(empty.image_count(), 0);
        assert!(piece.append_draw(&[], &[], &[(0x10000, 4)], &[]).is_err());
        assert!(piece.append_draw(&[], &[], &[], &[(0x40000, 4)]).is_ok());
        assert!(piece.append_draw(&[image(0x40000, 4)], &[], &[], &[]).is_err());
        assert_eq!(piece.image_count(), 1);
    }
}
