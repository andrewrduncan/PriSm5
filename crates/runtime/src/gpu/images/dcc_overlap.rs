//! Metadata overlap proof for the controlled native/translated colour verifier.
//! Extents are supplied by the checked guest metadata layout provider. The
//! cache, not the caller, decides which images own and intersect those ranges.
use super::*;

/// Complete guest metadata interval, established by guest layout proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeDccMetadataExtent {
    pub owner: ImageKey,
    pub base: u64,
    pub span: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DccOwnerState {
    pub key: ImageKey,
    pub image: hal::Image,
    memory: ash::vk::DeviceMemory,
    offset: u64,
    bytes: u64,
    pub span: u64,
    pub meta: NativeDccMetadataExtent,
    clear: [u32; 2],
    forward_owner: bool,
    binding: (u64, u64),
    pending: Option<PendingClear>,
    write_gen: u64,
    unsequenced_write: bool,
    metadata_unknown: bool,
    zero_clear: Option<(u64, [u32; 2], u64)>,
}

/// Full identity of a single colour draw and every other currently bound
/// metadata owner which its complete metadata interval intersects.
/// The ordinary strict colour token cannot be substituted for this proof.
pub struct PreparedNativeDccOverlap {
    pub(super) target: PreparedNativeColourTarget,
    surface: Surface,
    extents: Vec<NativeDccMetadataExtent>,
    pub(super) owners: Vec<DccOwnerState>,
}

impl PreparedNativeDccOverlap {
    pub fn target(&self) -> PreparedNativeColourTarget { self.target }

    pub fn owner_count(&self) -> usize { self.owners.len() }

    pub fn guest_ranges(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.target.guest_ranges().chain(self.owners.iter().flat_map(|owner| {
            [(owner.key.base, owner.span), (owner.meta.base, owner.meta.span)]
        }))
    }

    pub(super) fn mapped(&self, mapping: &crate::mem::MappingRead) -> bool {
        self.guest_ranges().all(|(base, span)| {
            let Some(end) = base.checked_add(span) else { return false };
            let mut at = base;
            for v in mapping.overlapping(base, end) {
                if v.start > at || v.kind == crate::mem::VmaKind::Reserved { return false; }
                at = v.end().min(end);
            }
            span != 0 && at == end
        })
    }

    pub(super) fn current(&self, im: &Images) -> Result<(), &'static str> {
        let target = self.target;
        let dcc = target.dcc.ok_or("metadata proof missing")?;
        if metadata_extent_query(im, &self.surface)? != self.extents { return Err("cache metadata extent proof changed"); }
        if self.guest_ranges().any(|(base, size)| base.checked_add(size).is_none_or(|end| crate::mem::repaged_since(base, end, target.repage))) {
            return Err("metadata owner mapping changed");
        }
        let hit = im.dry_dcc_target_hit(&self.surface, dcc.meta).map_err(|_| "DCC target lookup no longer pure")?;
        let img = im.map.get(&target.key).ok_or("DCC target missing")?;
        if hit.key != target.key || hit.image != target.image || Some(hit.view) != target.pure_view
            || img.mem.export_id() != Some(target.id) || img.span > target.span {
            return Err("DCC target identity changed");
        }
        if owner_states(im, target, &self.extents)? != self.owners { return Err("DCC metadata owner set or state changed"); }
        Ok(())
    }

    pub(super) fn largest_typed_bytes(&self) -> Result<u64, &'static str> {
        self.owners.iter().map(|o| typed_bytes(o.key)).try_fold(typed_bytes(self.target.key)?, |max, bytes| Ok(max.max(bytes?)))
    }
}

fn typed_bytes(key: ImageKey) -> Result<u64, &'static str> {
    if key.layers != 1 || key.levels != 1 || key.ty3d || key.cube || is_depth(key.format) || is_compressed(key.format) {
        return Err("unsupported DCC owner typed layout");
    }
    let bpp = u64::from(texel_bytes(key.format));
    if bpp == 0 { return Err("unknown DCC owner texel size"); }
    u64::from(key.width).checked_mul(u64::from(key.height)).and_then(|n| n.checked_mul(bpp)).filter(|&n| n != 0).ok_or("DCC owner typed size overflow")
}

/// The extent proof must cover every metadata base which could overlap the
/// target, including preceding owners. A missing extent refuses the draw.
/// Forward/reverse aliases are enumerated even when translated meta_reach
/// would currently skip an old or differently formatted reverse alias.
fn owner_states(im: &Images, target: PreparedNativeColourTarget, extents: &[NativeDccMetadataExtent]) -> Result<Vec<DccOwnerState>, &'static str> {
    let dcc = target.dcc.ok_or("metadata proof missing")?;
    let end = dcc.meta.base.checked_add(dcc.meta.span).ok_or("metadata extent overflow")?;
    let target_img = im.map.get(&target.key).ok_or("DCC target missing")?;
    let mut bindings = std::collections::HashSet::new();
    for (&base, &(key, _)) in im.meta_of.range(..end) { bindings.insert((base, key)); }
    for (&key, &(base, _)) in &im.meta_now.of {
        if base != 0 && base < end { bindings.insert((base, key)); }
    }
    let mut owners: Vec<DccOwnerState> = Vec::new();
    for (base, key) in bindings {
        let meta = extents.iter().find(|m| m.base == base && m.owner == key).copied().ok_or("metadata owner extent unknown")?;
        if !native_overlap(base, meta.span, dcc.meta.base, dcc.meta.span) { continue; }
        let &(forward, clear) = im.meta_of.get(&base).ok_or("metadata forward owner missing")?;
        if !im.meta_now.at(base).contains(&forward) || !im.meta_now.at(base).contains(&key) {
            return Err("metadata reverse owner mismatch");
        }
        let binding = *im.meta_now.get(&key).ok_or("metadata reverse binding missing")?;
        if binding.0 != base { return Err("metadata binding changed"); }
        if key == target.key {
            if base != dcc.meta.base || meta.span != dcc.meta.span || forward != key || clear != dcc.clear {
                return Err("DCC target metadata ownership changed");
            }
            continue;
        }
        let img = im.map.get(&key).ok_or("metadata sibling cache image missing")?;
        typed_bytes(key)?;
        let pending = im.pending_clears.get(&key).copied();
        if !img.gpu_written || img.source.is_some() || img.overwritten || img.span == 0 || im.refreshing.contains_key(&key)
            || im.placed.contains_key(&key) || im.copied.contains_key(&key) || im.borrowed.contains_key(&key)
            || img.source_gen.is_some() || img.native_source_gen.is_some()
            || !img.gpu_parts.is_empty() || !img.part_gens.is_empty() || img.block_gen != 0
            || pending.is_some_and(|p| p.0 != base || p.1.is_none() || p.3 != 0)
            || super::super::exec::image_fixes_pending(&[key]) || pinned_image(&key) || lease::image_reserved(img.image)
            || im.cmask_meta.contains(&base) || im.loose_fills.contains_key(&base) {
            return Err("DCC sibling has unsupported ownership or pending work");
        }
        if img.mem.memory == ash::vk::DeviceMemory::null() || target_img.mem.memory == ash::vk::DeviceMemory::null()
            || img.mem.offset.checked_add(img.mem.bytes()).is_none() || target_img.mem.offset.checked_add(target_img.mem.bytes()).is_none()
            || img.image == target_img.image || img.mem.memory == target_img.mem.memory && native_overlap(img.mem.offset, img.mem.bytes(), target_img.mem.offset, target_img.mem.bytes())
            || owners.iter().any(|other| other.image == img.image || other.memory == img.mem.memory && native_overlap(other.offset, other.bytes, img.mem.offset, img.mem.bytes())) {
            return Err("DCC owners physically alias");
        }
        owners.push(DccOwnerState { key, image: img.image, memory: img.mem.memory, offset: img.mem.offset, bytes: img.mem.bytes(), span: img.span,
            meta, clear, forward_owner: forward == key, binding, pending, write_gen: img.write_gen, unsequenced_write: img.unsequenced_write,
            metadata_unknown: im.native_dcc_unknown.contains(&base), zero_clear: im.zero_clears.get(&base).map(|z| (z.base, z.words, z.frame)) });
    }
    // The order is deterministic even for multiple forward/reverse owners at
    // one metadata address. No title-specific count or offset is assumed.
    owners.sort_by_key(|o| (o.meta.base, o.key.base, o.key.format.as_raw(), o.key.width, o.key.height, o.key.layers, o.key.levels, o.key.ty3d, o.key.cube));
    let reached = im.meta_reach(dcc.meta.base, end, false);
    if reached.iter().any(|&(base, key, _)| key != target.key && !owners.iter().any(|o| o.key == key && o.meta.base == base)) {
        return Err("translated metadata reach contains unproved owner");
    }
    let affected = std::iter::once((dcc.meta.base, dcc.meta.span)).chain(owners.iter().map(|o| (o.meta.base, o.meta.span))).collect::<Vec<_>>();
    if im.loose_fills.iter().any(|(&base, fill)| affected.iter().any(|&(a, n)| native_overlap(a, n, base, fill.len)))
        || im.pending_clears.iter().any(|(key, p)| affected.iter().any(|&(a, n)| native_overlap(a, n, p.0, 4)) && !owners.iter().any(|o| o.key == *key && o.pending == Some(*p)))
        || im.map.values().any(|img| img.gpu_written && affected.iter().any(|&(base, span)| native_overlap(img.key.base, img.native_overlap_span(), base, span))) {
        return Err("metadata owner interval contains unresolved fill or image data");
    }
    Ok(owners)
}

fn extent_order(m: &NativeDccMetadataExtent) -> (u64, u64, i32, u32, u32, u32, u32, bool, bool) {
    let k = m.owner;
    (m.base, k.base, k.format.as_raw(), k.width, k.height, k.layers, k.levels, k.ty3d, k.cube)
}

fn metadata_extent_query(im: &Images, surface: &Surface) -> Result<Vec<NativeDccMetadataExtent>, &'static str> {
    let (key, exact) = im.existing_surface_key(surface);
    if exact != Some(key) || surface.meta == 0 { return Err("DCC target cache identity missing"); }
    let target_span = im.dcc_extents.get(&(surface.meta, key)).copied().ok_or("target metadata extent not proved by cache binding")?;
    if surface.meta_extent != Some(target_span) { return Err("DCC target metadata layout changed"); }
    let end = surface.meta.checked_add(target_span).ok_or("target metadata extent overflow")?;
    let mut bindings = std::collections::HashSet::new();
    for (&base, &(key, _)) in im.meta_of.range(..end) { bindings.insert((base, key)); }
    for (&key, &(base, _)) in &im.meta_now.of {
        if base != 0 && base < end { bindings.insert((base, key)); }
    }
    let mut extents = Vec::new();
    for (base, owner) in bindings {
        let span = im.dcc_extents.get(&(base, owner)).copied()
            .or_else(|| meta_layer_bytes(&owner).and_then(|per| per.checked_mul(u64::from(owner.layers))))
            .ok_or("metadata owner extent not proved by cache binding")?;
        extents.push(NativeDccMetadataExtent { owner, base, span });
    }
    extents.sort_by_key(extent_order);
    Ok(extents)
}

/// Query the cache's actual forward/reverse bindings and their proved extents.
/// The proof includes preceding owners for which non-intersection must be established.
pub fn native_dcc_metadata_extents(surface: &Surface) -> Result<Vec<NativeDccMetadataExtent>, &'static str> {
    with(|im| metadata_extent_query(im, surface))
}

/// Prepare the generic owner proof for a controlled verifier. The caller
/// supplies independently established complete metadata extents, never
/// presumed siblings. Ordinary DCC admission remains strict.
#[cfg(target_os = "linux")]
pub fn prepare_native_dcc_overlap(s: &Surface, guest_span: u64, metadata_extents: &[NativeDccMetadataExtent]) -> Result<PreparedNativeDccOverlap, &'static str> {
    let c = crate::gpu::vk::try_ctx().ok_or("no Vulkan context")?;
    if !c.image_export || c.compute.is_some() || crate::gpu::vk::image_export::active() || reserved_surface(s) { return Err("target export disabled or busy"); }
    let mut extents = metadata_extents.to_vec();
    extents.sort_by_key(extent_order);
    if extents.iter().any(|m| m.base == 0 || m.span == 0 || m.base.checked_add(m.span).is_none()) || extents.windows(2).any(|p| p[0].base == p[1].base && p[0].owner == p[1].owner) {
        return Err("invalid or ambiguous metadata extent proof");
    }
    let repage = crate::mem::repage_seq();
    with(|im| {
        let expected = metadata_extent_query(im, s)?;
        if extents != expected { return Err("provided metadata extents differ from cache ownership query"); }
        debug_assert_eq!(extents, expected);
        let key = im.existing_surface_key(s).0;
        let extent = extents.iter().find(|m| m.base == s.meta && m.owner == key).ok_or("target metadata extent unknown")?;
        let meta = NativeStorageMeta { base: extent.base, span: extent.span };
        let dry = im.dry_dcc_target_hit(s, meta).map_err(|_| "DCC target lookup is not a pure hit")?;
        let img = im.map.get(&dry.key).ok_or("target missing")?;
        let span = guest_span.max(img.span);
        if guest_span == 0 || dry.key.base.checked_add(span).is_none() || native_overlap(dry.key.base, span, meta.base, meta.span) { return Err("DCC target span invalid"); }
        let id = img.mem.export_id().ok_or("target export id")?;
        native_colour_backing(c, im, img, true)?;
        let target = PreparedNativeColourTarget { key: dry.key, image: dry.image, id, span, repage, dcc: Some(PreparedNativeColourDcc { meta, clear: s.clear }), pure_view: Some(dry.view) };
        let owners = owner_states(im, target, &extents)?;
        let proof = PreparedNativeDccOverlap { target, surface: *s, extents, owners };
        proof.current(im)?;
        Ok(proof)
    })
}

/// The complete raw metadata and typed sibling contents at one proof phase.
/// Deliberately no Debug implementation that would dump image data.
pub struct NativeDccOverlapSnapshot {
    owners: Vec<(DccOwnerState, Vec<u8>)>,
    target_generation: u64,
    raw_metadata: Vec<(u64, Vec<u8>)>,
}

impl NativeDccOverlapSnapshot {
    pub fn owner_count(&self) -> usize { self.owners.len() }
    pub fn typed_bytes(&self) -> usize { self.owners.iter().map(|(_, bytes)| bytes.len()).sum() }
    pub fn metadata_bytes(&self) -> usize { self.raw_metadata.iter().map(|(_, bytes)| bytes.len()).sum() }
    pub fn compare(&self, other: &Self) -> Result<(), String> {
        if self.owners != other.owners { return Err("DCC sibling identity, pending state, generation or typed contents changed".into()); }
        if self.target_generation != other.target_generation { return Err("DCC verification target storage generation changed".into()); }
        if self.raw_metadata != other.raw_metadata { return Err("DCC raw guest metadata changed".into()); }
        Ok(())
    }
}

impl PreparedNativeDccOverlap {
    pub(super) fn snapshot(&self, im: &mut Images, readback: &mut Option<(hal::Buffer, hal::Memory, usize, u64)>) -> Result<NativeDccOverlapSnapshot, String> {
        self.current(im)?;
        let mut owners = Vec::with_capacity(self.owners.len());
        for owner in &self.owners {
            let key = owner.key;
            let bytes = im.read_back_slice_locked(owner.image, key.format, hal::Aspects::COLOR, key.width, key.height, 0, 0, 1, 1, readback, false)?;
            if bytes.len() as u64 != typed_bytes(key)? { return Err("DCC sibling typed extent changed".into()); }
            owners.push((owner.clone(), bytes));
        }
        self.current(im)?;
        let dcc = self.target.dcc.ok_or("metadata proof missing")?;
        let mut intervals = vec![(dcc.meta.base, dcc.meta.base + dcc.meta.span)];
        intervals.extend(self.owners.iter().map(|owner| (owner.meta.base, owner.meta.base + owner.meta.span)));
        intervals.sort_unstable();
        let mut union: Vec<(u64, u64)> = Vec::new();
        for (base, end) in intervals {
            if let Some(last) = union.last_mut().filter(|last| base <= last.1) { last.1 = last.1.max(end); }
            else { union.push((base, end)); }
        }
        let mut raw_metadata = Vec::new();
        for (base, end) in union {
            let mut bytes = vec![0u8; usize::try_from(end - base).map_err(|_| "metadata snapshot size overflow")?];
            let local = libc::iovec { iov_base: bytes.as_mut_ptr().cast(), iov_len: bytes.len() };
            let remote = libc::iovec { iov_base: base as *mut libc::c_void, iov_len: bytes.len() };
            let read = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
            if read != bytes.len() as isize { return Err("metadata owner range is not fully readable".into()); }
            raw_metadata.push((base, bytes));
        }
        Ok(NativeDccOverlapSnapshot { owners, target_generation: im.map[&self.target.key].write_gen, raw_metadata })
    }
}
