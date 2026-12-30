//! Diagnostic command recording digest. Fold actual emitted command-buffer
//! contents into the queue stream only when the driver accepts a submission.
//! The first schema covers scalar commands and selected payloads; unresolved
//! resource identities and unsupported recording paths explicitly mark it partial.

use super::{List, Op, Span, SKIP_BEGIN, SKIP_END};
use crate::gpu::replay::Digest;
use ash::vk;
use parking_lot::Mutex;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};

static ACTIVE: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Resource identities survive individual replay iterations. Pipeline creation
/// may warm the store long before an iteration starts; record the source
/// SPIR-V and layout at creation, even for a binary-cache hit.
#[derive(Default)]
struct Identities {
    sets: HashMap<vk::DescriptorSetLayout, u64>,
    layouts: HashMap<vk::PipelineLayout, u64>,
    pipelines: HashMap<vk::Pipeline, u64>,
    buffers: HashMap<vk::Buffer, GuestBuffer>,
    images: HashMap<vk::Image, u64>,
    views: HashMap<vk::ImageView, u64>,
    samplers: HashMap<vk::Sampler, u64>,
}

#[derive(Clone, Copy)]
struct GuestBuffer {
    kind: &'static str,
    base: u64,
    bytes: u64,
    generation: Option<u64>,
}

static IDENTITIES: Mutex<Option<Identities>> = Mutex::new(None);

fn set_id(bindings: &[crate::gpu::hal::BindingDesc], push: bool) -> u64 {
    let mut d = Digest::new();
    d.bytes(b"descriptor-layout-v1");
    d.u32(u32::from(push));
    d.u64(bindings.len() as u64);
    for b in bindings {
        d.u32(b.binding);
        d.u32(b.kind as u32);
        d.u32(b.count);
        d.u32(b.stages.bits());
    }
    d.finish()
}

fn layout_id(set: Option<u64>, ranges: &[crate::gpu::hal::PushRange]) -> u64 {
    let mut d = Digest::new();
    d.bytes(b"pipeline-layout-v1");
    d.u32(u32::from(set.is_some()));
    if let Some(set) = set { d.u64(set); }
    d.u64(ranges.len() as u64);
    for r in ranges {
        d.u32(r.stages.bits());
        d.u32(r.offset);
        d.u32(r.size);
    }
    d.finish()
}

pub(crate) fn register_set(
    handle: vk::DescriptorSetLayout,
    bindings: &[crate::gpu::hal::BindingDesc],
    push: bool,
) {
    if !crate::gpu::replay::digest_enabled() { return; }
    IDENTITIES.lock().get_or_insert_with(Identities::default).sets.insert(handle, set_id(bindings, push));
}

pub(crate) fn register_layout(
    handle: vk::PipelineLayout,
    set: Option<vk::DescriptorSetLayout>,
    ranges: &[crate::gpu::hal::PushRange],
) {
    if !crate::gpu::replay::digest_enabled() { return; }
    let mut ids = IDENTITIES.lock();
    let ids = ids.get_or_insert_with(Identities::default);
    let set = match set {
        Some(set) => match ids.sets.get(&set) {
            Some(&id) => Some(id),
            None => { ids.layouts.remove(&handle); return; }
        },
        None => None,
    };
    ids.layouts.insert(handle, layout_id(set, ranges));
}

pub(crate) fn register_compute(
    built: &crate::gpu::hal::Built<vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout>,
    b: &crate::gpu::hal::ComputeBuild<'_>,
) {
    if !crate::gpu::replay::digest_enabled() { return; }
    let set = set_id(b.bindings, built.push);
    let layout = layout_id(Some(set), b.push_constants);
    let mut d = Digest::new();
    d.bytes(b"compute-program-v1");
    d.u64(layout);
    d.words(&crate::gpu::exec::module_code(b.spirv));
    d.u32(u32::from(b.cache_key.is_some()));
    if let Some(key) = b.cache_key { d.u64(key); }
    let mut ids = IDENTITIES.lock();
    let ids = ids.get_or_insert_with(Identities::default);
    ids.sets.insert(built.set_layout, set);
    ids.layouts.insert(built.layout, layout);
    ids.pipelines.insert(built.pipeline, d.finish());
}

pub(crate) fn register_graphics(
    built: &crate::gpu::hal::Built<vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout>,
    b: &crate::gpu::hal::GfxBuild<'_>,
) {
    if !crate::gpu::replay::digest_enabled() { return; }
    let set = set_id(b.bindings, built.push);
    let layout = layout_id(Some(set), b.push_constants);
    let mut d = Digest::new();
    d.bytes(b"graphics-program-v1");
    d.u64(layout);
    d.u64(b.cache_key);
    d.u32(b.topology_class as u32);
    d.u32(u32::from(b.patches));
    d.u32(u32::from(b.depth_clamp));
    d.u32(u32::from(b.viewport_clamp));
    d.u32(u32::from(b.fill));
    d.u32(b.depth.as_raw() as u32);
    d.u64(b.colors.len() as u64);
    for color in b.colors { d.u32(color.as_raw() as u32); }
    d.u64(b.blend.len() as u64);
    for blend in b.blend {
        d.u32(u32::from(blend.enable));
        d.u32(blend.src_color as u32);
        d.u32(blend.dst_color as u32);
        d.u32(blend.color_op as u32);
        d.u32(blend.src_alpha as u32);
        d.u32(blend.dst_alpha as u32);
        d.u32(blend.alpha_op as u32);
        d.u32(u32::from(blend.write_mask));
    }
    d.u64(b.stages.len() as u64);
    for stage in b.stages {
        d.u32(stage.kind as u32);
        d.words(&crate::gpu::exec::module_code(stage.spirv));
    }
    let mut ids = IDENTITIES.lock();
    let ids = ids.get_or_insert_with(Identities::default);
    ids.sets.insert(built.set_layout, set);
    ids.layouts.insert(built.layout, layout);
    ids.pipelines.insert(built.pipeline, d.finish());
}

pub(crate) fn register_internal_compute(
    pipeline: vk::Pipeline,
    b: &crate::gpu::hal::ComputeDesc<'_, vk::PipelineLayout>,
) {
    if !crate::gpu::replay::digest_enabled() { return; }
    let mut ids = IDENTITIES.lock();
    let ids = ids.get_or_insert_with(Identities::default);
    let Some(&layout) = ids.layouts.get(&b.layout) else {
        ids.pipelines.remove(&pipeline);
        return;
    };
    let mut d = Digest::new();
    d.bytes(b"internal-compute-v1");
    d.u64(layout);
    d.words(b.spirv);
    d.u32(u32::from(b.subgroup32));
    d.u32(u32::from(b.dispatch_base));
    ids.pipelines.insert(pipeline, d.finish());
}

pub(crate) fn register_internal_graphics(pipeline: vk::Pipeline, layout: vk::PipelineLayout, b: &crate::gpu::hal::vulkan_gpu::OwnGfx<'_>) {
    if !crate::gpu::replay::digest_enabled() { return; }
    let mut ids = IDENTITIES.lock();
    let ids = ids.get_or_insert_with(Identities::default);
    let Some(&layout) = ids.layouts.get(&layout) else {
        ids.pipelines.remove(&pipeline);
        return;
    };
    let mut d = Digest::new();
    d.bytes(b"internal-graphics-v1");
    d.u64(layout);
    d.words(b.vs);
    d.words(b.fs);
    d.u64(b.colors.len() as u64);
    for c in b.colors { d.u32(c.as_raw() as u32); }
    d.u32(b.depth.as_raw() as u32);
    d.u32(b.samples);
    d.u32(u32::from(b.per_sample));
    d.u32(b.stencil.map_or(u32::MAX, |(c, o)| (c as u32) << 8 | o as u32));
    d.u32(b.depth_test.map_or(u32::MAX, |c| c as u32));
    ids.pipelines.insert(pipeline, d.finish());
}

pub(super) fn forget_pipeline(handle: vk::Pipeline) {
    if !crate::gpu::replay::digest_enabled() { return; }
    if let Some(ids) = IDENTITIES.lock().as_mut() { ids.pipelines.remove(&handle); }
}

pub(super) fn forget_layout(handle: vk::PipelineLayout) {
    if !crate::gpu::replay::digest_enabled() { return; }
    if let Some(ids) = IDENTITIES.lock().as_mut() { ids.layouts.remove(&handle); }
}

pub(super) fn forget_set(handle: vk::DescriptorSetLayout) {
    if !crate::gpu::replay::digest_enabled() { return; }
    if let Some(ids) = IDENTITIES.lock().as_mut() { ids.sets.remove(&handle); }
}

fn pipeline_id(handle: vk::Pipeline) -> Option<u64> {
    IDENTITIES.lock().as_ref().and_then(|ids| ids.pipelines.get(&handle).copied())
}

fn pipeline_layout_id(handle: vk::PipelineLayout) -> Option<u64> {
    IDENTITIES.lock().as_ref().and_then(|ids| ids.layouts.get(&handle).copied())
}

pub(crate) fn register_guest_buffer(
    handle: vk::Buffer,
    kind: &'static str,
    base: u64,
    bytes: u64,
    generation: Option<u64>,
) {
    if !crate::gpu::replay::digest_enabled() { return; }
    IDENTITIES.lock().get_or_insert_with(Identities::default).buffers.insert(handle, GuestBuffer {
        kind, base, bytes, generation,
    });
}

pub(crate) fn register_guest_image(handle: vk::Image, key: crate::gpu::images::ImageKey) {
    if !crate::gpu::replay::digest_enabled() || key.base == 0 { return; }
    let mut d = Digest::new();
    d.bytes(b"guest-image-v1");
    d.u64(key.base);
    d.u32(key.format.as_raw() as u32);
    d.u32(key.width);
    d.u32(key.height);
    d.u32(key.layers);
    d.u32(key.levels);
    d.u32(u32::from(key.ty3d));
    d.u32(u32::from(key.cube));
    IDENTITIES.lock().get_or_insert_with(Identities::default).images.insert(handle, d.finish());
}

pub(crate) fn register_view(handle: vk::ImageView, image: vk::Image, v: &crate::gpu::hal::ViewDesc) {
    if !crate::gpu::replay::digest_enabled() { return; }
    let mut guard = IDENTITIES.lock();
    let ids = guard.get_or_insert_with(Identities::default);
    let Some(&image) = ids.images.get(&image) else {
        ids.views.remove(&handle);
        return;
    };
    let mut d = Digest::new();
    d.bytes(b"guest-image-view-v1");
    d.u64(image);
    d.u32(v.format.as_raw() as u32);
    d.u32(v.dim as u32);
    for component in v.swizzle { d.u32(component as u32); }
    d.u32(v.range.aspects.bits());
    d.u32(v.range.base_level);
    d.u32(v.range.levels);
    d.u32(v.range.base_layer);
    d.u32(v.range.layers);
    d.u32(v.usage as u32);
    d.u32(v.min_lod.to_bits());
    ids.views.insert(handle, d.finish());
}

/// `reduction`: what it makes of the texels under its filter (0 their blend, 1 the least, 2 the
/// greatest).
pub(crate) fn register_sampler(handle: vk::Sampler, s: &crate::gpu::hal::SamplerDesc, reduction: u32) {
    if !crate::gpu::replay::digest_enabled() { return; }
    let mut d = Digest::new();
    d.bytes(b"sampler-v1");
    d.u32(s.mag as u32);
    d.u32(s.min as u32);
    d.u32(s.mip as u32);
    for mode in s.address { d.u32(mode as u32); }
    d.u32(s.lod_bias.to_bits());
    d.u32(s.min_lod.to_bits());
    d.u32(s.max_lod.to_bits());
    d.u32(u32::from(s.anisotropy.is_some()));
    if let Some(value) = s.anisotropy { d.u32(value.to_bits()); }
    d.u32(u32::from(s.compare.is_some()));
    if let Some(value) = s.compare { d.u32(value as u32); }
    d.u32(s.border as u32);
    if reduction != 0 { d.u32(reduction); }
    IDENTITIES.lock().get_or_insert_with(Identities::default).samplers.insert(handle, d.finish());
}

pub(super) fn forget_buffer(handle: vk::Buffer) {
    if !crate::gpu::replay::digest_enabled() { return; }
    if let Some(ids) = IDENTITIES.lock().as_mut() { ids.buffers.remove(&handle); }
}
pub(super) fn forget_image(handle: vk::Image) {
    if !crate::gpu::replay::digest_enabled() { return; }
    if let Some(ids) = IDENTITIES.lock().as_mut() { ids.images.remove(&handle); }
}
pub(super) fn forget_view(handle: vk::ImageView) {
    if !crate::gpu::replay::digest_enabled() { return; }
    if let Some(ids) = IDENTITIES.lock().as_mut() { ids.views.remove(&handle); }
}
pub(super) fn forget_sampler(handle: vk::Sampler) {
    if !crate::gpu::replay::digest_enabled() { return; }
    if let Some(ids) = IDENTITIES.lock().as_mut() { ids.samplers.remove(&handle); }
}

fn buffer_identity(d: &mut Digest, incomplete: &mut BTreeSet<&'static str>, buffer: vk::Buffer, offset: u64) {
    let identity = IDENTITIES.lock().as_ref().and_then(|ids| ids.buffers.get(&buffer).copied());
    if let Some(b) = identity {
        d.bytes(b.kind.as_bytes());
        d.u64(b.base);
        d.u64(b.bytes);
        d.u64(offset);
        if let Some(generation) = b.generation {
            d.u64(generation);
        } else {
            incomplete.insert("buffer mapping generation");
        }
    } else {
        incomplete.insert("buffer identity");
    }
}

fn image_identity(d: &mut Digest, incomplete: &mut BTreeSet<&'static str>, image: vk::Image) {
    let id = IDENTITIES.lock().as_ref().and_then(|ids| ids.images.get(&image).copied());
    if let Some(id) = id {
        d.u64(id);
        incomplete.insert("image mapping generation");
    } else {
        incomplete.insert("image identity");
    }
}

fn view_identity(d: &mut Digest, incomplete: &mut BTreeSet<&'static str>, view: vk::ImageView) {
    if view == vk::ImageView::null() {
        d.bytes(b"null-view");
        return;
    }
    let id = IDENTITIES.lock().as_ref().and_then(|ids| ids.views.get(&view).copied());
    if let Some(id) = id {
        d.u64(id);
        incomplete.insert("image mapping generation");
    } else {
        incomplete.insert("image view identity");
    }
}

fn sampler_identity(d: &mut Digest, incomplete: &mut BTreeSet<&'static str>, sampler: vk::Sampler) {
    if sampler == vk::Sampler::null() {
        d.bytes(b"null-sampler");
        return;
    }
    let id = IDENTITIES.lock().as_ref().and_then(|ids| ids.samplers.get(&sampler).copied());
    if let Some(id) = id { d.u64(id); }
    else { incomplete.insert("sampler identity"); }
}

struct Stream {
    digest: Digest,
    commands: u64,
    batches: u64,
    incomplete_commands: u64,
    untracked_buffers: u64,
    incomplete: BTreeSet<&'static str>,
}

impl Default for Stream {
    fn default() -> Self {
        Self {
            digest: Digest::new(),
            commands: 0,
            batches: 0,
            incomplete_commands: 0,
            untracked_buffers: 0,
            incomplete: BTreeSet::new(),
        }
    }
}

#[derive(Default)]
struct State {
    buffers: HashMap<vk::CommandBuffer, Stream>,
    queues: [Stream; 3],
    unsupported_observations: u64,
    incomplete: BTreeSet<&'static str>,
}

pub(crate) fn begin_iteration() {
    *STATE.lock() = Some(State::default());
    ACTIVE.store(true, Ordering::Release);
}

pub(crate) fn end_iteration(iteration: u32, completed: bool) {
    ACTIVE.store(false, Ordering::Release);
    let Some(state) = STATE.lock().take() else { return };
    let submitted: u64 = state.queues.iter().map(|stream| stream.batches).sum();
    if submitted == 0 {
        crate::warn!("HAL recording digest v1 iteration {iteration}: no tracked submissions");
    }
    for (name, stream) in ["graphics", "compute", "copy"].into_iter().zip(state.queues) {
        if stream.batches == 0 {
            continue;
        }
        let mut incomplete = stream.incomplete;
        incomplete.insert("schema v1 resource identity coverage pending");
        incomplete.extend(state.incomplete.iter().copied());
        if !completed {
            incomplete.insert("iteration did not complete");
        }
        if stream.commands == 0 {
            incomplete.insert("no recorded commands");
        }
        let reasons = incomplete.iter().copied().collect::<Vec<_>>().join(", ");
        crate::info!(
            "HAL recording digest v1 iteration {iteration} queue {name}: {:016x}; {} batches, {} commands; {} encoded commands incomplete, {} untracked buffers, {} unsupported path observations across all queues; coverage {}{}",
            stream.digest.finish(),
            stream.batches,
            stream.commands,
            stream.incomplete_commands,
            stream.untracked_buffers,
            state.unsupported_observations,
            if incomplete.is_empty() { "complete for schema v1" } else { "partial: " },
            reasons
        );
    }
}

pub(super) fn unsupported(reason: &'static str) {
    if ACTIVE.load(Ordering::Acquire) {
        if let Some(state) = STATE.lock().as_mut() {
            state.unsupported_observations += 1;
            state.incomplete.insert(reason);
        }
    }
}

#[inline]
pub(super) fn active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

pub(super) fn light_barrier(cb: vk::CommandBuffer, stages: vk::PipelineStageFlags, barrier: &vk::MemoryBarrier<'_>) {
    if active() {
        let mut list = List::default();
        let memory = list.put(barrier, 1);
        let empty = Span { at: 0, n: 0 };
        emitted(cb, &Op::Barrier(stages, stages, vk::DependencyFlags::BY_REGION, memory, empty, empty), &list, 0);
    }
}

pub(super) fn fused_end(cb: vk::CommandBuffer) {
    if ACTIVE.load(Ordering::Acquire) {
        if let Some(state) = STATE.lock().as_mut() {
            let stream = state.buffers.entry(cb).or_default();
            stream.digest.bytes(b"End");
            stream.commands += 1;
        }
    }
}

/// Called after the final cuts/narrowing, before emitting the operation.
#[inline]
pub(super) fn emitted(cb: vk::CommandBuffer, op: &Op, list: &List, skip: u8) {
    if active() {
        emitted_active(cb, op, list, skip);
    }
}

#[cold]
#[inline(never)]
fn emitted_active(cb: vk::CommandBuffer, op: &Op, list: &List, skip: u8) {
    if matches!(op, Op::Begin(_)) && skip & SKIP_BEGIN != 0
        || matches!(op, Op::End) && skip & SKIP_END != 0
    {
        return;
    }
    let mut guard = STATE.lock();
    let Some(state) = guard.as_mut() else { return };
    if matches!(op, Op::Begin(_)) {
        state.buffers.remove(&cb);
    }
    let stream = state.buffers.entry(cb).or_default();
    encode(stream, op, list);
}

/// Only successful submissions are folded, while the device queue lock still
/// orders them. A command buffer may be submitted more than once.
#[inline]
pub(crate) fn submitted(queue: usize, buffers: &[vk::CommandBuffer], has_sync: bool) {
    if active() {
        submitted_active(queue, buffers, has_sync);
    }
}

#[cold]
#[inline(never)]
fn submitted_active(queue: usize, buffers: &[vk::CommandBuffer], has_sync: bool) {
    let mut guard = STATE.lock();
    let Some(state) = guard.as_mut() else { return };
    let stream = &mut state.queues[queue];
    stream.batches += 1;
    stream.digest.bytes(b"Submit");
    stream.digest.u64(buffers.len() as u64);
    if has_sync {
        stream.incomplete.insert("uncanonicalized semaphore dependencies");
    }
    for cb in buffers {
        if let Some(recorded) = state.buffers.get(cb) {
            // Digest::finish reads the value without consuming the recorded stream.
            stream.digest.u64(recorded.digest.value());
            stream.digest.u64(recorded.commands);
            stream.commands += recorded.commands;
            stream.incomplete_commands += recorded.incomplete_commands;
            stream.incomplete.extend(recorded.incomplete.iter().copied());
        } else {
            stream.untracked_buffers += 1;
            stream.digest.bytes(b"UnknownBuffer");
            stream.incomplete.insert("untracked command buffer");
        }
    }
}

/// The existing arena stores typed arrays (with alignment <= 8). Hash their
/// fields individually; pointer values and padding are allocation-dependent.
fn items<T>(list: &List, span: Span) -> &[T] {
    if span.n == 0 {
        return &[];
    }
    const { assert!(std::mem::align_of::<T>() <= 8) };
    assert!(
        (span.at as usize).checked_add((span.n as usize).checked_mul(std::mem::size_of::<T>()).expect("command arena size").div_ceil(8))
            .is_some_and(|end| end <= list.arena.len()),
        "command digest span outside arena"
    );
    // SAFETY: each use matches the type with which List::put stored the span.
    unsafe {
        std::slice::from_raw_parts(list.arena.as_ptr().add(span.at as usize).cast(), span.n as usize)
    }
}

/// Descriptor pointers in a deferred list encode arena word + 1. A
/// previously rebased pointer or malformed span is an incomplete digest;
/// never interpret an arbitrary pointer as an arena offset.
fn descriptor_span<T>(list: &List, pointer: *const T, count: u32) -> Option<Span> {
    let word = (pointer as usize).checked_sub(1)?;
    let bytes = (count as usize).checked_mul(std::mem::size_of::<T>())?;
    if word.checked_add(bytes.div_ceil(8))? > list.arena.len() {
        return None;
    }
    Some(Span { at: u32::try_from(word).ok()?, n: count })
}

fn encode(stream: &mut Stream, op: &Op, list: &List) {
    // Debug-only markers do not change the work recorded for the guest.
    if matches!(op, Op::LabelBegin(_) | Op::LabelEnd | Op::Checkpoint(_)) {
        return;
    }
    stream.commands += 1;
    let d = &mut stream.digest;
    let mut incomplete = BTreeSet::new();
    macro_rules! tag {
        ($name:literal $(, $value:expr)* $(,)?) => {{
            d.bytes($name.as_bytes());
            $(d.u64($value as u64);)*
        }};
    }
    macro_rules! unresolved {
        ($reason:literal) => { incomplete.insert($reason); };
    }
    match *op {
        Op::Begin(flags) => tag!("Begin", flags.as_raw()),
        Op::End => tag!("End"),
        Op::BindPipeline(point, pipeline) => {
            tag!("BindPipeline", point.as_raw());
            if let Some(id) = pipeline_id(pipeline) {
                d.u64(id);
            } else {
                unresolved!("pipeline identity");
            }
        }
        Op::Viewports(first, span) => {
            tag!("Viewports", first, span.n);
            for v in items::<vk::Viewport>(list, span) {
                for f in [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth] {
                    d.u32(f.to_bits());
                }
            }
        }
        Op::Scissors(first, span) => {
            tag!("Scissors", first, span.n);
            for r in items::<vk::Rect2D>(list, span) {
                d.u32(r.offset.x as u32);
                d.u32(r.offset.y as u32);
                d.u32(r.extent.width);
                d.u32(r.extent.height);
            }
        }
        Op::LineWidth(w) => tag!("LineWidth", w.to_bits()),
        Op::DepthBias(a, b, c) => tag!("DepthBias", a.to_bits(), b.to_bits(), c.to_bits()),
        Op::DepthBounds(a, b) => tag!("DepthBounds", a.to_bits(), b.to_bits()),
        Op::BlendConstants(v) => {
            tag!("BlendConstants");
            for f in v { d.u32(f.to_bits()); }
        }
        Op::StencilCompareMask(f, v) => tag!("StencilCompareMask", f.as_raw(), v),
        Op::StencilWriteMask(f, v) => tag!("StencilWriteMask", f.as_raw(), v),
        Op::StencilReference(f, v) => tag!("StencilReference", f.as_raw(), v),
        Op::BindSets(bp, layout, first, sets, offsets) => {
            tag!("BindSets", bp.as_raw(), first, sets.n, offsets.n);
            if let Some(id) = pipeline_layout_id(layout) { d.u64(id); }
            else { unresolved!("pipeline layout identity"); }
            d.words(items::<u32>(list, offsets));
            unresolved!("descriptor set identity");
        }
        Op::BindIndexBuffer(buffer, o, ty) => {
            tag!("BindIndexBuffer", o, ty.as_raw());
            buffer_identity(d, &mut incomplete, buffer, o);
        }
        Op::BindVertexBuffers(first, buffers, offsets) => {
            tag!("BindVertexBuffers", first, buffers.n, offsets.n);
            for (&buffer, &offset) in items::<vk::Buffer>(list, buffers).iter().zip(items::<u64>(list, offsets)) {
                buffer_identity(d, &mut incomplete, buffer, offset);
            }
        }
        Op::Draw(a, b, c, e) => tag!("Draw", a, b, c, e),
        Op::DrawIndexed(a, b, c, e, f) => tag!("DrawIndexed", a, b, c, e, f),
        Op::DrawIndirect(buffer, o, n, s) => {
            tag!("DrawIndirect", o, n, s);
            buffer_identity(d, &mut incomplete, buffer, o);
        }
        Op::DrawIndexedIndirect(buffer, o, n, s) => {
            tag!("DrawIndexedIndirect", o, n, s);
            buffer_identity(d, &mut incomplete, buffer, o);
        }
        Op::DrawIndirectCount(buffer, o, count, ko, m, s) => {
            tag!("DrawIndirectCount", o, ko, m, s);
            buffer_identity(d, &mut incomplete, buffer, o);
            buffer_identity(d, &mut incomplete, count, ko);
        }
        Op::DrawIndexedIndirectCount(buffer, o, count, ko, m, s) => {
            tag!("DrawIndexedIndirectCount", o, ko, m, s);
            buffer_identity(d, &mut incomplete, buffer, o);
            buffer_identity(d, &mut incomplete, count, ko);
        }
        Op::DrawMeshTasks(x, y, z) => tag!("DrawMeshTasks", x, y, z),
        Op::DrawMeshTasksIndirect(buffer, o, n, s) => {
            tag!("DrawMeshTasksIndirect", o, n, s);
            buffer_identity(d, &mut incomplete, buffer, o);
        }
        Op::Dispatch(x, y, z) => tag!("Dispatch", x, y, z),
        Op::DispatchBase(v) => {
            tag!("DispatchBase");
            d.words(&v);
        }
        Op::DispatchIndirect(buffer, o) => {
            tag!("DispatchIndirect", o);
            buffer_identity(d, &mut incomplete, buffer, o);
        }
        Op::CopyBuffer(src, dst, regions) => {
            tag!("CopyBuffer", regions.n);
            buffer_identity(d, &mut incomplete, src, 0);
            buffer_identity(d, &mut incomplete, dst, 0);
            for r in items::<vk::BufferCopy>(list, regions) {
                d.u64(r.src_offset);
                d.u64(r.dst_offset);
                d.u64(r.size);
            }
        }
        Op::CopyImage(src, a, dst, b, regions) => {
            tag!("CopyImage", a.as_raw(), b.as_raw(), regions.n);
            image_identity(d, &mut incomplete, src);
            image_identity(d, &mut incomplete, dst);
            unresolved!("image copy fields");
        }
        Op::BlitImage(src, a, dst, b, regions, f) => {
            tag!("BlitImage", a.as_raw(), b.as_raw(), regions.n, f.as_raw());
            image_identity(d, &mut incomplete, src);
            image_identity(d, &mut incomplete, dst);
            unresolved!("image blit fields");
        }
        Op::CopyBufferToImage(buffer, image, layout, regions) => {
            tag!("CopyBufferToImage", layout.as_raw(), regions.n);
            buffer_identity(d, &mut incomplete, buffer, 0);
            image_identity(d, &mut incomplete, image);
            unresolved!("image copy fields");
        }
        Op::CopyImageToBuffer(image, layout, buffer, regions) => {
            tag!("CopyImageToBuffer", layout.as_raw(), regions.n);
            image_identity(d, &mut incomplete, image);
            buffer_identity(d, &mut incomplete, buffer, 0);
            unresolved!("image copy fields");
        }
        Op::ResolveImage(src, a, dst, b, regions) => {
            tag!("ResolveImage", a.as_raw(), b.as_raw(), regions.n);
            image_identity(d, &mut incomplete, src);
            image_identity(d, &mut incomplete, dst);
            unresolved!("image resolve fields");
        }
        Op::UpdateBuffer(buffer, offset, span) => {
            tag!("UpdateBuffer", offset);
            d.bytes(items::<u8>(list, span));
            buffer_identity(d, &mut incomplete, buffer, offset);
        }
        Op::Marker(buffer, o, v) => {
            tag!("Marker", o, v);
            buffer_identity(d, &mut incomplete, buffer, o);
        }
        Op::FillBuffer(buffer, o, n, v) => {
            tag!("FillBuffer", o, n, v);
            buffer_identity(d, &mut incomplete, buffer, o);
        }
        Op::ClearColorImage(_, l, _, ranges) => {
            tag!("ClearColorImage", l.as_raw(), ranges.n);
            unresolved!("clear color fields and image identity");
        }
        Op::ClearDepthStencilImage(_, l, v, ranges) => {
            tag!("ClearDepthStencilImage", l.as_raw(), v.depth.to_bits(), v.stencil, ranges.n);
            unresolved!("clear ranges and image identity");
        }
        Op::ClearAttachments(c, r) => {
            tag!("ClearAttachments", c.n, r.n);
            unresolved!("clear attachment fields");
        }
        Op::BeginConditional(buffer, o) => {
            tag!("BeginConditional", o);
            buffer_identity(d, &mut incomplete, buffer, o);
        }
        Op::EndConditional => tag!("EndConditional"),
        Op::Barrier(a, b, f, memory, buffers, images) => {
            tag!("Barrier", a.as_raw(), b.as_raw(), f.as_raw(), memory.n, buffers.n, images.n);
            for r in items::<vk::MemoryBarrier<'static>>(list, memory) {
                d.u32(r.src_access_mask.as_raw());
                d.u32(r.dst_access_mask.as_raw());
                if !r.p_next.is_null() { unresolved!("barrier extension"); }
            }
            if buffers.n != 0 || images.n != 0 {
                unresolved!("barrier resource fields and identity");
            }
        }
        Op::BeginQuery(_, q, f) => {
            tag!("BeginQuery", q, f.as_raw());
            unresolved!("query pool identity");
        }
        Op::EndQuery(_, q) => {
            tag!("EndQuery", q);
            unresolved!("query pool identity");
        }
        Op::ResetQueryPool(_, first, n) => {
            tag!("ResetQueryPool", first, n);
            unresolved!("query pool identity");
        }
        Op::WriteTimestamp(stages, _, q) => {
            tag!("WriteTimestamp", stages.as_raw(), q);
            unresolved!("query pool identity");
        }
        Op::CopyQueryPoolResults(_, first, n, _, o, stride, flags) => {
            tag!("CopyQueryPoolResults", first, n, o, stride, flags.as_raw());
            unresolved!("query pool and buffer identity");
        }
        Op::PushConstants(layout, flags, offset, span) => {
            tag!("PushConstants", flags.as_raw(), offset);
            d.bytes(items::<u8>(list, span));
            if let Some(id) = pipeline_layout_id(layout) { d.u64(id); }
            else { unresolved!("pipeline layout identity"); }
        }
        Op::BeginRendering(flags, area, layers, mask, colors, depth, stencil) => {
            tag!("BeginRendering", flags.as_raw(), area.offset.x, area.offset.y, area.extent.width,
                area.extent.height, layers, mask, colors.n, depth != super::NONE, stencil != super::NONE);
            unresolved!("render attachment fields and identity");
        }
        Op::EndRendering => tag!("EndRendering"),
        Op::CullMode(v) => tag!("CullMode", v.as_raw()),
        Op::FrontFace(v) => tag!("FrontFace", v.as_raw()),
        Op::Topology(v) => tag!("Topology", v.as_raw()),
        Op::DepthTestEnable(v) => tag!("DepthTestEnable", v),
        Op::DepthWriteEnable(v) => tag!("DepthWriteEnable", v),
        Op::DepthCompareOp(v) => tag!("DepthCompareOp", v.as_raw()),
        Op::DepthBoundsTestEnable(v) => tag!("DepthBoundsTestEnable", v),
        Op::StencilTestEnable(v) => tag!("StencilTestEnable", v),
        Op::StencilOp(face, fail, pass, depth_fail, compare) => {
            tag!("StencilOp", face.as_raw(), fail.as_raw(), pass.as_raw(), depth_fail.as_raw(), compare.as_raw());
        }
        Op::RasterizerDiscardEnable(v) => tag!("RasterizerDiscardEnable", v),
        Op::DepthBiasEnable(v) => tag!("DepthBiasEnable", v),
        Op::PrimitiveRestartEnable(v) => tag!("PrimitiveRestartEnable", v),
        Op::PushDescriptors(bp, layout, set, writes) => {
            tag!("PushDescriptors", bp.as_raw(), set, writes.n);
            if let Some(id) = pipeline_layout_id(layout) { d.u64(id); }
            else { unresolved!("pipeline layout identity"); }
            for w in items::<vk::WriteDescriptorSet<'static>>(list, writes) {
                d.u32(w.dst_binding);
                d.u32(w.dst_array_element);
                d.u32(w.descriptor_count);
                d.u32(w.descriptor_type.as_raw() as u32);
                use vk::DescriptorType as T;
                match w.descriptor_type {
                    T::UNIFORM_BUFFER | T::STORAGE_BUFFER | T::UNIFORM_BUFFER_DYNAMIC | T::STORAGE_BUFFER_DYNAMIC => {
                        let Some(span) = descriptor_span(list, w.p_buffer_info, w.descriptor_count) else {
                            unresolved!("missing or rebased buffer descriptor data");
                            continue;
                        };
                        for info in items::<vk::DescriptorBufferInfo>(list, span) {
                            buffer_identity(d, &mut incomplete, info.buffer, info.offset);
                            d.u64(info.range);
                        }
                    }
                    T::SAMPLER | T::COMBINED_IMAGE_SAMPLER | T::SAMPLED_IMAGE | T::STORAGE_IMAGE | T::INPUT_ATTACHMENT => {
                        let Some(span) = descriptor_span(list, w.p_image_info, w.descriptor_count) else {
                            unresolved!("missing or rebased image descriptor data");
                            continue;
                        };
                        for info in items::<vk::DescriptorImageInfo>(list, span) {
                            if matches!(w.descriptor_type, T::SAMPLER | T::COMBINED_IMAGE_SAMPLER) {
                                sampler_identity(d, &mut incomplete, info.sampler);
                            }
                            if w.descriptor_type != T::SAMPLER {
                                view_identity(d, &mut incomplete, info.image_view);
                                d.u32(info.image_layout.as_raw() as u32);
                            }
                        }
                    }
                    _ => { unresolved!("unsupported descriptor contents"); }
                }
            }
        }
        Op::External(_) => {
            tag!("External");
            unresolved!("external recording callback");
        }
        Op::LabelBegin(_) | Op::LabelEnd | Op::Checkpoint(_) => unreachable!(),
    }
    if !incomplete.is_empty() {
        stream.incomplete_commands += 1;
        stream.incomplete.extend(incomplete);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_commands_are_counted_even_when_the_reason_repeats() {
        let mut stream = Stream::default();
        let list = List::default();
        encode(&mut stream, &Op::Draw(3, 1, 0, 0), &list);
        encode(&mut stream, &Op::DispatchIndirect(vk::Buffer::null(), 0), &list);
        encode(&mut stream, &Op::DispatchIndirect(vk::Buffer::null(), 4), &list);
        assert_eq!(stream.commands, 3);
        assert_eq!(stream.incomplete_commands, 2);
        assert!(stream.incomplete.contains("buffer identity"));
    }

    #[test]
    fn scalar_arguments_and_payloads_change_digest() {
        let mut list = List::default();
        let a = [1u8, 2, 3, 4];
        let b = [1u8, 2, 3, 5];
        let sa = list.put(a.as_ptr(), a.len() as u32);
        let sb = list.put(b.as_ptr(), b.len() as u32);
        let hash = |op| {
            let mut stream = Stream::default();
            encode(&mut stream, &op, &list);
            stream.digest.value()
        };
        assert_ne!(hash(Op::Draw(3, 1, 0, 0)), hash(Op::Draw(6, 1, 0, 0)));
        assert_ne!(hash(Op::Dispatch(1, 2, 3)), hash(Op::Dispatch(1, 3, 2)));
        assert_ne!(
            hash(Op::UpdateBuffer(vk::Buffer::null(), 0, sa)),
            hash(Op::UpdateBuffer(vk::Buffer::null(), 0, sb))
        );
    }
}
