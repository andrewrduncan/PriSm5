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

struct Stream {
    digest: Digest,
    commands: u64,
    batches: u64,
    incomplete: BTreeSet<&'static str>,
}

impl Default for Stream {
    fn default() -> Self {
        Self {
            digest: Digest::new(),
            commands: 0,
            batches: 0,
            incomplete: BTreeSet::new(),
        }
    }
}

#[derive(Default)]
struct State {
    buffers: HashMap<vk::CommandBuffer, Stream>,
    queues: [Stream; 3],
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
            "HAL recording digest v1 iteration {iteration} queue {name}: {:016x}; {} batches, {} commands; coverage {}{}",
            stream.digest.finish(),
            stream.batches,
            stream.commands,
            if incomplete.is_empty() { "complete for schema v1" } else { "partial: " },
            reasons
        );
    }
}

pub(super) fn unsupported(reason: &'static str) {
    if ACTIVE.load(Ordering::Acquire) {
        if let Some(state) = STATE.lock().as_mut() {
            state.incomplete.insert(reason);
        }
    }
}

pub(super) fn direct(cb: vk::CommandBuffer) {
    if ACTIVE.load(Ordering::Acquire) {
        if let Some(state) = STATE.lock().as_mut() {
            state.buffers.entry(cb).or_default().incomplete.insert("direct recording path");
        }
    }
}

pub(super) fn direct_begin(cb: vk::CommandBuffer) {
    if ACTIVE.load(Ordering::Acquire) {
        if let Some(state) = STATE.lock().as_mut() {
            state.buffers.remove(&cb);
        }
    }
}

pub(super) fn light_barrier(cb: vk::CommandBuffer) {
    if ACTIVE.load(Ordering::Acquire) {
        if let Some(state) = STATE.lock().as_mut() {
            let stream = state.buffers.entry(cb).or_default();
            stream.digest.bytes(b"LightBarrier");
            stream.commands += 1;
        }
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
pub(super) fn emitted(cb: vk::CommandBuffer, op: &Op, list: &List, skip: u8) {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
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
pub(crate) fn submitted(queue: usize, buffers: &[vk::CommandBuffer], has_sync: bool) {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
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
            stream.incomplete.extend(recorded.incomplete.iter().copied());
        } else {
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
    // SAFETY: each use matches the type with which List::put stored the span.
    unsafe {
        std::slice::from_raw_parts(list.arena.as_ptr().add(span.at as usize).cast(), span.n as usize)
    }
}

fn encode(stream: &mut Stream, op: &Op, list: &List) {
    // Debug-only markers do not change the work recorded for the guest.
    if matches!(op, Op::LabelBegin(_) | Op::LabelEnd | Op::Checkpoint(_)) {
        return;
    }
    stream.commands += 1;
    let d = &mut stream.digest;
    macro_rules! tag {
        ($name:literal $(, $value:expr)* $(,)?) => {{
            d.bytes($name.as_bytes());
            $(d.u64($value as u64);)*
        }};
    }
    macro_rules! unresolved {
        ($reason:literal) => { stream.incomplete.insert($reason); };
    }
    match *op {
        Op::Begin(flags) => tag!("Begin", flags.as_raw()),
        Op::End => tag!("End"),
        Op::BindPipeline(point, _) => {
            tag!("BindPipeline", point.as_raw());
            unresolved!("pipeline identity");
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
        Op::BindSets(bp, _, first, sets, offsets) => {
            tag!("BindSets", bp.as_raw(), first, sets.n, offsets.n);
            d.words(items::<u32>(list, offsets));
            unresolved!("descriptor set identity");
        }
        Op::BindIndexBuffer(_, o, ty) => {
            tag!("BindIndexBuffer", o, ty.as_raw());
            unresolved!("buffer identity");
        }
        Op::BindVertexBuffers(first, buffers, offsets) => {
            tag!("BindVertexBuffers", first, buffers.n, offsets.n);
            for &o in items::<u64>(list, offsets) { d.u64(o); }
            unresolved!("buffer identity");
        }
        Op::Draw(a, b, c, e) => tag!("Draw", a, b, c, e),
        Op::DrawIndexed(a, b, c, e, f) => tag!("DrawIndexed", a, b, c, e, f),
        Op::DrawIndirect(_, o, n, s) => {
            tag!("DrawIndirect", o, n, s);
            unresolved!("buffer identity");
        }
        Op::DrawIndexedIndirect(_, o, n, s) => {
            tag!("DrawIndexedIndirect", o, n, s);
            unresolved!("buffer identity");
        }
        Op::DrawIndirectCount(_, o, _, ko, m, s) => {
            tag!("DrawIndirectCount", o, ko, m, s);
            unresolved!("buffer identity");
        }
        Op::DrawIndexedIndirectCount(_, o, _, ko, m, s) => {
            tag!("DrawIndexedIndirectCount", o, ko, m, s);
            unresolved!("buffer identity");
        }
        Op::DrawMeshTasks(x, y, z) => tag!("DrawMeshTasks", x, y, z),
        Op::DrawMeshTasksIndirect(_, o, n, s) => {
            tag!("DrawMeshTasksIndirect", o, n, s);
            unresolved!("buffer identity");
        }
        Op::Dispatch(x, y, z) => tag!("Dispatch", x, y, z),
        Op::DispatchBase(v) => {
            tag!("DispatchBase");
            d.words(&v);
        }
        Op::DispatchIndirect(_, o) => {
            tag!("DispatchIndirect", o);
            unresolved!("buffer identity");
        }
        Op::CopyBuffer(_, _, regions) => {
            tag!("CopyBuffer", regions.n);
            for r in items::<vk::BufferCopy>(list, regions) {
                d.u64(r.src_offset);
                d.u64(r.dst_offset);
                d.u64(r.size);
            }
            unresolved!("buffer identity");
        }
        Op::CopyImage(_, a, _, b, regions) => {
            tag!("CopyImage", a.as_raw(), b.as_raw(), regions.n);
            unresolved!("image copy fields and identity");
        }
        Op::BlitImage(_, a, _, b, regions, f) => {
            tag!("BlitImage", a.as_raw(), b.as_raw(), regions.n, f.as_raw());
            unresolved!("image blit fields and identity");
        }
        Op::CopyBufferToImage(_, _, layout, regions) => {
            tag!("CopyBufferToImage", layout.as_raw(), regions.n);
            unresolved!("image copy fields and identity");
        }
        Op::CopyImageToBuffer(_, layout, _, regions) => {
            tag!("CopyImageToBuffer", layout.as_raw(), regions.n);
            unresolved!("image copy fields and identity");
        }
        Op::UpdateBuffer(_, offset, span) => {
            tag!("UpdateBuffer", offset);
            d.bytes(items::<u8>(list, span));
            unresolved!("buffer identity");
        }
        Op::Marker(_, o, v) => {
            tag!("Marker", o, v);
            unresolved!("buffer identity");
        }
        Op::FillBuffer(_, o, n, v) => {
            tag!("FillBuffer", o, n, v);
            unresolved!("buffer identity");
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
        Op::BeginConditional(_, o) => {
            tag!("BeginConditional", o);
            unresolved!("buffer identity");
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
        Op::PushConstants(_, flags, offset, span) => {
            tag!("PushConstants", flags.as_raw(), offset);
            d.bytes(items::<u8>(list, span));
            unresolved!("pipeline layout identity");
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
        Op::PushDescriptors(bp, _, set, writes) => {
            tag!("PushDescriptors", bp.as_raw(), set, writes.n);
            for w in items::<vk::WriteDescriptorSet<'static>>(list, writes) {
                d.u32(w.dst_binding);
                d.u32(w.dst_array_element);
                d.u32(w.descriptor_count);
                d.u32(w.descriptor_type.as_raw() as u32);
            }
            unresolved!("descriptor contents and resource identity");
        }
        Op::External(_) => {
            tag!("External");
            unresolved!("external recording callback");
        }
        Op::LabelBegin(_) | Op::LabelEnd | Op::Checkpoint(_) => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
