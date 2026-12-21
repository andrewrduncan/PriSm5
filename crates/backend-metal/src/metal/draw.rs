//! Native render passes and mesh pipeline recording.
use super::*;
use crate::tiling;
use guest_gpu::ir::Draw;
use image::{AttachmentPlane, CopyImage, GpuUpload};
use shader_msl::Graphics;
use std::{
    hash::{Hash, Hasher},
    sync::{Arc, OnceLock},
};

type RenderPipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type DepthState = Retained<ProtocolObject<dyn MTLDepthStencilState>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Target {
    address: u64,
    width: u32,
    height: u32,
    swizzle: u32,
    format: MTLPixelFormat,
    bytes: u32,
    class: u8,
    permutation: [u8; 4],
    dcc: Option<metadata::Dcc>,
    levels: u32,
    layers: u32,
    mip: u32,
    slice: u32,
    volume: bool,
}

/// Hash once when the guest program is read, with exact equality on collisions.
#[derive(Clone)]
pub(super) struct Program {
    pub(super) hash: u64,
    pub(super) words: Arc<[u32]>,
    resources: Arc<Mutex<ProgramResources>>,
}
type ProgramResources = HashMap<(u16, u16), image::BufferPlan>;

impl PartialEq for Program {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.words == other.words
    }
}
impl Eq for Program {}
impl std::fmt::Debug for Program {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Program").field("hash", &self.hash).field("words", &self.words).finish()
    }
}
impl Program {
    pub(super) fn new(words: &[u32]) -> Self {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        words.hash(&mut hasher);
        Self {
            hash: hasher.finish(),
            words: Arc::from(words),
            resources: Arc::default(),
        }
    }

    pub(super) fn buffer_resources(&self, user_sgprs: u16, user_base: u16) -> image::BufferPlan {
        self.resources.lock().unwrap().entry((user_sgprs, user_base))
            .or_insert_with(|| image::buffer_resources(&self.words, user_sgprs, user_base)).clone()
    }
}
impl Hash for Program {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash.hash(state);
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    rectangles: bool,
    vertex: bool,
    gs: Program,
    ps: Program,
    shader: Graphics,
    formats: [MTLPixelFormat; 8],
    depth: MTLPixelFormat,
    stencil: MTLPixelFormat,
    blends: [u32; 8],
    masks: u32,
}

// Preserve the persistent archive identity of existing triangle pipelines.
impl std::fmt::Debug for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut key = f.debug_struct("Key");
        if self.rectangles { key.field("rectangles", &true); }
        if self.vertex { key.field("vertex", &true); }
        key.field("gs", &self.gs).field("ps", &self.ps).field("shader", &self.shader)
            .field("formats", &self.formats).field("depth", &self.depth);
        if self.stencil != MTLPixelFormat::Invalid { key.field("stencil", &self.stencil); }
        key.field("blends", &self.blends).field("masks", &self.masks).finish()
    }
}

#[derive(Clone)]
struct Compiled {
    pipeline: RenderPipeline,
    mesh_images: Vec<shader_msl::ImageBinding>,
    fragment_images: Vec<shader_msl::ImageBinding>,
    mesh_buffers: image::BufferPlan,
    fragment_buffers: image::BufferPlan,
}

#[derive(Default)]
pub(super) struct Cache {
    pipelines: HashMap<Key, Arc<OnceLock<Result<Compiled, String>>>>,
    depth: HashMap<[u32; 4], DepthState>,
    vertex_routes: HashMap<(Program, Program, bool), bool>,
    attachments: HashMap<(Target, u64), Attachment>,
    attachment_bytes: usize,
}

#[derive(Clone)]
struct Attachment {
    texture: Texture,
    cpu_copy: Option<CopyImage>,
    gpu_copy: Option<Arc<GpuUpload>>,
}

impl Cache {
    pub(super) fn invalidate_attachments(&mut self, range: &Range<u64>) {
        self.attachments.retain(|(target, _), attachment| {
            let plane = target_layout(*target).map_or(target.address..target.address + 1, |layout| target.range(&layout));
            let keep = plane.start >= range.end || range.start >= plane.end;
            if !keep {
                self.attachment_bytes -= attachment.bytes();
            }
            keep
        });
    }
}

impl Attachment {
    fn bytes(&self) -> usize {
        MTLResource::allocatedSize(&*self.texture)
            + self.cpu_copy.as_ref().map_or(0, |copy| MTLResource::allocatedSize(&*copy.staging))
            + self.gpu_copy.as_ref().map_or(0, |copy| copy.scratch_bytes())
    }
}

pub(super) struct Pass {
    targets: [Option<Target>; 10],
    desc: Retained<MTLRenderPassDescriptor>,
    draws: Vec<DrawRecord>,
    resources: Option<(Buffer, Arc<DrawResources>)>,
    attachments: [Option<Attachment>; 10],
    depth_stencil_written: [bool; 2],
    ownership_marked: [bool; 10],
    pipeline_key: Option<Key>,
    compiled: Option<Compiled>,
    depth_key: Option<[u32; 4]>,
    depth: Option<DepthState>,
    generations: [Option<u64>; 10],
    htile: Option<(metadata::Htile, Target, Option<Target>)>,
}

#[derive(Clone, Copy)]
struct Dynamic {
    viewport: MTLViewport,
    scissor: MTLScissorRect,
    cull: MTLCullMode,
    winding: MTLWinding,
    blend: [f32; 4],
    bias: [f32; 3],
    depth_clip: MTLDepthClipMode,
}

impl Dynamic {
    fn bind(&self, enc: &ProtocolObject<dyn MTLRenderCommandEncoder>, previous: Option<&Self>) {
        if previous.is_none_or(|p| p.viewport != self.viewport) {
            enc.setViewport(self.viewport);
        }
        if previous.is_none_or(|p| p.scissor != self.scissor) {
            enc.setScissorRect(self.scissor);
        }
        if previous.is_none_or(|p| p.cull != self.cull) {
            enc.setCullMode(self.cull);
        }
        if previous.is_none_or(|p| p.winding != self.winding) {
            enc.setFrontFacingWinding(self.winding);
        }
        if previous.is_none_or(|p| p.blend != self.blend) {
            let [r, g, b, a] = self.blend;
            enc.setBlendColorRed_green_blue_alpha(r, g, b, a);
        }
        if previous.is_none_or(|p| p.depth_clip != self.depth_clip) {
            enc.setDepthClipMode(self.depth_clip);
        }
        if previous.is_none_or(|p| p.bias != self.bias) {
            let [units, scale, clamp] = self.bias;
            enc.setDepthBias_slopeScale_clamp(units, scale, clamp);
        }
    }
}

/// Resolved register values and resources at a draw's position in the work list.
struct DrawRecord {
    dynamic: Dynamic,
    pipeline: RenderPipeline,
    depth: DepthState,
    stencil: Option<[u32; 2]>,
    table: Buffer,
    resources: Arc<DrawResources>,
    snapshot: Option<Buffer>,
    images: [Option<Arc<image::Bound>>; 2],
    user: [[u32; 32]; 2],
    bases: [u64; 2],
    args: Args,
    vertex: bool,
    groups: u32,
    instances: u32,
    mesh_threads: u32,
}

struct DrawResources {
    _buffers: Vec<Buffer>,
    pointers: Vec<NonNull<ProtocolObject<dyn MTLResource>>>,
}

type RenderEncoder = Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>;

struct DrawChunk<'a> {
    encoder: RenderEncoder,
    draws: &'a [DrawRecord],
}

// Each worker exclusively owns its child encoder. Draw records and retained
// Metal resources are read-only for the duration of the scoped recording.
unsafe impl Send for DrawChunk<'_> {}

impl DrawChunk<'_> {
    fn record(self) {
        autoreleasepool(|_| {
            let enc = &self.encoder;
            let mut previous: Option<&DrawRecord> = None;
            for draw in self.draws {
                let stages = if draw.vertex { MTLRenderStages::Vertex } else { MTLRenderStages::Mesh };
                let route_changed = previous.is_none_or(|p| p.vertex != draw.vertex);
                draw.dynamic.bind(enc, previous.map(|p| &p.dynamic));
                if previous.is_none_or(|p| !std::ptr::eq(&*p.pipeline, &*draw.pipeline)) {
                    enc.setRenderPipelineState(&draw.pipeline);
                }
                if previous.is_none_or(|p| !std::ptr::eq(&*p.depth, &*draw.depth)) {
                    enc.setDepthStencilState(Some(&draw.depth));
                }
                if let Some([front, back]) = draw.stencil
                    && previous.is_none_or(|p| p.stencil != draw.stencil)
                {
                    enc.setStencilFrontReferenceValue_backReferenceValue(front, back);
                }
                if route_changed || previous.is_none_or(|p| !std::ptr::eq(&*p.table, &*draw.table)) {
                    unsafe {
                        if let Some(first) = draw.resources.pointers.first() {
                            enc.useResources_count_usage_stages(
                                NonNull::from(first), draw.resources.pointers.len(),
                                MTLResourceUsage::Read | MTLResourceUsage::Write,
                                stages | MTLRenderStages::Fragment,
                            );
                        }
                        if draw.vertex {
                            enc.setVertexBuffer_offset_atIndex(Some(&draw.table), 0, REGION_BUFFER);
                        } else {
                            enc.setMeshBuffer_offset_atIndex(Some(&draw.table), 0, REGION_BUFFER);
                        }
                        enc.setFragmentBuffer_offset_atIndex(Some(&draw.table), 0, REGION_BUFFER);
                    }
                }
                if let Some(snapshot) = &draw.snapshot {
                    enc.useResource_usage_stages(ProtocolObject::from_ref(&**snapshot),
                        MTLResourceUsage::Read, stages | MTLRenderStages::Fragment);
                }
                for (images, stages) in draw.images.iter().zip([stages, MTLRenderStages::Fragment]) {
                    if let Some(images) = images {
                        images.bind_render(enc, stages);
                    }
                }
                unsafe {
                    let geometry_bytes = |pointer, size, index| {
                        if draw.vertex {
                            enc.setVertexBytes_length_atIndex(pointer, size, index);
                        } else {
                            enc.setMeshBytes_length_atIndex(pointer, size, index);
                        }
                    };
                    if route_changed || previous.is_none_or(|p| p.user[0] != draw.user[0]) {
                        geometry_bytes(NonNull::from(&draw.user[0]).cast(), 128, USER_BUFFER);
                    }
                    if previous.is_none_or(|p| p.user[1] != draw.user[1]) {
                        enc.setFragmentBytes_length_atIndex(NonNull::from(&draw.user[1]).cast(), 128, USER_BUFFER);
                    }
                    if route_changed || previous.is_none_or(|p| p.bases[0] != draw.bases[0]) {
                        geometry_bytes(NonNull::from(&draw.bases[0]).cast(), 8, CODE_BASE_BUFFER);
                    }
                    if previous.is_none_or(|p| p.bases[1] != draw.bases[1]) {
                        enc.setFragmentBytes_length_atIndex(NonNull::from(&draw.bases[1]).cast(), 8, CODE_BASE_BUFFER);
                    }
                    geometry_bytes(NonNull::from(&draw.args).cast(), std::mem::size_of::<Args>(), 6);
                    if draw.vertex {
                        enc.drawPrimitives_vertexStart_vertexCount_instanceCount(
                            MTLPrimitiveType::Triangle, 0, draw.args.count as usize, draw.instances as usize,
                        );
                    } else {
                        enc.drawMeshThreadgroups_threadsPerObjectThreadgroup_threadsPerMeshThreadgroup(
                            size([draw.groups, draw.instances, 1]), size([1, 1, 1]), size([draw.mesh_threads, 1, 1]),
                        );
                    }
                }
                previous = Some(draw);
            }
            enc.endEncoding();
        });
    }
}

impl Pass {
    fn record(&self, command: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<(), String> {
        let chunk_size = parallel::chunk_size(self.draws.len());
        if chunk_size < self.draws.len() {
            let parallel = command.parallelRenderCommandEncoderWithDescriptor(&self.desc)
                .ok_or("parallel render encoder")?;
            let result = std::thread::scope(|scope| {
                for draws in self.draws.chunks(chunk_size) {
                    // Metal executes children in the order they are created.
                    let encoder = parallel.renderCommandEncoder().ok_or("render child encoder")?;
                    let chunk = DrawChunk { encoder, draws };
                    scope.spawn(move || chunk.record());
                }
                Ok(())
            });
            parallel.endEncoding();
            result
        } else {
            let encoder = command.renderCommandEncoderWithDescriptor(&self.desc).ok_or("render encoder")?;
            DrawChunk { encoder, draws: &self.draws }.record();
            Ok(())
        }
    }

    pub(super) fn end(self, span: &mut Span) -> Result<(), String> {
        self.record(span.command_buffer(GpuPurpose::Draw))?;
        let colors = self.targets[..8].iter().zip(self.generations).filter_map(|(target, generation)| {
            let target = target.as_ref()?;
            if target.mip != 0 || target.slice != 0 { return None; }
            use present::DisplayFormat as D;
            use MTLPixelFormat as P;
            let format = match (target.format, target.permutation) {
                (P::RGBA8Unorm | P::RGBA8Unorm_sRGB, [0, 1, 2, 3]) => Some(D::Rgba8Srgb),
                (P::BGRA8Unorm | P::BGRA8Unorm_sRGB, [0, 1, 2, 3]) => Some(D::Bgra8Srgb),
                (P::RGB10A2Unorm, [0, 1, 2, 3]) => Some(D::A2B10G10R10),
                (P::RGB10A2Unorm, [2, 1, 0, 3]) => Some(D::A2R10G10B10),
                _ => None,
            };
            Some((target.address, present::RenderedColor {
                generation: generation?,
                width: target.width,
                height: target.height,
                swizzle: target.swizzle,
                format,
            }))
        });
        span.pending_colors.extend(colors);
        Ok(())
    }
}

// CB_COLORn register layout and format/swap rules: runtime gpu/exec/draw.rs
// color_surface and gpu/images.rs cb_layout. ATTRIB3 supplies COLOR_SW_MODE.
fn color(ctx: &impl Fn(u32) -> u32, n: u32) -> Result<Option<Target>, String> {
    let r = |o| ctx(0x28c60 + 0x3c * n + o);
    let info = r(0x10);
    let fmt = (info >> 2) & 31;
    if fmt == 0 {
        return Ok(None);
    }
    let cmask = u64::from(r(0x1c)) << 8 | u64::from(ctx(0x28e60 + 4 * n) & 255) << 40;
    if info & (1 << 28) == 0 && info & (1 << 13) != 0 && cmask != 0 {
        return Err("CMASK render target".into());
    }
    let view = r(0xc);
    let attrib2 = ctx(0x28ec0 + 4 * n);
    let attrib3 = ctx(0x28ee0 + 4 * n);
    let levels = (attrib2 >> 28) + 1;
    let mip = view >> 26;
    let slice = view & 0x1fff;
    let declared_layers = (attrib3 & 0x1fff) + 1;
    trace_target_view("color", view, attrib2, attrib3, info);
    let volume = (attrib3 >> 24) & 3 == 2;
    let swizzle = (attrib3 >> 14) & 31;
    if volume && (!matches!(swizzle, 0 | 9) || levels != 1) {
        return Err("unsupported tiled or mipmapped volume render target".into());
    }
    if (view >> 13) & 0x1fff != slice {
        return Err("layered color render target".into());
    }
    // The G-buffer selects array slices through CB_COLOR_VIEW with no
    // array depth in ATTRIB3. A 3D texture still uses the declared depth.
    let layers = if volume { declared_layers } else { declared_layers.max(slice + 1) };
    validate_target_view(((attrib2 >> 14) & 0x3fff) + 1, (attrib2 & 0x3fff) + 1, levels, layers, mip, slice)?;
    let number = (info >> 8) & 7;
    let (id, bytes) = match (fmt, number) {
        (1, 0) => (1, 1),
        (2, 0) => (7, 2),
        (2, 7) => (13, 2),
        (3, 0) => (14, 2),
        (4, 4) => (20, 4),
        (4, 5) => (21, 4),
        (4, 7) => (22, 4),
        (5, 0) => (23, 4),
        (5, 7) => (29, 4),
        (9, 0) => (44, 4),
        (10, 0) => (56, 4),
        (10, 6) => (130, 4),
        (11, 4) => (62, 8),
        (11, 5) => (63, 8),
        (11, 7) => (64, 8),
        (12, 0) => (65, 8),
        (12, 7) => (71, 8),
        (14, 4) => (75, 16),
        (14, 5) => (76, 16),
        (14, 7) => (77, 16),
        _ => return Err(format!("color target format {fmt}/{number}")),
    };
    let (mut format, class) = if id == 44 {
        (MTLPixelFormat::RGB10A2Unorm, 0)
    } else {
        image::pixel_format(id)?
    };
    let components = match fmt {
        1 | 2 | 4 => 1,
        3 | 5 | 11 => 2,
        _ => 4,
    };
    let swap = (info >> 11) & 3;
    let permutation = if swap == 1 && matches!(format, MTLPixelFormat::RGBA8Unorm | MTLPixelFormat::RGBA8Unorm_sRGB) {
        format = if format == MTLPixelFormat::RGBA8Unorm_sRGB {
            MTLPixelFormat::BGRA8Unorm_sRGB
        } else {
            MTLPixelFormat::BGRA8Unorm
        };
        [0, 1, 2, 3]
    } else {
        match (components, swap) {
            (_, 0) => [0, 1, 2, 3],
            (1, s) => [s as u8, 1, 2, 3],
            (2, 1) => [0, 3, 2, 3],
            (2, 2) => [1, 0, 2, 3],
            (2, 3) => [3, 0, 2, 3],
            (4, 1) => [2, 1, 0, 3],
            (4, 2) => [3, 2, 1, 0],
            (4, 3) => [3, 0, 1, 2],
            _ => return Err("color target component swap".into()),
        }
    };
    let attrib = r(0x14);
    if (attrib >> 12) & 0x3f != 0 {
        return Err("MSAA".into());
    }
    let size = attrib2;
    let address = u64::from(r(0)) << 8 | u64::from(ctx(0x28e40 + 4 * n) & 255) << 40;
    let mut target = Target {
        address,
        width: ((size >> 14) & 0x3fff) + 1,
        height: (size & 0x3fff) + 1,
        swizzle,
        format,
        bytes,
        class: class as u8,
        permutation,
        dcc: None, levels, layers, mip, slice, volume,
    };
    if info & (1 << 28) != 0 {
        let control = r(0x18);
        let meta = u64::from(r(0x34)) << 8 | u64::from(ctx(0x28ea0 + 4 * n) & 255) << 40;
        if layers != 1 || volume { return Err("array or volume DCC render target".into()); }
        if address == 0 || address % 65536 != 0 || meta == 0
            || target.swizzle != 27 || (attrib3 >> 24) & 3 != 1 || (attrib3 >> 27) & 7 != 1
            || (control >> 2) & 3 != 2 || control & (1 << 22) != 0
        {
            return Err("unsupported DCC render target layout".into());
        }
        target.dcc = Some(metadata::Dcc {
            data: address, meta, width: target.width, height: target.height, format,
            bytes, pipe_aligned: attrib3 & (1 << 30) != 0, clear: [r(0x2c), r(0x30)],
        });
    }
    Ok(Some(target))
}

fn trace_target_view(kind: &'static str, view: u32, size: u32, layout: u32, flags: u32) {
    if view != 0 && std::env::var_os("DS_METAL_TRACE_TARGET_VIEWS").is_some() {
        static SEEN: std::sync::LazyLock<Mutex<std::collections::HashSet<(&'static str, u32, u32, u32, u32)>>> =
            std::sync::LazyLock::new(Mutex::default);
        if SEEN.lock().unwrap().insert((kind, view, size, layout, flags)) {
            eprintln!("Metal {kind} view={view:08x} size={size:08x} layout={layout:08x} flags={flags:08x}");
        }
    }
}

fn validate_target_view(width: u32, height: u32, levels: u32, layers: u32, mip: u32, slice: u32) -> Result<(), String> {
    if mip >= levels || levels > width.max(height).ilog2() + 1 || slice >= layers || layers > 2048 {
        return Err("render target subresource bounds".into());
    }
    Ok(())
}

impl Target {
    fn range(self, layout: &tiling::Layout) -> Range<u64> {
        if layout.thick() {
            let group = layout.padded_slices(1);
            let start = self.address + u64::from(self.slice / group * group) * layout.slice_size;
            return start..start + u64::from(group) * layout.slice_size;
        }
        image::plane_range(layout, self.address, self.bytes as usize, self.mip as usize, self.slice)
    }

    fn extent(self) -> (u32, u32) {
        ((self.width >> self.mip).max(1), (self.height >> self.mip).max(1))
    }
}

fn depth_plane(ctx: &impl Fn(u32) -> u32, mut target: Target, levels: u32) -> Result<Option<Target>, String> {
    let view = ctx(0x28008);
    let slice = view & 0x1fff;
    let slice_max = ((view >> 13) & 0x7ff) | ((view >> 30) << 11);
    let mip = (view >> 26) & 15;
    trace_target_view("depth/stencil", view, ctx(0x2801c), ctx(0x28040), ctx(0x28044));
    if slice != slice_max {
        return Err("layered depth/stencil render target".into());
    }
    validate_target_view(target.width, target.height, levels, slice + 1, mip, slice)?;
    target.levels = levels;
    target.layers = slice + 1;
    target.mip = mip;
    target.slice = slice;
    Ok(Some(target))
}

// DB_* bases, sizes, formats and swizzle: runtime gpu/exec/draw.rs depth_surface.
fn depth(ctx: &impl Fn(u32) -> u32) -> Result<Option<Target>, String> {
    let z = ctx(0x28040);
    let (format, bytes) = match z & 3 {
        0 => return Ok(None),
        1 => (MTLPixelFormat::Depth16Unorm, 2),
        3 => (MTLPixelFormat::Depth32Float, 4),
        _ => return Err("depth format".into()),
    };
    if z & (3 << 2) != 0 {
        return Err("MSAA depth".into());
    }
    let addr = |lo, hi| u64::from(ctx(lo)) << 8 | u64::from(ctx(hi) & 255) << 40;
    let address = addr(0x28048, 0x28068);
    if address != addr(0x28050, 0x28070) {
        return Err("different depth read/write bases".into());
    }
    let size = ctx(0x2801c);
    depth_plane(ctx, Target {
        address,
        width: (size & 0x3fff) + 1,
        height: ((size >> 16) & 0x3fff) + 1,
        format,
        bytes,
        swizzle: (z >> 4) & 31,
        class: 0,
        permutation: [0, 1, 2, 3],
        dcc: None, levels: 1, layers: 1, mip: 0, slice: 0, volume: false,
    }, ((z >> 16) & 15) + 1)
}

fn stencil(ctx: &impl Fn(u32) -> u32) -> Result<Option<Target>, String> {
    let info = ctx(0x28044);
    if info & 1 == 0 { return Ok(None); }
    let addr = |lo, hi| u64::from(ctx(lo)) << 8 | u64::from(ctx(hi) & 255) << 40;
    let address = addr(0x2804c, 0x2806c);
    if address != addr(0x28054, 0x28074) {
        return Err("different stencil read/write bases".into());
    }
    let size = ctx(0x2801c);
    depth_plane(ctx, Target {
        address, width: (size & 0x3fff) + 1, height: ((size >> 16) & 0x3fff) + 1,
        format: MTLPixelFormat::Stencil8, bytes: 1, swizzle: (info >> 4) & 31,
        class: 1, permutation: [0, 1, 2, 3], dcc: None, levels: 1, layers: 1, mip: 0, slice: 0, volume: false,
    }, ((ctx(0x28040) >> 16) & 15) + 1)
}

fn stencil_state(ops: u32, compare: u32, refs: u32) -> Result<Retained<MTLStencilDescriptor>, String> {
    let op = |value| Ok(match value & 15 {
        0 => MTLStencilOperation::Keep,
        1 => MTLStencilOperation::Zero,
        3 => MTLStencilOperation::Replace,
        4 if (refs >> 24) & 255 == refs & 255 => MTLStencilOperation::Replace,
        5 => MTLStencilOperation::IncrementClamp,
        6 => MTLStencilOperation::DecrementClamp,
        7 => MTLStencilOperation::Invert,
        8 => MTLStencilOperation::IncrementWrap,
        9 => MTLStencilOperation::DecrementWrap,
        _ => return Err("unsupported stencil operation".to_string()),
    });
    let desc = MTLStencilDescriptor::new();
    desc.setStencilCompareFunction(MTLCompareFunction((compare & 7) as usize));
    desc.setStencilFailureOperation(op(ops)?);
    desc.setDepthStencilPassOperation(op(ops >> 4)?);
    desc.setDepthFailureOperation(op(ops >> 8)?);
    desc.setReadMask((refs >> 8) & 255);
    desc.setWriteMask((refs >> 16) & 255);
    Ok(desc)
}

impl image::SurfaceKey {
    fn target(t: Target, generation: u64) -> Self {
        Self {
            address: t.address, generation, format: t.format, width: t.width, height: t.height,
            layers: t.layers, levels: t.levels, swizzle: t.swizzle, first_level: 0, first_slice: 0,
            texture_type: if t.volume { MTLTextureType::Type3D }
                else if t.layers > 1 { MTLTextureType::Type2DArray } else { MTLTextureType::Type2D },
        }
    }
}

fn target_layout(t: Target) -> Result<tiling::Layout, String> {
    let elem = t.bytes.trailing_zeros();
    let layout = if t.volume && t.swizzle == 9 {
        tiling::standard_volume(elem, t.width, t.height)
    } else {
        tiling::layout(t.swizzle, elem, t.width, t.height, t.levels)
    };
    layout.ok_or_else(|| "render target swizzle".into())
}

fn texture(
    device: &Device,
    regions: &Regions,
    t: Target,
    is_depth: bool,
    existing: Option<Texture>,
) -> Result<(Texture, Option<CopyImage>), String> {
    let layout = target_layout(t)?;
    let plane = t.range(&layout);
    let (base, region) = regions
        .find(plane.start, plane.end - plane.start)
        .ok_or("unmapped render target")?;
    let offset = (plane.start - base) as usize;
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            t.format,
            t.width as usize,
            t.height as usize,
            t.levels > 1,
        )
    };
    unsafe {
        desc.setMipmapLevelCount(t.levels as usize);
        if t.volume {
            desc.setTextureType(MTLTextureType::Type3D);
            desc.setDepth(t.layers as usize);
        } else if t.layers > 1 {
            desc.setTextureType(MTLTextureType::Type2DArray);
            desc.setArrayLength(t.layers as usize);
        }
    }
    desc.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead | MTLTextureUsage::PixelFormatView
        | if image::target_storage(t.format) { MTLTextureUsage::ShaderWrite } else { MTLTextureUsage::Unknown });
    desc.setStorageMode(MTLStorageMode::Shared);
    let alignment = if is_depth {
        0
    } else {
        device.minimumLinearTextureAlignmentForPixelFormat(t.format)
    };
    let row = layout.mips[0].pitch as usize * t.bytes as usize;
    if existing.is_none() && !is_depth
        && t.levels == 1 && t.layers == 1 && !t.volume
        && t.swizzle == 0
        && alignment != 0
        && offset % alignment == 0
        && row % alignment == 0
    {
        if let Some(tex) = region
            .buffer
            .newTextureWithDescriptor_offset_bytesPerRow(&desc, offset, row)
        {
            return Ok((tex, None));
        }
    }
    let (width, height) = t.extent();
    let staging_desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            t.format, width as usize, height as usize, false,
        )
    };
    staging_desc.setStorageMode(MTLStorageMode::Shared);
    let staging = device
        .newTextureWithDescriptor(&staging_desc)
        .ok_or("render staging allocation")?;
    desc.setStorageMode(MTLStorageMode::Private);
    let texture = existing.or_else(|| device.newTextureWithDescriptor(&desc))
        .ok_or("render target allocation")?;
    let copy = CopyImage {
        texture: texture.clone(),
        staging,
        buffer: region.buffer.clone(),
        offset,
        layout,
        first: t.mip as usize,
        levels: 1,
        slices: 1,
        base_slice: t.slice,
        attachment_plane: Some(AttachmentPlane { level: t.mip as usize, slice: t.slice as usize, volume: t.volume }),
        layout_offset: plane.start - t.address,
        volume: false,
        compressed_extent: None,
        bytes: t.bytes as usize,
        alpha: 0,
        clear: None,
        written: true,
    };
    Ok((texture, Some(copy)))
}

fn color_clear(format: MTLPixelFormat, value: [u8; 16]) -> Option<MTLClearColor> {
    use MTLPixelFormat as F;
    let word = u32::from_le_bytes(value[..4].try_into().unwrap());
    let unorm8 = |i: usize| f64::from(value[i]) / 255.;
    let unorm10 = |shift| f64::from((word >> shift) & 1023u32) / 1023.;
    let half = |i: usize| f64::from(rdna::emu::half_to_f32(u16::from_le_bytes([value[2 * i], value[2 * i + 1]])));
    let [red, green, blue, alpha] = match format {
        F::RGBA8Unorm => [unorm8(0), unorm8(1), unorm8(2), unorm8(3)],
        F::BGRA8Unorm => [unorm8(2), unorm8(1), unorm8(0), unorm8(3)],
        F::RGB10A2Unorm => [unorm10(0), unorm10(10), unorm10(20), f64::from(word >> 30) / 3.],
        F::RGBA16Float => [half(0), half(1), half(2), half(3)],
        F::R32Float => [f64::from(f32::from_bits(word)), 0., 0., 1.],
        _ => return None,
    };
    [red, green, blue, alpha].into_iter().all(f64::is_finite).then_some(MTLClearColor { red, green, blue, alpha })
}

fn factor(f: u32) -> Result<MTLBlendFactor, String> {
    use MTLBlendFactor as F;
    Ok(match f {
        0 => F::Zero,
        1 => F::One,
        2 => F::SourceColor,
        3 => F::OneMinusSourceColor,
        4 => F::SourceAlpha,
        5 => F::OneMinusSourceAlpha,
        6 => F::DestinationAlpha,
        7 => F::OneMinusDestinationAlpha,
        8 => F::DestinationColor,
        9 => F::OneMinusDestinationColor,
        10 => F::SourceAlphaSaturated,
        13 => F::BlendColor,
        14 => F::OneMinusBlendColor,
        19 => F::BlendAlpha,
        20 => F::OneMinusBlendAlpha,
        _ => return Err(format!("blend factor {f}")),
    })
}
fn blend_op(f: u32) -> Result<MTLBlendOperation, String> {
    use MTLBlendOperation as O;
    Ok(match f {
        0 => O::Add,
        1 => O::Subtract,
        2 => O::Min,
        3 => O::Max,
        4 => O::ReverseSubtract,
        _ => return Err(format!("blend operation {f}")),
    })
}
fn mesh_descriptor(
    key: &Key,
    library: &archive::Library,
) -> Result<Retained<MTLMeshRenderPipelineDescriptor>, String> {
    descriptor_for_archive(
        library,
        key.shader.mesh_threads as usize,
        key.formats,
        key.depth,
        key.stencil,
        key.blends,
        key.masks,
    )
}

pub(super) fn descriptor_for_archive(
    library: &archive::Library,
    threads: usize,
    formats: [MTLPixelFormat; 8],
    depth: MTLPixelFormat,
    stencil: MTLPixelFormat,
    blends: [u32; 8],
    masks: u32,
) -> Result<Retained<MTLMeshRenderPipelineDescriptor>, String> {
    let mesh = library
        .newFunctionWithName(&NSString::from_str("rdna_mesh"))
        .ok_or("mesh function")?;
    let fragment = library
        .newFunctionWithName(&NSString::from_str("rdna_fragment"))
        .ok_or("fragment function")?;
    let desc = MTLMeshRenderPipelineDescriptor::new();
    unsafe {
        desc.setMeshFunction(Some(&mesh));
        desc.setFragmentFunction(Some(&fragment));
    }
    desc.setMaxTotalThreadsPerMeshThreadgroup(threads);
    desc.setDepthAttachmentPixelFormat(depth);
    desc.setStencilAttachmentPixelFormat(stencil);
    for i in 0..8 {
        let attachment = unsafe { desc.colorAttachments().objectAtIndexedSubscript(i) };
        color_state(&attachment, formats[i], blends[i], (masks >> (i * 4)) & 15)?;
    }
    Ok(desc)
}

fn color_state(a: &MTLRenderPipelineColorAttachmentDescriptor, format: MTLPixelFormat, b: u32, mask: u32) -> Result<(), String> {
    a.setPixelFormat(format);
    let mut write = MTLColorWriteMask::empty();
    for (k, channel) in [
        MTLColorWriteMask::Red,
        MTLColorWriteMask::Green,
        MTLColorWriteMask::Blue,
        MTLColorWriteMask::Alpha,
    ]
    .into_iter()
    .enumerate()
    {
        if mask & (1 << k) != 0 {
            write |= channel;
        }
    }
    a.setWriteMask(write);
    if b & (1 << 30) != 0 {
        a.setBlendingEnabled(true);
        a.setSourceRGBBlendFactor(factor(b & 31)?);
        a.setDestinationRGBBlendFactor(factor((b >> 8) & 31)?);
        a.setRgbBlendOperation(blend_op((b >> 5) & 7)?);
        if b & (1 << 29) != 0 {
            a.setSourceAlphaBlendFactor(factor((b >> 16) & 31)?);
            a.setDestinationAlphaBlendFactor(factor((b >> 24) & 31)?);
            a.setAlphaBlendOperation(blend_op((b >> 21) & 7)?);
        } else {
            a.setSourceAlphaBlendFactor(factor(b & 31)?);
            a.setDestinationAlphaBlendFactor(factor((b >> 8) & 31)?);
            a.setAlphaBlendOperation(blend_op((b >> 5) & 7)?);
        }
    }
    Ok(())
}

pub(super) fn vertex_descriptor(
    library: &archive::Library, formats: [MTLPixelFormat; 8], depth: MTLPixelFormat,
    stencil: MTLPixelFormat, blends: [u32; 8], masks: u32,
) -> Result<Retained<MTLRenderPipelineDescriptor>, String> {
    let vertex = library.newFunctionWithName(&NSString::from_str("rdna_vertex")).ok_or("vertex function")?;
    let fragment = library.newFunctionWithName(&NSString::from_str("rdna_fragment")).ok_or("fragment function")?;
    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(&vertex));
    desc.setFragmentFunction(Some(&fragment));
    desc.setDepthAttachmentPixelFormat(depth);
    desc.setStencilAttachmentPixelFormat(stencil);
    for i in 0..8 {
        let attachment = unsafe { desc.colorAttachments().objectAtIndexedSubscript(i) };
        color_state(&attachment, formats[i], blends[i], (masks >> (i * 4)) & 15)?;
    }
    Ok(desc)
}

fn make_vertex_pipeline(
    device: &Device, desc: &MTLRenderPipelineDescriptor, option: MTLPipelineOption,
) -> Result<RenderPipeline, String> {
    device.newRenderPipelineStateWithDescriptor_options_reflection_error(desc, option, None)
        .map_err(|e| format!("vertex pipeline: {}", e.localizedDescription()))
}

fn make_graphics_pipeline(
    device: &Device, key: &Key, library: &archive::Library, option: MTLPipelineOption,
    mut archive: Option<&mut archive::Archive>, add: bool,
) -> Result<(RenderPipeline, bool), String> {
    if key.vertex {
        let desc = vertex_descriptor(library, key.formats, key.depth, key.stencil, key.blends, key.masks)?;
        if let Some(a) = &archive { desc.setBinaryArchives(Some(&a.binaries())); }
        let pipeline = make_vertex_pipeline(device, &desc, option)?;
        let added = add && archive.as_mut().is_some_and(|a| a.vertex(&desc));
        Ok((pipeline, added))
    } else {
        let desc = mesh_descriptor(key, library)?;
        if let Some(a) = &archive { desc.setBinaryArchives(Some(&a.binaries())); }
        let pipeline = device
            .newRenderPipelineStateWithMeshDescriptor_options_reflection_error(&desc, option, None)
            .map_err(|e| format!("mesh pipeline: {}", e.localizedDescription()))?;
        let added = add && archive.as_mut().is_some_and(|a| a.mesh(&desc));
        Ok((pipeline, added))
    }
}

fn archived_graphics(
    device: &Device,
    key: &Key,
    archive: &mut archive::Archive,
) -> Option<Compiled> {
    let state_key = archive::program_state_key(key, &[&key.gs.words, &key.ps.words]);
    let library = archive.indexed_library(device, &state_key)?;
    let started = std::time::Instant::now();
    let (pipeline, _) = make_graphics_pipeline(
        device, key, &library, MTLPipelineOption::FailOnBinaryArchiveMiss, Some(archive), false,
    ).ok()?;
    let duration = started.elapsed();
    let (mesh_images, fragment_images) =
        shader_msl::graphics_metadata(&key.gs.words, &key.ps.words, &key.shader).ok()?;
    archive.hits.push(duration);
    archive.indexed_hits += 1;
    Some(Compiled {
        pipeline,
        mesh_images,
        fragment_images,
        mesh_buffers: key.gs.buffer_resources(key.shader.gs_user_sgprs, 8),
        fragment_buffers: key.ps.buffer_resources(key.shader.ps_user_sgprs, 0),
    })
}

fn compile_source(
    device: &Device,
    key: &Key,
    source: shader_msl::GraphicsMsl,
    mut archive: Option<&mut archive::Archive>,
) -> Result<Compiled, String> {
    let id = archive::key(key, &source.source);
    let cached = archive
        .as_ref()
        .and_then(|a| a.libraries(device, &id, &source.source));
    if cached.is_none() && archive.as_ref().is_some_and(|a| a.strict) {
        return Err("missing archive library".into());
    }
    let persisted = cached.is_some();
    let library = match cached {
        Some(library) => library,
        None => device
            .newLibraryWithSource_options_error(
                &NSString::from_str(&source.source),
                Some(&compile_options()),
            )
            .map_err(|e| format!("graphics MSL: {}", e.localizedDescription()))?,
    };
    let mut hit = None;
    if let Some(a) = archive.as_deref_mut().filter(|_| persisted) {
        let started = Instant::now();
        hit = make_graphics_pipeline(
            device, key, &library, MTLPipelineOption::FailOnBinaryArchiveMiss, Some(a), false,
        ).ok().map(|(pipeline, _)| pipeline);
        if hit.is_some() {
            a.hits.push(started.elapsed());
        } else if a.strict {
            return Err("graphics archive miss".into());
        }
    }
    let (pipeline, indexed) = if let Some(pipeline) = hit {
        (pipeline, true)
    } else {
        make_graphics_pipeline(
            device, key, &library, MTLPipelineOption::None, archive.as_deref_mut(), persisted,
        )?
    };
    if let Some(a) = archive.as_mut().filter(|_| indexed) {
        let (kind, entry) = if key.vertex { ("vertex", "rdna_vertex") } else { ("mesh", "rdna_mesh") };
        a.record(&archive::program_state_key(key, &[&key.gs.words, &key.ps.words]), format!("{id} {kind} {id}.metallib {entry} rdna_fragment shader={:?} formats={:?} depth={:?} stencil={:?} blends={:?} masks={}", key.shader, key.formats, key.depth, key.stencil, key.blends, key.masks));
    }
    Ok(Compiled {
        pipeline,
        mesh_images: source.mesh_images,
        fragment_images: source.fragment_images,
        mesh_buffers: key.gs.buffer_resources(key.shader.gs_user_sgprs, 8),
        fragment_buffers: key.ps.buffer_resources(key.shader.ps_user_sgprs, 0),
    })
}

#[repr(C)]
struct Args {
    count: u32,
    group_size: u32,
    topology: u32,
    index_size: u32,
    index_address: u64,
    base_vertex: u32,
    first_instance: u32,
}

fn graphics_program(regions: &mut Regions, span: &mut Span, stage: &'static str, address: u64) -> Result<Program, String> {
    let result = regions.program(span, address, "unmapped graphics program");
    if !result.as_ref().is_err_and(|reason| reason == "unmapped graphics program") {
        return result;
    }
    let registration = guest_gpu::shader_metadata::shader_registration(address);
    let mut recovered = None;
    if let Some(read) = regions.guest_reader
        && let Some(bytes) = guest_gpu::shader_metadata::shader_code_size(address)
        && bytes.is_multiple_of(4)
    {
        span.cpu_program(address, address + bytes as u64)?;
        let mut words = vec![0; bytes / 4];
        let bytes = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), bytes) };
        if read(address, bytes)
            && registration == guest_gpu::shader_metadata::shader_registration(address)
        {
            let instructions = rdna::decode_words(&words).map_err(|_| "shader decode")?;
            let last = instructions.last().ok_or("empty shader program")?;
            recovered = Some(Program::new(&words[..(last.pc / 4 + last.len as u32) as usize]));
        }
    }
    if std::env::var_os("DS_METAL_TRACE_PROGRAMS").is_some() {
        type Event = (&'static str, u64, Option<u64>, bool);
        static SEEN: std::sync::LazyLock<Mutex<std::collections::HashSet<Event>>> =
            std::sync::LazyLock::new(Mutex::default);
        let mut seen = SEEN.lock().unwrap();
        if seen.len() < 4096 && seen.insert((stage, address, registration, recovered.is_some())) {
            let prev = regions.entries.range(..=address).next_back().map(|(&base, r)| (base, r.size, r.generation));
            let next = regions.entries.range(address..).next().map(|(&base, r)| (base, r.size, r.generation));
            eprintln!("Metal unmapped {stage} program {address:#x}: runtime registration={registration:?} snapshot={} prev={prev:x?} next={next:x?}", recovered.is_some());
        }
    }
    recovered.map_or(result, Ok)
}

fn color_targets(
    ctx: &impl Fn(u32) -> u32, mask: u32, targets: &mut [Option<Target>; 10],
) -> Result<(), String> {
    for (i, target) in targets[..8].iter_mut().enumerate() {
        if (mask >> (i * 4)) & 15 != 0 {
            *target = color(ctx, i as u32)?;
        }
    }
    Ok(())
}

impl MetalGpu {
    fn attachment(
        &self, regions: &Regions, target: Target, generation: u64, is_depth: bool, existing: Option<Texture>,
    ) -> Result<Attachment, String> {
        let key = (Target { dcc: None, ..target }, generation);
        let mut graphics = self.graphics.lock().unwrap();
        if let Some(attachment) = graphics.attachments.get(&key) {
            return Ok(attachment.clone());
        }
        let (texture, mut cpu_copy) = texture(&self.device, regions, target, is_depth, existing)?;
        let gpu_copy = cpu_copy.as_ref().and_then(|copy| {
            copy.gpu_upload(&self.device, &self.attachment_layout)
        });
        if gpu_copy.is_some() {
            cpu_copy = None;
        }
        let attachment = Attachment { texture, cpu_copy, gpu_copy };
        let bytes = attachment.bytes();
        const BUDGET: usize = 128 * 1024 * 1024;
        if bytes <= BUDGET {
            if graphics.attachment_bytes + bytes > BUDGET {
                graphics.attachments.clear();
                graphics.attachment_bytes = 0;
            }
            graphics.attachments.insert(key, attachment.clone());
            graphics.attachment_bytes += bytes;
        }
        Ok(attachment)
    }

    fn resolve_colors(&self, span: &mut Span, targets: &[Option<Target>; 10]) -> Result<(), String> {
        if targets.iter().flatten().all(|t| t.dcc.is_none()) {
            return Ok(());
        }
        // Outside a continuing pass, synchronize tiled payload and metadata
        // before preparing any of the textures that can see them.
        span.finish("DCC color resolve")?;
        let _timer = Timing::start(&self.profile.dcc_ns);
        let mut regions = self.regions.lock().unwrap();
        for target in targets.iter().flatten() {
            if let Some(dcc) = target.dcc {
                let layout = target_layout(*target)?;
                let resolved = regions.resolve_dcc(dcc, &layout);
                self.images.lock().unwrap().metadata_clears(&regions);
                resolved?;
            }
        }
        Ok(())
    }

    pub(super) fn draw(
        &self,
        span: &mut Span,
        list: &WorkList,
        work: &Work,
        draw: Draw,
        deferred_values: &mut HashMap<u32, u32>,
    ) -> Result<(), String> {
        let ctx = |a| list.register(work.state, Bank::Context, ((a - 0x28000) / 4) as usize);
        let control = list.control(work.state);
        let deferred = list.deferred(work.state);
        let previous: Vec<_> = deferred.iter()
            .map(|d| (d.register, deferred_values.get(&d.register).copied()))
            .collect();
        let indirect = if let Draw::Indirect { indexed, offset, locations } = draw {
            let address = control.draw_indirect_base.checked_add(u64::from(offset))
                .ok_or("indirect draw address overflow")?;
            let program = |index| list.register(work.state, Bank::Shader, index);
            let gs = (u64::from(program(0xc8)) << 8) | (u64::from(program(0xc9) & 255) << 40);
            let instance_register = if locations.start_instance != 0 {
                locations.start_instance
            } else {
                guest_gpu::shader_metadata::instance_offset_slot(gs, || true).map_or(0, |slot| 0x8c + slot)
            };
            for register in [locations.base_vertex, instance_register] {
                deferred_values.remove(&register);
            }

            let bytes = Draw::record_bytes(indexed);
            self.images.lock().unwrap().give_back(span, &(address..address + bytes), image::GiveBack::CpuRead)?;
            span.finish("indirect draw arguments")?;
            let regions = self.regions.lock().unwrap();
            let (base, region) = regions.find(address, bytes).ok_or("unmapped indirect draw arguments")?;
            let data = unsafe { region.buffer.contents().cast::<u8>().as_ptr().add((address - base) as usize) };
            let word = |i: usize| u32::from_le(unsafe { data.add(i * 4).cast::<u32>().read_unaligned() });
            let base_vertex = word(if indexed { 3 } else { 2 });
            let start_instance = word(if indexed { 4 } else { 3 });
            let mut overrides = Vec::new();
            for (register, value) in [(locations.base_vertex, base_vertex), (instance_register, start_instance)] {
                if register != 0 {
                    deferred_values.insert(register, value);
                    overrides.push((register, value));
                }
            }
            Some((word(0), word(1), if indexed { word(2) } else { 0 }, base_vertex,
                if instance_register == 0 { start_instance } else { 0 }, overrides))
        } else {
            if matches!(draw, Draw::IndirectMulti { .. }) {
                deferred_values.clear();
            }
            None
        };
        let cb_mode = (ctx(0x28808) >> 4) & 7;
        if cb_mode > 1 {
            if cb_mode == 3 || ctx(0x28be0) & 7 != 0 {
                return Err("MSAA resolve".into());
            }
            if cb_mode == 7 {
                return Err("reserved color buffer mode".into());
            }
            let mut targets = [None; 10];
            let mask = ctx(0x28238);
            color_targets(&ctx, if mask == 0 { 15 } else { mask }, &mut targets)?;
            return self.resolve_colors(span, &targets);
        }
        let overrides = indirect.as_ref().map_or(&[][..], |args| args.5.as_slice());
        if previous.iter().any(|&(register, value)| {
            value.is_none() && !overrides.iter().any(|&(written, _)| register == written)
        }) {
            return Err("deferred graphics shader registers".into());
        }
        let sh = |i| {
            overrides.iter().rev().find_map(|&(register, value)| (register as usize == i).then_some(value))
                .or_else(|| previous.iter().find_map(|&(register, value)| (register as usize == i).then_some(value).flatten()))
                .unwrap_or_else(|| list.register(work.state, Bank::Shader, i))
        };
        let uc = |i| list.register(work.state, Bank::Uconfig, i);
        if !self.device.supportsFamily(MTLGPUFamily::Apple7) {
            return Err("Metal mesh shaders unavailable".into());
        }
        if rdna::translate::clip_bits(ctx(0x2881c)) != 0 || ctx(0x2881c) & 0x0e1b_0000 != 0 {
            return Err("vertex clip, cull, or position side outputs".into());
        }
        // shaders.rs ngg_spec: VGT_SHADER_STAGES_EN selects NGG and its wave width.
        let stages = ctx(0x28b54);
        if stages & 7 != 0 || (stages >> 3) & 3 == 1 {
            return Err("tessellation".into());
        }
        let gs_wave64 = stages & (1 << 22) == 0;
        let wave = if gs_wave64 { 64 } else { 32 };
        let pixel_runs =
            ctx(0x28238) & ctx(0x2823c) != 0 || ctx(0x2880c) & 0x7c7 != 0 || ctx(0x28b70) & 1 != 0;
        let ps_wave64 = ctx(0x286d8) & (1 << 15) == 0;
        if stages & (1 << 13) == 0 {
            return Err("legacy non-NGG vertex shader".into());
        }
        if ctx(0x28b94) & 15 != 0 {
            return Err("streamout".into());
        }

        if ctx(0x28be0) & 7 != 0 {
            return Err("MSAA".into());
        }
        let primitive = uc(0x242) & 63;
        let rectangles = matches!(primitive, 7 | 17);
        let topology = if rectangles { 4 } else { primitive };
        if !matches!(topology, 4 | 6) {
            let name = match topology {
                1 => "point list",
                2 => "line list",
                3 => "line strip",
                5 => "triangle fan",
                7 | 17 => "rectangle list",
                _ => "unknown topology",
            };
            return Err(format!("{name} ({topology})"));
        }
        let configured = uc(0x25b) & 511;
        if configured > 256 || (1..3).contains(&configured) {
            return Err(format!("NGG subgroup size {configured}"));
        }
        let group_size = if configured >= 3 {
            if topology == 4 {
                configured / 3 * 3
            } else {
                configured
            }
        } else if topology == 4 {
            wave / 3 * 3
        } else {
            wave
        };
        if rectangles && group_size > 192 { return Err("rectangle subgroup exceeds mesh capacity".into()); }
        let mesh_threads = group_size.div_ceil(wave) * wave;
        let index_size = if matches!(draw, Draw::Auto { .. } | Draw::Indirect { indexed: false, .. }) {
            0
        } else {
            match uc(0x243) & 3 {
                0 => 2,
                1 => 4,
                _ => return Err("8-bit or reserved index type".into()),
            }
        };
        let (count, address, index_size) = match draw {
            Draw::Auto { count } => (count, 0, 0),
            Draw::Indexed { count, address } => (count, address, index_size),
            Draw::IndexOffset { count, first } => {
                if first
                    .checked_add(count)
                    .is_none_or(|end| end > control.index_count)
                {
                    return Err("index buffer bounds".into());
                }
                (
                    count,
                    control
                        .index_base
                        .checked_add(u64::from(first) * u64::from(index_size))
                        .ok_or("index address overflow")?,
                    index_size,
                )
            }
            Draw::Indirect { indexed, .. } => {
                let (count, instances, first, _, _, _) = indirect.as_ref().unwrap();
                if *count < 3 || *instances == 0 {
                    return Ok(());
                }
                let address = if indexed {
                    if first.checked_add(*count).is_none_or(|end| end > control.index_count) {
                        return Err("indirect index buffer bounds".into());
                    }
                    control.index_base.checked_add(u64::from(*first) * u64::from(index_size))
                        .ok_or("index address overflow")?
                } else { 0 };
                (*count, address, index_size)
            }
            Draw::IndirectMulti { .. } => return Err("indirect multi-draw".into()),
            Draw::MultiAuto => return Err("multi-auto draw".into()),
            Draw::MultiInstanced => return Err("multi-instanced draw".into()),
        };
        let (instances, base_vertex, first_instance) = indirect.as_ref().map_or_else(
            || (control.num_instances, uc(0x24a).wrapping_add(ctx(0x28408)), 0),
            |(_, instances, _, base_vertex, first_instance, _)| (*instances, *base_vertex, *first_instance),
        );
        if count < 3 || instances == 0 {
            return Ok(());
        }
        if index_size != 0 && topology == 6 && ctx(0x28a94) & 1 != 0 {
            return Err("primitive restart".into());
        }
        let mut targets = [None; 10];
        let active_colors = ctx(0x28238) & ctx(0x2823c);
        color_targets(&ctx, active_colors, &mut targets)?;
        if std::env::var_os("DS_METAL_TRACE_TARGETS").is_some() {
            static SEEN: std::sync::LazyLock<Mutex<std::collections::HashSet<(u64, u32, u32, u32)>>> =
                std::sync::LazyLock::new(Mutex::default);
            let mut seen = SEEN.lock().unwrap();
            for t in targets[..8].iter().flatten() {
                if seen.insert((t.address, t.width, t.height, t.swizzle)) {
                    eprintln!("Metal target {:#x} {}x{} swizzle={} {:?}",
                        t.address, t.width, t.height, t.swizzle, t.format);
                }
            }
        }
        if span.render.as_ref().is_none_or(|p| p.targets[..8] != targets[..8]) {
            self.resolve_colors(span, &targets)?;
        }
        // A bound but disabled depth/stencil attachment has no effect on the draw.
        if ctx(0x28800) & 0xe != 0 || ctx(0x2880c) & 1 != 0 { targets[8] = depth(&ctx)?; }
        if ctx(0x28800) & 1 != 0 { targets[9] = stencil(&ctx)?; }
        let htile = if ctx(0x28040) & (1 << 29) != 0 && (targets[8].is_some() || targets[9].is_some()) {
            let z = depth(&ctx)?.ok_or("HTILE with no depth plane")?;
            let address = (u64::from(ctx(0x28014)) << 8) | (u64::from(ctx(0x28078) & 255) << 40);
            if z.swizzle != 24 || ctx(0x28abc) & (1 << 18) == 0 || address == 0 {
                return Err("unsupported HTILE layout".into());
            }
            let z_only = ctx(0x28044) & (1 << 29) != 0;
            let stencil = if z_only { None } else { stencil(&ctx)? };
            let htile = metadata::Htile {
                address, width: z.width, height: z.height, mip: z.mip as usize, slice: z.slice, z_only,
                depth_clear: f32::from_bits(ctx(0x2802c)), stencil_clear: ctx(0x28028) as u8,
            };
            Some((htile, z, stencil))
        } else {
            None
        };
        if let Some((metadata, z, stencil)) = htile.filter(|_| {
            span.render.as_ref().is_none_or(|p| p.htile != htile)
        }) {
            let z_layout = target_layout(z)?;
            let s_layout = stencil.map(target_layout).transpose()?;
            span.finish("HTILE resolve")?;
            let _timer = Timing::start(&self.profile.htile_ns);
            let regions = self.regions.lock().unwrap();
            let resolved = metadata.resolve(
                &regions, (z.address, &z_layout, z.bytes),
                stencil.zip(s_layout.as_ref()).map(|(s, layout)| (s.address, layout)),
            );
            self.images.lock().unwrap().metadata_clears(&regions);
            resolved?;
        }
        let target_extent = targets
            .iter()
            .flatten()
            .map(|t| t.extent())
            .reduce(|(w, h), (tw, th)| (w.min(tw), h.min(th)));
        let mode = ctx(0x28814);
        if mode & 3 == 3 {
            return Ok(());
        }
        // POLY_MODE enables the selected primitive type. A selected
        // triangle is still filled, even when this register is nonzero.
        let fill = if mode & 0x18 == 0 { 2 } else if mode & 1 != 0 { (mode >> 8) & 7 } else { (mode >> 5) & 7 };
        if fill != 2 { return Err(format!("polygon fill type {fill}")); }
        let vte = ctx(0x28818);
        if ctx(0x28b70) & 1 != 0 {
            return Err("alpha to coverage".into());
        }
        if !matches!(vte & 15, 0 | 15) || !matches!(vte & 0x30, 0 | 0x30) {
            return Err("partial viewport transform mode".into());
        }
        let screen_position = vte & 15 == 0;
        if ctx(0x28000) & 3 != 0 {
            return Err("depth/stencil clear control".into());
        }
        if ctx(0x2880c) & 4 != 0 {
            return Err("sample mask shader export".into());
        }
        let f = |r| f32::from_bits(ctx(r)) as f64;
        let (xs, xo, ys, yo) = if screen_position {
            (8192., 8192., 8192., 8192.)
        } else {
            (f(0x2843c), f(0x28440), f(0x28444), f(0x28448))
        };
        let (zs, zo) = (f(0x2844c), f(0x28450));
        if ![xs, xo, ys, yo, zs, zo].iter().all(|x| x.is_finite()) || xs == 0. || ys == 0. {
            return Err("invalid viewport".into());
        }
        // Attachmentless passes can execute shader memory writes. Their
        // raster extent comes from the guest screen scissor and viewport.
        let (width, height) = target_extent.unwrap_or_else(|| {
            let br = ctx(0x28034);
            let w = br & 0xffff;
            let h = br >> 16;
            (if w != 0 { w } else { (xo + xs.abs()).ceil().clamp(1., 16384.) as u32 },
             if h != 0 { h } else { (yo + ys.abs()).ceil().clamp(1., 16384.) as u32 })
        });
        if width == 0 || height == 0 || width > 16384 || height > 16384 {
            return Err("attachmentless draw extent".into());
        }
        let gl_depth = ctx(0x28810) & (1 << 19) == 0;
        let (z0, z1) = if vte & 0x30 == 0x30 {
            (if gl_depth { zo - zs } else { zo }, zo + zs)
        } else {
            (0., 1.)
        };
        // draw.rs window_transform and scissor_of: signed window offsets and
        // intersection of screen, window, generic and enabled viewport scissors.
        let window = ctx(0x28200);
        let (wx, wy) = (
            window as u16 as i16 as i32,
            (window >> 16) as u16 as i16 as i32,
        );
        let (mut x0, mut y0, mut x1, mut y1) = (0, 0, width as i32, height as i32);
        for (tl, br, bits) in [
            (0x28030, 0x28034, 0xffff),
            (0x28204, 0x28208, 0x7fff),
            (0x28240, 0x28244, 0x7fff),
            (0x28250, 0x28254, 0x7fff),
        ] {
            if tl == 0x28250 && ctx(0x28a48) & 2 == 0 {
                continue;
            }
            let (a, b) = (ctx(tl), ctx(br));
            let (mut l, mut t, mut r, mut d) = (
                (a & bits) as i32,
                ((a >> 16) & bits) as i32,
                (b & bits) as i32,
                ((b >> 16) & bits) as i32,
            );
            if r > l && d > t {
                if tl != 0x28030 && a >> 31 == 0 {
                    l += wx;
                    r += wx;
                    t += wy;
                    d += wy;
                }
                x0 = x0.max(l);
                y0 = y0.max(t);
                x1 = x1.min(r);
                y1 = y1.min(d);
            }
        }
        if x1 <= x0 || y1 <= y0 {
            return Ok(());
        }
        if target_extent.is_none() || span.render.as_ref().is_none_or(|p| p.targets != targets || p.htile != htile) {
            span.end_pass()?;
        }
        span.end_encoding();
        let mut regions = self.regions.lock().unwrap();
        regions.collect();
        if index_size != 0
            && regions
                .find(address, u64::from(count) * u64::from(index_size))
                .is_none()
        {
            return Err("unmapped indices".into());
        }
        let mut target_ranges = Vec::<Range<u64>>::new();
        let mut generations = [None; 10];
        for (i, target) in targets.iter().enumerate() {
            let Some(t) = target else {
                continue;
            };
            let layout = target_layout(*t)?;
            let range = t.range(&layout);
            let (_, region) = regions
                .find(range.start, range.end - range.start)
                .ok_or("unmapped render target")?;
            generations[i] = Some(region.generation);
            if target_ranges.iter().any(|r| r.start < range.end && range.start < r.end) {
                return Err("overlapping render targets".into());
            }
            target_ranges.push(range);
        }
        if span
            .render
            .as_ref()
            .is_some_and(|p| p.generations != generations)
        {
            span.end_pass()?;
        }
        // shaders.rs prepare_ngg: the merged program address is ES_PGM_LO,
        // while GS_RSRC2 and GS_USER_DATA describe its resources and SGPRs.
        let addr = |i| u64::from(sh(i)) << 8 | u64::from(sh(i + 1) & 255) << 40;
        let lookup = Timing::start(&self.profile.pipeline_ns);
        let gs = graphics_program(&mut regions, span, "NGG", addr(0xc8))?;
        let ps = if pixel_runs {
            graphics_program(&mut regions, span, "PS", addr(8))?
        } else {
            Program::new(&[])
        };
        let col = ctx(0x28714);
        let z_format = ctx(0x28710) & 15;
        if !matches!(z_format, 0 | 1 | 2 | 9) {
            return Err(format!("depth/stencil export format {z_format}"));
        }
        let mut masks = 0u32;
        let target_mask = ctx(0x28238) & ctx(0x2823c);
        for (i, t) in targets[..8].iter().enumerate() {
            let Some(t) = t else {
                continue;
            };
            let mask = (target_mask >> (4 * i)) & 15;
            let blend = ctx(0x28780 + 4 * i as u32);
            if blend & (1 << 30) != 0 && t.class != 0 {
                return Err("integer target blending".into());
            }
            if blend & (1 << 30) != 0 && t.permutation != [0, 1, 2, 3] {
                let factors = [
                    blend & 31,
                    (blend >> 8) & 31,
                    (blend >> 16) & 31,
                    (blend >> 24) & 31,
                ];
                if t.permutation[3] != 3 || factors.iter().any(|f| matches!(f, 13 | 14)) {
                    return Err("blend with reordered alpha or constant color".into());
                }
            }
            for (channel, &src) in t.permutation.iter().enumerate() {
                masks |= ((mask >> src) & 1) << (4 * i + channel);
            }
        }
        let shader = Graphics {
            gs_wave64,
            ps_wave64,
            mesh_threads,
            gs_user_sgprs: ((sh(0x8b) >> 1) & 31) as u16,
            ps_user_sgprs: ((sh(0xb) >> 1) & 31) as u16,
            gs_lds_bytes: ((sh(0x8b) >> 19) & 255) * 512,
            ps_input_addr: if pixel_runs { ctx(0x286d0) } else { 0 },
            ps_input_ena: if pixel_runs { ctx(0x286cc) } else { 0 },
            ps_inputs: (0..if pixel_runs {
                (ctx(0x286d8) & 63).min(32)
            } else {
                0
            })
                .map(|i| ctx(0x28644 + 4 * i))
                .collect(),
            color_formats: std::array::from_fn(|i| {
                if pixel_runs && targets[i].is_some() {
                    ((col >> (4 * i)) & 15) as u8
                } else {
                    0
                }
            }),
            color_classes: std::array::from_fn(|i| targets[i].map_or(0, |t| t.class)),
            color_permutations: std::array::from_fn(|i| {
                targets[i].map_or([0, 1, 2, 3], |t| t.permutation)
            }),
            depth_export: z_format != 0,
            flip_x: xs < 0.,
            flip_y: ys > 0.,
            gl_depth,
            screen_position,
            raw_xy: vte & (1 << 8) != 0,
            raw_z: vte & (1 << 9) != 0,
        };
        let vertex = !rectangles && topology == 4 && {
            let mixed_bary = shader.ps_input_addr & 7 != 0 && shader.ps_input_addr & 0x70 != 0;
            let mut cache = self.graphics.lock().unwrap();
            *cache.vertex_routes.entry((gs.clone(), ps.clone(), mixed_bary))
                .or_insert_with(|| shader_msl::vertex_route(&gs.words, &ps.words, &shader))
        };
        let key = Key {
            rectangles,
            vertex,
            gs,
            ps,
            shader,
            formats: std::array::from_fn(|i| {
                targets[i].map_or(MTLPixelFormat::Invalid, |t| t.format)
            }),
            depth: targets[8].map_or(MTLPixelFormat::Invalid, |t| t.format),
            stencil: targets[9].map_or(MTLPixelFormat::Invalid, |t| t.format),
            blends: std::array::from_fn(|i| {
                if targets[i].is_some() {
                    ctx(0x28780 + 4 * i as u32)
                } else {
                    0
                }
            }),
            masks,
        };
        let compiled = if let Some(pass) = span
            .render
            .as_ref()
            .filter(|p| p.pipeline_key.as_ref() == Some(&key))
        {
            pass.compiled
                .as_ref()
                .ok_or("missing render pipeline")?
                .clone()
        } else {
            let cached = self
                .graphics
                .lock()
                .unwrap()
                .pipelines
                .entry(key.clone())
                .or_default()
                .clone();
            cached
                .get_or_init(|| {
                    std::thread::scope(|scope| {
                        scope
                            .spawn(|| {
                                autoreleasepool(|_| {
                                    if let Some(a) = self.archive.as_ref() {
                                        if let Some(compiled) = archived_graphics(
                                            &self.device,
                                            &key,
                                            &mut a.lock().unwrap(),
                                        ) {
                                            return Ok(compiled);
                                        }
                                    }
                                    let translate = if key.vertex {
                                        shader_msl::translate_vertices
                                    } else if key.rectangles {
                                        shader_msl::translate_rectangles
                                    } else {
                                        shader_msl::translate_graphics
                                    };
                                    let source = translate(
                                        &key.gs.words,
                                        &key.ps.words,
                                        &key.shader,
                                    )
                                    .map_err(|e| e.feature)?;
                                    compile_source(
                                        &self.device,
                                        &key,
                                        source,
                                        self.archive
                                            .as_ref()
                                            .map(|a| a.lock().unwrap())
                                            .as_deref_mut(),
                                    )
                                })
                            })
                            .join()
                            .expect("Metal compiler worker")
                    })
                })
                .clone()?
        };
        drop(lookup);
        let d = (if targets[8].is_some() { ctx(0x28800) & !1 } else { 0 })
            | (if targets[9].is_some() { ctx(0x28800) & !0xe } else { 0 });
        let sctl = if targets[9].is_some() { ctx(0x2842c) } else { 0 };
        let front_ref = if targets[9].is_some() { ctx(0x28430) } else { 0 };
        let back_ref = if d & (1 << 7) != 0 { ctx(0x28434) } else { front_ref };
        let depth_key = [d, sctl, front_ref, back_ref];
        if d & 8 != 0 {
            return Err("depth bounds".into());
        }
        let ds = if let Some(pass) = span.render.as_ref().filter(|p| p.depth_key == Some(depth_key)) {
            pass.depth.as_ref().ok_or("missing depth state")?.clone()
        } else {
            let mut cache = self.graphics.lock().unwrap();
            if let Some(ds) = cache.depth.get(&depth_key) {
                ds.clone()
            } else {
                let desc = MTLDepthStencilDescriptor::new();
                desc.setDepthWriteEnabled(d & 6 == 6);
                desc.setDepthCompareFunction(if d & 2 != 0 {
                    MTLCompareFunction((d >> 4 & 7) as usize)
                } else {
                    MTLCompareFunction::Always
                });
                if targets[9].is_some() {
                    let front = stencil_state(sctl, d >> 8, front_ref)?;
                    let back = if d & (1 << 7) != 0 { stencil_state(sctl >> 12, d >> 20, back_ref)? } else { front.clone() };
                    desc.setFrontFaceStencil(Some(&front));
                    desc.setBackFaceStencil(Some(&back));
                }
                let ds = self
                    .device
                    .newDepthStencilStateWithDescriptor(&desc)
                    .ok_or("depth state allocation")?;
                cache.depth.insert(depth_key, ds.clone());
                ds
            }
        };
        let pipeline = compiled.pipeline.clone();
        let gs_user: [u32; 32] = std::array::from_fn(|i| sh(0x8c + i));
        let ps_user: [u32; 32] = std::array::from_fn(|i| sh(0xc + i));
        let has_images = !compiled.mesh_images.is_empty() || !compiled.fragment_images.is_empty();
        // Direct, read-only descriptors for linear textures can be bound inside
        // a render pass. Memory-sourced descriptors or staging transfers need
        // earlier GPU writes to be visible first.
        let direct_read_only = |bindings: &[shader_msl::ImageBinding]| {
            bindings.iter().all(|binding| {
                let direct = |words: &[rdna::analysis::Prov]| {
                    words.iter().all(|p| {
                        matches!(
                            p,
                            rdna::analysis::Prov::User(_) | rdna::analysis::Prov::Const(_)
                        )
                    })
                };
                !binding.written
                    && binding.table.is_none()
                    && direct(&binding.texture)
                    && binding.sampler.as_deref().is_none_or(direct)
            })
        };
        let mut image_cache = self.images.lock().unwrap();
        regions.retire_images(&mut image_cache);
        let mut buffers = image::buffer_ranges(&compiled.mesh_buffers, &regions, &gs_user, addr(0xc8));
        let fragment_buffers = image::buffer_ranges(&compiled.fragment_buffers, &regions, &ps_user, addr(8));
        let unknown_writes = unresolved_buffer_writes(&compiled.mesh_buffers, &buffers)
            || unresolved_buffer_writes(&compiled.fragment_buffers, &fragment_buffers);
        buffers.extend(fragment_buffers);
        image_cache.prepare_buffers(span, &buffers)?;
        if index_size != 0 {
            let range = address..address + u64::from(count) * u64::from(index_size);
            image_cache.give_back(span, &range, image::GiveBack::BufferRead)?;
        }
        let mut split_images = false;
        let (mut mesh_images, mut fragment_images) = if has_images {
            let cache = &mut image_cache;
            let linear = if direct_read_only(&compiled.mesh_images)
                && direct_read_only(&compiled.fragment_images)
            {
                let _timer = Timing::start(&self.profile.image_prepare_ns);
                let mesh = cache.prepare_linear(
                    &self.device,
                    &compiled.mesh_images,
                    &regions,
                    &gs_user,
                    addr(0xc8),
                    Some(span),
                    &target_ranges,
                )?;
                let fragment = cache.prepare_linear(
                    &self.device,
                    &compiled.fragment_images,
                    &regions,
                    &ps_user,
                    addr(8),
                    Some(span),
                    &target_ranges,
                )?;
                if (mesh.is_some() || compiled.mesh_images.is_empty())
                    && (fragment.is_some() || compiled.fragment_images.is_empty())
                {
                    Some((mesh, fragment))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(pair) = linear {
                pair
            } else {
                // Another queue can still be recording an image that this
                // GPU work needs. Let its recorder acquire these caches while
                // we wait for the descriptor contents.
                drop(image_cache);
                drop(regions);
                span.finish("draw descriptor preparation")?;
                regions = self.regions.lock().unwrap();
                regions.collect();
                image_cache = self.images.lock().unwrap();
                regions.retire_images(&mut image_cache);
                for (range, generation) in target_ranges.iter().zip(generations.iter().flatten()) {
                    if regions.find(range.start, range.end - range.start)
                        .is_none_or(|(_, region)| region.generation != *generation)
                    {
                        return Err("render target mapping changed during descriptor preparation".into());
                    }
                }
                let cache = &mut image_cache;
                split_images = true;
                let _timer = Timing::start(&self.profile.image_prepare_ns);
                (
                    cache.prepare_ordered(
                        span, &self.device,
                        &compiled.mesh_images,
                        &regions,
                        &gs_user,
                        addr(0xc8),
                        &target_ranges,
                    )?,
                    cache.prepare_ordered(
                        span, &self.device,
                        &compiled.fragment_images,
                        &regions,
                        &ps_user,
                        addr(8),
                        &target_ranges,
                    )?,
                )
            }
        } else {
            (None, None)
        };
        if let (Some(mesh), Some(fragment)) = (&mesh_images, &fragment_images) {
            if mesh.conflicts(fragment) {
                return Err("overlapping graphics stage image writes".into());
            }
        }
        for images in [&mesh_images, &fragment_images].into_iter().flatten() {
            if target_ranges.iter().any(|r| images.feedback_conflicts(r.clone())) {
                return Err("render target image feedback".into());
            }
        }
        let base_table = regions.table(&self.device, &self.profile).ok_or("region table")?;
        let (table, snapshot) = if !unknown_writes
            && let Some((table, snapshot)) = regions.snapshot_table(span, &self.device, &buffers)
        {
            (table, Some(snapshot))
        } else {
            (base_table.clone(), None)
        };
        if span.render.is_none() {
            let desc = MTLRenderPassDescriptor::new();
            desc.setRenderTargetWidth(width as usize);
            desc.setRenderTargetHeight(height as usize);
            if target_extent.is_none() { desc.setDefaultRasterSampleCount(1); }
            let mut copies = Vec::new();
            let mut gpu_copies = Vec::new();
            let mut attachment_refills = Vec::new();
            let mut attachments = std::array::from_fn(|_| None);
            let mut depth_stencil_written = [false; 2];
            for (i, target) in targets.iter().enumerate() {
                let Some(t) = target else {
                    continue;
                };
                let generation = generations[i].ok_or("unmapped render target")?;
                let range = t.range(&target_layout(*t)?);
                let key = image::SurfaceKey::target(*t, generation);
                let owned = image_cache.owned_attachment(key, &range, t.mip as usize, t.slice as usize);
                let needs_load = owned.is_none();
                let attachment = if let Some((texture, cpu_copy, gpu_copy, ready)) = owned {
                    if let Some(ready) = &ready { span.wait_for_image(ready)?; }
                    Attachment { texture, cpu_copy, gpu_copy }
                } else {
                    self.attachment(&regions, *t, generation, i >= 8, image_cache.render_texture(key))?
                };
                let tex = &attachment.texture;
                image_cache.wait_for_upload(span, tex)?;
                let clear = image_cache.take_attachment_clear(t.address, &range, t.mip as usize, t.slice);
                let color = clear.and_then(|value| color_clear(t.format, value));
                let load_clear = color.is_some() || (i >= 8 && clear.is_some());
                if !load_clear && needs_load && (attachment.cpu_copy.is_some() || attachment.gpu_copy.is_some()) {
                    image_cache.give_back(span, &range, image::GiveBack::AttachmentAlias)?;
                    if let Some(refill) = image_cache.attachment_load(span, &regions, tex, &range, t.mip as usize, t.slice as usize) {
                        copies.extend(attachment.cpu_copy.clone());
                        gpu_copies.extend(attachment.gpu_copy.clone());
                        attachment_refills.push((tex.clone(), refill));
                    }
                }
                attachments[i] = Some(attachment.clone());
                if i == 8 {
                    let a = desc.depthAttachment();
                    a.setTexture(Some(&tex));
                    a.setLevel(t.mip as usize);
                    a.setSlice(t.slice as usize);
                    a.setLoadAction(MTLLoadAction::Load);
                    if let Some(value) = clear {
                        let depth = if t.bytes == 2 {
                            f64::from(u16::from_le_bytes([value[0], value[1]])) / 65535.
                        } else {
                            f64::from(f32::from_le_bytes(value[..4].try_into().unwrap()))
                        };
                        a.setLoadAction(MTLLoadAction::Clear);
                        a.setClearDepth(depth);
                        depth_stencil_written[0] = true;
                    }
                    a.setStoreAction(MTLStoreAction::Store);
                } else if i == 9 {
                    let a = desc.stencilAttachment();
                    a.setTexture(Some(&tex));
                    a.setLevel(t.mip as usize);
                    a.setSlice(t.slice as usize);
                    a.setLoadAction(MTLLoadAction::Load);
                    if let Some(value) = clear {
                        a.setLoadAction(MTLLoadAction::Clear);
                        a.setClearStencil(u32::from(value[0]));
                        depth_stencil_written[1] = true;
                    }
                    a.setStoreAction(MTLStoreAction::Store);
                } else {
                    let a = unsafe { desc.colorAttachments().objectAtIndexedSubscript(i) };
                    a.setTexture(Some(&tex));
                    a.setLevel(t.mip as usize);
                    if t.volume {
                        a.setDepthPlane(t.slice as usize);
                    } else {
                        a.setSlice(t.slice as usize);
                    }
                    a.setLoadAction(MTLLoadAction::Load);
                    if let Some(value) = color {
                        a.setLoadAction(MTLLoadAction::Clear);
                        a.setClearColor(value);
                    }
                    a.setStoreAction(MTLStoreAction::Store);
                }
            }
            if !copies.is_empty() {
                span.finish_buffer("attachment CPU upload")?;
                let _timer = Timing::start(&self.profile.image_prepare_ns);
                for copy in &mut copies {
                    copy.transfer(false);
                }
            }
            if split_images {
                for images in [&mesh_images, &fragment_images].into_iter().flatten() {
                    image_cache.encode_uploads(span, images);
                }
            }
            if !copies.is_empty() || !gpu_copies.is_empty() {
                let uploads = image::blit_staged(span.command_buffer(GpuPurpose::Upload), &copies, &gpu_copies, &[], false);
                span.gpu_detile_uploads += uploads;
                for (texture, refill) in attachment_refills {
                    image_cache.attachment_loaded(span, &texture, &refill);
                }
            }
            span.command_buffer(GpuPurpose::Draw);
            self.counts.lock().unwrap().render_passes += 1;
            span.render = Some(Pass {
                targets,
                desc,
                draws: Vec::new(),
                resources: None,
                attachments,
                depth_stencil_written,
                ownership_marked: [false; 10],
                depth: None,
                generations,
                htile,
                pipeline_key: None,
                compiled: None,
                depth_key: None,
            });
        }
        let pass = span.render.as_mut().unwrap();
        let (wx, wy) = if mode & (1 << 16) != 0 {
            (wx as f64, wy as f64)
        } else {
            (0., 0.)
        };
        let (scale, units) = if mode & (1 << 11) != 0 {
            (f(0x28b80) / 16., f(0x28b84))
        } else if mode & (1 << 12) != 0 {
            (f(0x28b88) / 16., f(0x28b8c))
        } else {
            (0., 0.)
        };
        let dynamic = Dynamic {
            viewport: MTLViewport {
                originX: xo - xs.abs() + wx,
                originY: yo - ys.abs() + wy,
                width: 2. * xs.abs(),
                height: 2. * ys.abs(),
                znear: z0.clamp(0., 1.),
                zfar: z1.clamp(0., 1.),
            },
            scissor: MTLScissorRect {
                x: x0 as usize,
                y: y0 as usize,
                width: (x1 - x0) as usize,
                height: (y1 - y0) as usize,
            },
            cull: match mode & 3 {
                1 => MTLCullMode::Front,
                2 => MTLCullMode::Back,
                _ => MTLCullMode::None,
            },
            winding: if mode & 4 != 0 {
                MTLWinding::Clockwise
            } else {
                MTLWinding::CounterClockwise
            },
            blend: [
                f(0x28414) as f32,
                f(0x28418) as f32,
                f(0x2841c) as f32,
                f(0x28420) as f32,
            ],
            bias: [units as f32, scale as f32, f(0x28b7c) as f32],
            depth_clip: if ctx(0x28810) & ((3 << 26) | (1 << 16)) != 0 {
                MTLDepthClipMode::Clamp
            } else {
                MTLDepthClipMode::Clip
            },
        };
        let observed_programs = [key.gs.hash, key.ps.hash];
        pass.pipeline_key = Some(key);
        pass.compiled = Some(compiled);
        pass.depth = Some(ds.clone());
        pass.depth_key = Some(depth_key);
        if pass.resources.as_ref().is_none_or(|(old, _)| !std::ptr::eq(&**old, &*base_table)) {
            pass.resources = Some((base_table, Arc::new(DrawResources {
                _buffers: regions.entries.values().map(|r| r.buffer.clone()).collect(),
                pointers: regions.resources.clone(),
            })));
        }
        let resources = pass.resources.as_ref().unwrap().1.clone();
        let args = Args {
            count, group_size, topology, index_size, index_address: address, base_vertex, first_instance,
        };
        let groups = if topology == 4 { count.div_ceil(group_size) } else { (count - 2).div_ceil(group_size - 2) };
        if vertex {
            self.counts.lock().unwrap().vertex_draws += 1;
        }
        pass.depth_stencil_written[0] |= d & 6 == 6;
        let writes_stencil = |ops: u32, reference: u32| ops & 0xfff != 0 && reference & 0xff0000 != 0;
        pass.depth_stencil_written[1] |= targets[9].is_some()
            && (writes_stencil(sctl, front_ref) || writes_stencil(sctl >> 12, back_ref));
        for (target, generation) in targets[..8].iter().zip(generations) {
            if let (Some(target), Some(generation)) = (target, generation)
                && target.dcc.is_some()
            {
                regions.dcc_attachment_history.insert(target.address, generation);
            }
        }
        let mut new_owners = Vec::new();
        let mut direct_writes = Vec::new();
        for (i, target) in targets.iter().enumerate() {
            let (Some(target), Some(attachment), Some(generation)) =
                (target, &pass.attachments[i], generations[i]) else { continue };
            if pass.ownership_marked[i] || (i >= 8 && !pass.depth_stencil_written[i - 8]) {
                continue;
            }
            let range = target.range(&target_layout(*target)?);
            if attachment.cpu_copy.is_none() && attachment.gpu_copy.is_none() {
                image_cache.invalidate(&range);
                direct_writes.push(range);
            } else {
                new_owners.push((image::SurfaceKey::target(*target, generation), range, attachment.clone()));
            }
            pass.ownership_marked[i] = true;
        }
        for range in direct_writes {
            span.cp_write(range);
        }
        if !new_owners.is_empty() {
            let ready = span.mark_image_write();
            for (key, range, attachment) in new_owners {
                image_cache.own(key, range, attachment.texture, attachment.cpu_copy, attachment.gpu_copy, Some(ready.clone()));
            }
        }
        for images in [&mesh_images, &fragment_images].into_iter().flatten() {
            for range in images.guest_written_ranges() {
                span.cp_write(range.clone());
                image_cache.invalidate(range);
            }
        }
        if profile_gpu_purposes() && span.observed_shaders.len() < 32 {
            span.observed_shaders.extend(observed_programs.into_iter().map(|program| ObservedShader {
                program, threads: mesh_threads, groups: Some([groups, instances, 1]),
            }));
        }
        span.snapshots.extend(snapshot.clone());
        if unknown_writes {
            span.track_buffer_write(0..u64::MAX);
        }
        image_cache.buffer_writes(span, &buffers);
        for images in [&mut mesh_images, &mut fragment_images].into_iter().flatten() {
            images.store(&mut image_cache, Some(span));
        }
        let images = [mesh_images.map(Arc::new), fragment_images.map(Arc::new)];
        span.render_images.extend(images.iter().flatten().cloned());
        span.render.as_mut().unwrap().draws.push(DrawRecord {
            dynamic, pipeline, depth: ds, stencil: targets[9].map(|_| [front_ref & 255, back_ref & 255]),
            table, resources, snapshot, images, user: [gs_user, ps_user], bases: [addr(0xc8), addr(8)],
            args, vertex, groups, instances, mesh_threads,
        });
        Ok(())
    }
}

#[cfg(test)]
mod capture_coverage;

#[cfg(test)]
#[test]
fn renders_to_a_tail_mip_in_an_array_slice() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let target = Target {
        address: 0x100000,
        width: 128,
        height: 128,
        swizzle: 27,
        format: MTLPixelFormat::RGBA8Unorm,
        bytes: 4,
        class: 0,
        permutation: [0, 1, 2, 3],
        dcc: None,
        levels: 8,
        layers: 3,
        mip: 6,
        slice: 2,
        volume: false,
    };
    let layout = target_layout(target).unwrap();
    let range = target.range(&layout);
    assert!(layout.mips[target.mip as usize].tail.is_some());
    let size = (range.end - range.start) as usize;
    let buffer = device.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared).unwrap();
    unsafe { buffer.contents().cast::<u8>().as_ptr().write_bytes(0x55, size) };
    let mut regions = Regions::default();
    regions.entries.insert(range.start, Region {
        size: size as u64, generation: 1, buffer: buffer.clone(), retire: None,
    });
    let (texture, copy) = texture(&device, &regions, target, false, None).unwrap();
    let mut copies = [copy.unwrap()];
    copies[0].transfer(false);
    let queue = device.newCommandQueue().unwrap();
    let command = queue.commandBuffer().unwrap();
    image::blit_staged(&command, &copies, &[], &[], false);
    let desc = MTLRenderPassDescriptor::new();
    let color = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
    color.setTexture(Some(&texture));
    color.setLevel(target.mip as usize);
    color.setSlice(target.slice as usize);
    color.setLoadAction(MTLLoadAction::Clear);
    color.setClearColor(MTLClearColor { red: 1.0, green: 0.0, blue: 0.0, alpha: 1.0 });
    color.setStoreAction(MTLStoreAction::Store);
    command.renderCommandEncoderWithDescriptor(&desc).unwrap().endEncoding();
    image::blit_staged(&command, &copies, &[], &[], true);
    command.commit();
    command.waitUntilCompleted();
    assert_eq!(command.status(), MTLCommandBufferStatus::Completed);
    copies[0].transfer(true);
    let texel = |level, x, y| {
        let offset = layout.offset(level, target.slice, x, y) - (range.start - target.address);
        unsafe { buffer.contents().cast::<u8>().as_ptr().add(offset as usize).cast::<[u8; 4]>().read() }
    };
    assert_eq!(texel(target.mip as usize, 1, 1), [255, 0, 0, 255]);
    assert_eq!(texel(target.mip as usize + 1, 0, 0), [0x55; 4]);
}

#[cfg(test)]
#[test]
fn samples_linear_render_target_without_staging() {
    use rdna::analysis::Prov::Const;

    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let target = Target {
        address: 0x10000,
        width: 64,
        height: 4,
        swizzle: 0,
        format: MTLPixelFormat::RGBA8Unorm,
        bytes: 4,
        class: 0,
        permutation: [0, 1, 2, 3],
        dcc: None,
        levels: 1,
        layers: 1,
        mip: 0,
        slice: 0,
        volume: false,
    };
    let layout = target_layout(target).unwrap();
    let buffer = device.newBufferWithLength_options(
        layout.slice_size as usize, MTLResourceOptions::StorageModeShared,
    ).unwrap();
    let mut regions = Regions::default();
    regions.entries.insert(target.address, Region {
        size: layout.slice_size, generation: 1, buffer, retire: None,
    });
    let (attachment, copy) = texture(&device, &regions, target, false, None).unwrap();
    assert!(copy.is_none());

    let queue = device.newCommandQueue().unwrap();
    let command = queue.commandBuffer().unwrap();
    let desc = MTLRenderPassDescriptor::new();
    let color = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
    color.setTexture(Some(&attachment));
    color.setLoadAction(MTLLoadAction::Clear);
    color.setClearColor(MTLClearColor { red: 1., green: 0., blue: 0., alpha: 1. });
    color.setStoreAction(MTLStoreAction::Store);
    command.renderCommandEncoderWithDescriptor(&desc).unwrap().endEncoding();
    command.commit();

    let binding = shader_msl::ImageBinding {
        pc: 0, dim: 1, table: None, table_extent: None, written: false,
        point_taps: false, depth_compare: false, unnormalized: false,
        texture: [
            (target.address >> 8) as u32, (56 << 20) | (3 << 30),
            15 | (3 << 14), (9 << 28) | 0xfac, 0, 0, 0, 0,
        ].into_iter().map(Const).collect(),
        sampler: Some([0, 0, 0, 0].into_iter().map(Const).collect()),
    };
    let images = image::Cache::default().prepare_linear(&device, &[binding], &regions, &[], 0, None, &[])
        .unwrap().unwrap();
    assert!(!images.needs_upload());

    let source = NSString::from_str(r#"
        #include <metal_stdlib>
        using namespace metal;
        struct Images {
            texture2d<float> color [[id(0)]];
            sampler nearest [[id(3)]];
        };
        kernel void probe(constant Images& images [[buffer(5)]],
                          device float4& result [[buffer(0)]]) {
            result = images.color.sample(images.nearest, float2(0.5));
        }
    "#);
    let library = device.newLibraryWithSource_options_error(&source, Some(&compile_options())).unwrap();
    let function = library.newFunctionWithName(&NSString::from_str("probe")).unwrap();
    let pipeline = device.newComputePipelineStateWithFunction_error(&function).unwrap();
    let output = device.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared).unwrap();
    let sample = queue.commandBuffer().unwrap();
    let encoder = sample.computeCommandEncoder().unwrap();
    encoder.setComputePipelineState(&pipeline);
    images.bind(&encoder);
    unsafe { encoder.setBuffer_offset_atIndex(Some(&output), 0, 0); }
    encoder.dispatchThreadgroups_threadsPerThreadgroup(size([1, 1, 1]), size([1, 1, 1]));
    encoder.endEncoding();
    sample.commit();
    sample.waitUntilCompleted();
    assert_eq!(command.status(), MTLCommandBufferStatus::Completed);
    assert_eq!(sample.status(), MTLCommandBufferStatus::Completed);
    assert_eq!(unsafe { output.contents().cast::<[f32; 4]>().as_ptr().read() }, [1., 0., 0., 1.]);
}

#[cfg(test)]
#[test]
fn tiled_render_target_stays_owned_until_a_buffer_read() {
    use rdna::analysis::Prov::Const;

    let gpu = MetalGpu::open(None).expect("Metal device");
    let target = Target {
        address: 0x10000,
        width: 64,
        height: 64,
        swizzle: 27,
        format: MTLPixelFormat::RGBA8Unorm,
        bytes: 4,
        class: 0,
        permutation: [0, 1, 2, 3],
        dcc: None,
        levels: 1,
        layers: 1,
        mip: 0,
        slice: 0,
        volume: false,
    };
    let layout = target_layout(target).unwrap();
    let range = target.range(&layout);
    let bytes = (range.end - range.start) as usize;
    let guest = gpu.device.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared).unwrap();
    unsafe { guest.contents().cast::<u8>().as_ptr().write_bytes(0x55, bytes) };
    let mut regions = Regions::default();
    regions.entries.insert(range.start, Region {
        size: bytes as u64, generation: 1, buffer: guest.clone(), retire: None,
    });
    let mut span = Span::new(&gpu, QueueId(0));
    let mut cache = image::Cache::default();
    let Attachment { texture, cpu_copy, gpu_copy } =
        gpu.attachment(&regions, target, 1, false, None).unwrap();
    let desc = MTLRenderPassDescriptor::new();
    let color = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
    color.setTexture(Some(&texture));
    color.setLoadAction(MTLLoadAction::Clear);
    color.setClearColor(MTLClearColor { red: 1., green: 0., blue: 0., alpha: 1. });
    color.setStoreAction(MTLStoreAction::Store);
    span.command_buffer(GpuPurpose::Draw).renderCommandEncoderWithDescriptor(&desc).unwrap().endEncoding();
    cache.own(image::SurfaceKey::target(target, 1), range.clone(), texture.clone(), cpu_copy, gpu_copy, None);
    span.finish("test render").unwrap();
    let pixel = || unsafe { guest.contents().cast::<[u8; 4]>().as_ptr().read() };
    assert_eq!(pixel(), [0x55; 4]);

    // Both UNORM and sRGB views read the rendered bytes without a transfer.
    for format in [56, 130] {
        let words = [
            (target.address >> 8) as u32, (format << 20) | (3 << 30),
            15 | (63 << 14), (9 << 28) | (27 << 20), 0, 0, 0, 0,
        ];
        let binding = shader_msl::ImageBinding {
            pc: 0, dim: 1, texture: words.into_iter().map(Const).collect(), table: None,
            table_extent: None, sampler: None, written: false, point_taps: false,
            depth_compare: false, unnormalized: false,
        };
        let bound = cache.prepare(&gpu.device, &[binding], &regions, &[], 0).unwrap().unwrap();
        assert!(!bound.needs_upload());
        let source = NSString::from_str(r#"
            #include <metal_stdlib>
            using namespace metal;
            kernel void sample_owned(texture2d<float> image [[texture(0)]], device float4& out [[buffer(0)]]) {
                constexpr sampler point(coord::pixel, filter::nearest);
                out = image.sample(point, float2(0.5f));
            }
        "#);
        let library = gpu.device.newLibraryWithSource_options_error(&source, Some(&compile_options())).unwrap();
        let function = library.newFunctionWithName(&NSString::from_str("sample_owned")).unwrap();
        let pipeline = gpu.device.newComputePipelineStateWithFunction_error(&function).unwrap();
        let output = gpu.device.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared).unwrap();
        let encoder = span.encoder(GpuPurpose::Dispatch);
        encoder.setComputePipelineState(&pipeline);
        unsafe {
            encoder.setTexture_atIndex(Some(bound.texture_for_test()), 0);
            encoder.setBuffer_offset_atIndex(Some(&output), 0, 0);
        }
        encoder.dispatchThreads_threadsPerThreadgroup(size([1; 3]), size([1; 3]));
        span.finish("sample owned view").unwrap();
        assert_eq!(unsafe { output.contents().cast::<[f32; 4]>().as_ptr().read() }, [1., 0., 0., 1.]);
    }

    cache.give_back(&mut span, &range, image::GiveBack::BufferRead).unwrap();
    span.finish("test buffer read").unwrap();
    assert_eq!(pixel(), [255, 0, 0, 255]);
}
