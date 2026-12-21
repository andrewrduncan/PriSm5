use super::*;
use crate::tiling::{self, Layout};
use rdna::analysis::{ExprEnv, Prov, Ptr};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU8};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Sampler = Retained<ProtocolObject<dyn MTLSamplerState>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct SurfaceKey {
    pub address: u64,
    pub generation: u64,
    pub format: MTLPixelFormat,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub levels: u32,
    pub swizzle: u32,
    pub texture_type: MTLTextureType,
    pub first_level: usize,
    pub first_slice: u32,
}

impl SurfaceKey {
    fn view(view: &ImageView, generation: u64) -> Self {
        Self {
            address: view.address, generation, format: view.format,
            width: view.width, height: view.height, layers: view.base_slice + view.slices,
            levels: (view.first + view.levels) as u32, swizzle: view.sw,
            texture_type: view.texture_type, first_level: view.first, first_slice: view.base_slice,
        }
    }

    fn covers(self, view: Self) -> bool {
        self.address == view.address && self.generation == view.generation
            && self.width == view.width && self.height == view.height
            && self.swizzle == view.swizzle && self.layers >= view.layers && self.levels >= view.levels
            && self.first_level <= view.first_level && self.first_slice <= view.first_slice
            && (self.texture_type == view.texture_type ||
                matches!((self.texture_type, view.texture_type), (MTLTextureType::Type2DArray, MTLTextureType::Type2D)))
    }
}

#[derive(Clone)]
struct OwnedPlane {
    range: Range<u64>,
    cpu: Option<CopyImage>,
    gpu: Option<Arc<GpuUpload>>,
}

impl OwnedPlane {
    fn contains_subresource(&self, source: SurfaceKey, level: usize, slice: u32) -> bool {
        if let Some(copy) = &self.cpu {
            return (copy.first..copy.first + copy.levels).contains(&level)
                && (copy.base_slice..copy.base_slice + copy.slices).contains(&slice);
        }
        self.gpu.as_ref().is_some_and(|copy| copy.planes.iter().any(|plane| {
            plane.level + source.first_level == level && plane.slice as u32 + source.first_slice == slice
        }))
    }
}

pub(super) struct ClearedPlane {
    pub range: Range<u64>,
    pub address: u64,
    pub level: usize,
    pub slice: u32,
    pub texel: [u8; 16],
}

struct OwnedImage {
    texture: Texture,
    planes: Vec<OwnedPlane>,
    ready: Option<ImageFence>,
    written_at: u64,
}

#[derive(Clone, Copy)]
pub(super) enum GiveBack {
    CpuRead,
    DisplayRead,
    BufferRead,
    BufferWrite,
    BufferOverwrite,
    IncompatibleView,
    AttachmentAlias,
}

impl GiveBack {
    fn label(self) -> &'static str {
        match self {
            Self::CpuRead => "give back: CPU read",
            Self::DisplayRead => "give back: display layout",
            Self::BufferRead => "give back: buffer read",
            Self::BufferWrite | Self::BufferOverwrite => "give back: partial buffer write",
            Self::IncompatibleView => "give back: incompatible view",
            Self::AttachmentAlias => "give back: incompatible attachment",
        }
    }
}

#[derive(Default)]
pub(super) struct Cache {
    frame: u64,
    write_generation: u64,
    depth_views: HashMap<SurfaceKey, (u64, Texture, ImageFence)>,
    uploaded: HashMap<u64, ImageFence>,
    pending_attachment_clears: Vec<ClearedPlane>,
    owned: BTreeMap<u64, HashMap<SurfaceKey, OwnedImage>>,
    longest_owned_range: u64,
    aliases: HashMap<(u64, MTLPixelFormat, MTLTextureType, usize, usize, u32, u32), Texture>,
    textures: HashMap<SurfaceKey, CachedTexture>,
    views: HashMap<([u32; 8], u32, bool, bool), Arc<(ImageView, Vec<ImagePart>)>>,
    sparse_reads: HashMap<([u32; 8], u32, bool), SparseRead>,
    fragmented: HashMap<([u32; 8], u32, bool, bool), FragmentedImage>,
    resident: HashMap<(u64, Option<usize>), Arc<Resident>>,
    resident_by_address: BTreeMap<u64, Vec<(u64, Option<usize>)>>,
    longest_resident_range: u64,
    transfers: HashMap<(u64, bool), Arc<GpuUpload>>,
    transfer_bytes: usize,
    pub(super) residency_hits: u64,
    pub(super) residency_refills: u64,
    pub(super) residency_hash_bytes: u64,
    pub(super) residency_hash_ns: u64,
    argument_tables: HashMap<Vec<u64>, Buffer>,
    descriptor_tables: DescriptorTables,
    descriptor_buffers: HashMap<Arc<[[u32; 8]]>, Buffer>,
    detile_pipeline: OnceLock<Option<Pipeline>>,
    sparse_pipeline: OnceLock<Option<Pipeline>>,
    samplers: HashMap<([u32; 4], bool), [Sampler; 2]>,
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

fn renderable(format: MTLPixelFormat) -> bool {
    use MTLPixelFormat as F;
    matches!(format,
        F::R8Unorm | F::R8Uint | F::R8Sint | F::R16Unorm | F::R16Float | F::R16Uint | F::R16Sint |
        F::R32Float | F::R32Uint | F::R32Sint | F::RG8Unorm | F::RG16Float | F::RG32Float |
        F::RGBA8Unorm | F::RGBA8Unorm_sRGB | F::RGBA8Uint | F::RGBA8Sint |
        F::BGRA8Unorm | F::BGRA8Unorm_sRGB | F::RGB10A2Unorm | F::RG11B10Float |
        F::RGBA16Float | F::RGBA16Uint | F::RGBA16Sint | F::RGBA32Float | F::RGBA32Uint | F::RGBA32Sint)
}

pub(super) fn target_storage(format: MTLPixelFormat) -> bool {
    use MTLPixelFormat as F;
    renderable(format) && !matches!(format, F::RGBA8Unorm_sRGB | F::BGRA8Unorm_sRGB)
}

fn view_formats(a: MTLPixelFormat, b: MTLPixelFormat) -> bool {
    use MTLPixelFormat as F;
    a == b || [
        &[F::RGBA8Unorm, F::RGBA8Unorm_sRGB, F::RGBA8Snorm, F::RGBA8Uint, F::RGBA8Sint][..],
        &[F::R32Float, F::R32Uint, F::R32Sint],
        &[F::R16Float, F::R16Unorm, F::R16Snorm, F::R16Uint, F::R16Sint],
        &[F::R8Unorm, F::R8Snorm, F::R8Uint, F::R8Sint],
        &[F::BGRA8Unorm, F::BGRA8Unorm_sRGB],
    ].iter().any(|group| group.contains(&a) && group.contains(&b))
}

fn resource_id(texture: &Texture) -> u64 {
    unsafe { std::mem::transmute::<MTLResourceID, u64>(texture.gpuResourceID()) }
}

#[derive(Clone, Default)]
pub(super) struct BufferPlan {
    pub(super) resources: Arc<[rdna::analysis::Resource]>,
    pub(super) untracked_accesses: bool,
    pub(super) untracked_writes: bool,
}

pub(super) fn buffer_resources(code: &[u32], user_sgprs: u16, base: u16) -> BufferPlan {
    use rdna::{Enc, analysis::ResKind};
    let Ok(program) = rdna::decode_program(code) else {
        return BufferPlan { untracked_accesses: true, untracked_writes: true, ..Default::default() };
    };
    let mut plan = rdna::analysis::analyze(&program, user_sgprs, base);
    let mut buffers = BufferPlan::default();
    for i in &program {
        if matches!(i.enc, Enc::Mubuf | Enc::Mtbuf | Enc::Global | Enc::Flat)
            && !plan.inst_res.contains_key(&i.pc)
        {
            buffers.untracked_accesses = true;
            buffers.untracked_writes |= i.base_name().is_none_or(|name| !name.contains("_load"));
        }
    }
    buffers.resources = std::mem::take(&mut plan.resources).into_iter()
        .filter(|r| matches!(r.kind, ResKind::Buffer | ResKind::Global)).collect();
    buffers
}

pub(super) struct BufferAccess {
    pub(super) range: Range<u64>,
    pub(super) read: bool,
    pub(super) written: bool,
    pub(super) sized: bool,
}

pub(super) fn buffer_ranges(
    plan: &BufferPlan, regions: &Regions, user: &[u32], code_base: u64,
) -> Vec<BufferAccess> {
    use rdna::analysis::ResKind;
    let mut resolver = Resolver { regions, user, code_base };
    plan.resources.iter().filter_map(|resource| {
        let (address, length) = match resource.kind {
            ResKind::Buffer => {
                let [lo, hi, records, _] = resolver.resolve(&resource.dwords).ok()?;
                let address = u64::from(lo) | (u64::from(hi & 0xffff) << 32);
                let stride = u64::from((hi >> 16) & 0x3fff);
                (address, u64::from(records) * stride.max(1))
            }
            ResKind::Global => {
                let [lo, hi] = resolver.resolve(&resource.dwords).ok()?;
                let address = u64::from(lo) | (u64::from(hi) << 32);
                let length = resource.extent.map(u64::from).or_else(|| {
                    let (base, region) = regions.find(address, 1)?;
                    Some(region.size - (address - base))
                })?;
                (address, length)
            }
            _ => return None,
        };
        (address != 0 && length != 0).then_some(BufferAccess {
            range: address..address.saturating_add(length), read: resource.read, written: resource.written,
            sized: !resource.runtime && !resource.open
                && resource.dwords.iter().all(|word| matches!(word,
                    rdna::analysis::Prov::Const(_) | rdna::analysis::Prov::User(_)))
                && (resource.kind == ResKind::Buffer || resource.extent.is_some()),
        })
    }).collect()
}

struct CachedTexture {
    range: Range<u64>,
    texture: Texture,
    staging: Option<Texture>,
}

pub(super) struct Resident {
    range: Range<u64>,
    epoch: Option<u64>,
    debug_fingerprint: Option<u64>,
    consecutive_changes: AtomicU8,
    rearm_after: u8,
    encoded: AtomicBool,
    hashes: Vec<u64>,
    borrowed: bool,
    checked_frame: AtomicU64,
    cause: &'static str,
}

struct FragmentedImage {
    spans: Vec<(u64, u64, u64, u64)>,
    upload: Arc<GpuUpload>,
}

#[derive(Clone)]
struct FragmentedBacking {
    table: Buffer,
    buffers: Vec<Buffer>,
}

struct SparseRead {
    texture: Texture,
    sources: Vec<Option<(u64, u64, u64)>>,
    uploads: Arc<[SparseUpload]>,
}

pub(super) struct Resolver<'a> {
    pub(super) user: &'a [u32],
    pub(super) code_base: u64,
    pub(super) regions: &'a Regions,
}
impl Resolver<'_> {
    fn word(&self, address: u64) -> Option<u32> {
        let (base, region) = self.regions.find(address, 4)?;
        Some(unsafe {
            region
                .buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add((address - base) as usize)
                .cast::<u32>()
                .read_unaligned()
        })
    }

    fn pointer(&self, ptr: &Ptr) -> Option<u64> {
        let user = |r: u16| self.user.get(r as usize).copied();
        match ptr {
            Ptr::User(r) => Some(u64::from(user(*r)?) | (u64::from(user(*r + 1)? & 65535) << 32)),
            Ptr::Pair(lo, hi, clear) => {
                Some(u64::from(user(*lo)? & !clear) | (u64::from(user(*hi)? & 65535) << 32))
            }
            Ptr::Mem(inner, offset) | Ptr::Base(inner, offset) => {
                let address = self.pointer(inner)?.checked_add(u64::from(*offset))?;
                let result =
                    u64::from(self.word(address)?) | (u64::from(self.word(address + 4)?) << 32);
                Some(if matches!(ptr, Ptr::Base(..)) {
                    result & 0xffff_ffff_ffff
                } else {
                    result
                })
            }
            Ptr::Pc(offset) => Some(self.code_base.wrapping_add(*offset)),
        }
    }

    pub(super) fn resolve<const N: usize>(&mut self, words: &[Prov]) -> Result<[u32; N], String> {
        if words.len() != N {
            return Err("descriptor size".into());
        }
        let mut result = [0; N];
        for (dst, word) in result.iter_mut().zip(words) {
            *dst = self
                .leaf(word)
                .ok_or_else(|| format!("unsupported or unmapped descriptor provenance {word:?}"))?;
        }
        Ok(result)
    }

}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TableKey {
    start: u64,
    stride: u64,
    count: u64,
    dimension: u32,
    generation: u64,
    terminated: bool,
}

struct TableSnapshot {
    bytes: u64,
    stamp: u64,
    entries: Arc<[[u32; 8]]>,
}

#[derive(Default)]
struct DescriptorTables(HashMap<TableKey, TableSnapshot>);

impl DescriptorTables {
    fn textures(
        &mut self,
        resolver: &mut Resolver<'_>,
        binding: &shader_msl::ImageBinding,
    ) -> Result<Arc<[[u32; 8]]>, String> {
        let Some(layout) = binding.table else {
            return Ok(Arc::new([resolver.resolve(&binding.texture)?]));
        };
        let regions = resolver.regions;
        let terminated = binding.texture.len() == 2 && binding.table_extent.is_none();
        let (base, limit) = if binding.texture.len() == 2 {
            let p = resolver.resolve::<2>(&binding.texture)?;
            let base = u64::from(p[0]) | (u64::from(p[1] & 65535) << 32);
            let limit = match binding.table_extent {
                Some(extent) => u64::from(extent),
                None => {
                    let (mapped, region) = regions.find(base, 4).ok_or("unmapped image table")?;
                    region.size - (base - mapped)
                }
            };
            (base, limit)
        } else {
            let v = resolver.resolve::<4>(&binding.texture)?;
            let base = u64::from(v[0]) | (u64::from(v[1] & 65535) << 32);
            let limit = u64::from(v[2]) * u64::from(((v[1] >> 16) & 16383).max(1));
            (base, limit)
        };
        let start = u64::from(layout.start);
        let stride = u64::from(layout.stride);
        if binding.dynamic() && stride < 32 {
            return Err("invalid image descriptor stride".into());
        }
        if start + 32 > limit {
            return Err("image table entry out of bounds".into());
        }
        let count = if binding.dynamic() { 1 + (limit - start - 32) / stride } else { 1 };
        let start = base.checked_add(start).ok_or("image table address overflow")?;
        let (mapped, region) = regions.find(start, 32).ok_or("unmapped image table")?;
        let key = TableKey {
            start, stride, count, dimension: binding.dim, generation: region.generation, terminated,
        };
        let stamp = |bytes| regions.image_write_watch.and_then(|watch| (watch.stamp)(start, bytes));
        if let Some(snapshot) = self.0.get(&key)
            && stamp(snapshot.bytes) == Some(snapshot.stamp)
        {
            return Ok(snapshot.entries.clone());
        }

        let mut entries = Vec::new();
        let mut source = (mapped, region);
        let watch = regions.image_write_watch;
        let cutoff = watch.map(|watch| (watch.epoch)());
        let mut armed_end = 0;
        let mut version = Some(0);
        for i in 0..count {
            let offset = i * stride;
            let at = start.checked_add(offset).ok_or("image table address overflow")?;
            if at < source.0 || at - source.0 + 32 > source.1.size {
                source = regions.find(at, 32).ok_or("unmapped image table")?;
            }
            // Arm before reading. Walk a page at a time for pointer-only lists
            // so the surrounding mapping does not determine the watched extent.
            let bytes = offset + 32;
            if version.is_some() && bytes > armed_end {
                let end = if terminated {
                    let page_end = at.saturating_add(32).next_multiple_of(16384);
                    page_end.min(source.0 + source.1.size) - start
                } else {
                    (count - 1) * stride + 32
                };
                version = watch.and_then(|watch| (watch.stamp)(start + armed_end, end - armed_end))
                    .map(|stamp| stamp.max(version.unwrap()));
                armed_end = end;
            }
            let t = unsafe {
                source.1.buffer.contents().cast::<u8>().as_ptr()
                    .add((at - source.0) as usize).cast::<[u32; 8]>().read_unaligned()
            };
            if binding.dynamic() {
                let ty = t[3] >> 28;
                let address = (u64::from(t[0]) << 8) | (u64::from(t[1] & 255) << 40);
                // Pointer-based lists with no explicit extent use a contiguous
                // prefix of valid T#s, as in the other backend.
                let format = ((t[1] >> 20) & 511) as u16;
                if terminated && (address == 0 || !(8..=13).contains(&ty)
                    || rdna::format::gfx10(format).is_none())
                {
                    break;
                }
                let compatible = matches!((binding.dim, ty),
                    (0, 8) | (1 | 2 | 3 | 5, 9) | (2, 10) | (3, 11) | (4, 12) | (5, 13));
                if ty < 8 || (terminated && !compatible) || entries.contains(&t) {
                    continue;
                }
            }
            if entries.len() == binding.texture_slots() {
                return Err("image descriptor table size".into());
            }
            entries.push(t);
        }
        let entries: Arc<[_]> = entries.into();
        // A write on a page already read can be hidden by a newer stamp on
        // a page visited later. Cache only if all pages predate the scan.
        if let Some(version) = version
            && cutoff.is_some_and(|cutoff| version <= cutoff)
            && stamp(armed_end) == Some(version)
        {
            if self.0.len() >= 1024 {
                self.0.clear();
            }
            self.0.insert(key, TableSnapshot { bytes: armed_end, stamp: version, entries: entries.clone() });
        }
        Ok(entries)
    }

    fn invalidate(&mut self, range: &Range<u64>) {
        self.0.retain(|key, table| key.start >= range.end || key.start + table.bytes <= range.start);
    }
}

impl<'a> ExprEnv<'a> for Resolver<'_> {
    fn leaf(&mut self, word: &'a Prov) -> Option<u32> {
        match word {
            Prov::User(r) => self.user.get(*r as usize).copied(),
            Prov::Const(w) => Some(*w),
            Prov::Mem(ptr, offset) => self.load(ptr, *offset),
            Prov::PtrLo(ptr, bias) => {
                Some(self.pointer(ptr)?.wrapping_add(u64::from(*bias)) as u32)
            }
            Prov::PtrHi(ptr, bias) => {
                Some((self.pointer(ptr)?.wrapping_add(u64::from(*bias)) >> 32) as u32)
            }
            Prov::Expr(expr) => expr.eval(self),
            _ => None,
        }
    }

    fn load(&mut self, ptr: &'a Ptr, offset: u32) -> Option<u32> {
        self.word(self.pointer(ptr)?.checked_add(u64::from(offset))? & !3)
    }
}

pub(super) fn validate_dcc_layouts(
    cache: &mut Cache,
    bindings: &[shader_msl::ImageBinding],
    regions: &Regions,
    user: &[u32],
    code_base: u64,
) -> Result<(), String> {
    let mut resolver = Resolver { user, code_base, regions };
    for binding in bindings {
        for &t in cache.descriptor_tables.textures(&mut resolver, binding)?.iter() {
            if t[6] & (1 << 21) != 0 {
                metadata::dcc_view_addresses(t).inspect_err(|reason| {
                    if std::env::var_os("DS_METAL_TRACE_IMAGE").is_some() {
                        trace_image(code_base, binding, &t, reason, format_args!(""));
                    }
                })?;
            }
        }
    }
    Ok(())
}

pub(super) fn pixel_format(id: u16) -> Result<(MTLPixelFormat, usize), String> {
    use MTLPixelFormat as P;
    Ok(match id {
        20 => (P::R32Uint, 1),
        21 => (P::R32Sint, 2),
        22 => (P::R32Float, 0),
        62 => (P::RG32Uint, 1),
        63 => (P::RG32Sint, 2),
        64 => (P::RG32Float, 0),
        72 | 75 => (P::RGBA32Uint, 1),
        73 | 76 => (P::RGBA32Sint, 2),
        74 | 77 => (P::RGBA32Float, 0),
        1 => (P::R8Unorm, 0),
        5 => (P::R8Uint, 1),
        6 => (P::R8Sint, 2),
        14 => (P::RG8Unorm, 0),
        18 => (P::RG8Uint, 1),
        19 => (P::RG8Sint, 2),
        56 => (P::RGBA8Unorm, 0),
        130 => (P::RGBA8Unorm_sRGB, 0),
        169 => (P::BC1_RGBA, 0),
        170 => (P::BC1_RGBA_sRGB, 0),
        171 => (P::BC2_RGBA, 0),
        172 => (P::BC2_RGBA_sRGB, 0),
        173 => (P::BC3_RGBA, 0),
        174 => (P::BC3_RGBA_sRGB, 0),
        175 => (P::BC4_RUnorm, 0),
        176 => (P::BC4_RSnorm, 0),
        177 => (P::BC5_RGUnorm, 0),
        178 => (P::BC5_RGSnorm, 0),
        179 => (P::BC6H_RGBUfloat, 0),
        180 => (P::BC6H_RGBFloat, 0),
        181 => (P::BC7_RGBAUnorm, 0),
        182 => (P::BC7_RGBAUnorm_sRGB, 0),
        7 => (P::R16Unorm, 0),
        23 => (P::RG16Unorm, 0),
        65 => (P::RGBA16Unorm, 0),
        13 => (P::R16Float, 0),
        29 => (P::RG16Float, 0),
        36 => (P::RG11B10Float, 0),
        71 => (P::RGBA16Float, 0),
        _ => {
            return Err(format!(
                "unsupported image format {} ({id})",
                rdna::format::gfx10(id).map_or("unknown", |f| f.name)
            ));
        }
    })
}

#[derive(Clone, Copy)]
pub(super) struct AttachmentPlane {
    pub level: usize,
    pub slice: usize,
    pub volume: bool,
}

#[derive(Clone)]
pub(super) struct CopyImage {
    pub(super) texture: Texture,
    pub(super) staging: Texture,
    pub(super) buffer: Buffer,
    pub(super) offset: usize,
    pub(super) layout: Layout,
    pub(super) first: usize,
    pub(super) levels: usize,
    pub(super) slices: u32,
    pub(super) base_slice: u32,
    pub(super) attachment_plane: Option<AttachmentPlane>,
    pub(super) layout_offset: u64,
    pub(super) volume: bool,
    pub(super) compressed_extent: Option<(u32, u32)>,
    pub(super) bytes: usize,
    pub(super) alpha: u32,
    pub(super) clear: Option<[u8; 16]>,
    pub(super) written: bool,
}

impl CopyImage {
    fn fresh_staging(&self, device: &Device) -> Result<Texture, String> {
        let desc = MTLTextureDescriptor::new();
        unsafe {
            desc.setPixelFormat(self.staging.pixelFormat());
            desc.setWidth(self.staging.width());
            desc.setHeight(self.staging.height());
            desc.setDepth(self.staging.depth());
            desc.setTextureType(self.staging.textureType());
            desc.setMipmapLevelCount(self.staging.mipmapLevelCount());
            desc.setArrayLength(self.staging.arrayLength());
        }
        desc.setStorageMode(MTLStorageMode::Shared);
        device.newTextureWithDescriptor(&desc).ok_or_else(|| "image staging allocation".into())
    }

    pub(super) fn gpu_upload(&self, device: &Device, pipeline: &OnceLock<Option<Pipeline>>) -> Option<Arc<GpuUpload>> {
        let base = &self.layout.mips[self.first];
        let bytes = base.width as usize * base.height as usize * self.bytes * self.slices as usize;
        if self.clear.is_some() || self.bytes == 12 || (!self.written && bytes < 32 * 1024) {
            return None;
        }
        let pipeline = layout_pipeline(device, pipeline)?;
        let mut geometry = TransferGeometry::default();
        let (texture_level, texture_slice, texture_volume) = self.attachment_plane
            .map_or((0, 0, self.volume), |plane| (plane.level, plane.slice, plane.volume));
        for level in 0..self.levels {
            let mip_index = self.first + level;
            let mip = &self.layout.mips[mip_index];
            let (width, height) = self.compressed_extent.map_or((mip.width, mip.height), |(w, h)| {
                ((w >> mip_index).max(1), (h >> mip_index).max(1))
            });
            for slice in 0..self.slices {
                geometry.push(
                    self.layout.plane_offsets(mip_index, self.base_slice + slice).upload_table(self.layout_offset),
                    [mip.width, mip.height, self.bytes as u32],
                    size([width, height, 1]),
                    texture_level + level,
                    texture_slice + slice as usize,
                    texture_volume,
                );
            }
        }
        GpuUpload::new(
            device, pipeline, self.buffer.clone(), self.offset, self.texture.clone(), geometry, self.written,
        )
    }

    pub(super) fn transfer(&mut self, download: bool) {
        self.transfer_from(download, None);
    }

    fn transfer_from(&mut self, download: bool, source: Option<&[u8]>) {
        debug_assert!(!download || source.is_none());
        match self.bytes {
            1 => self.transfer_width::<1>(download, source),
            2 => self.transfer_width::<2>(download, source),
            4 => self.transfer_width::<4>(download, source),
            8 => self.transfer_width::<8>(download, source),
            12 => self.transfer_width::<12>(download, source),
            16 => self.transfer_width::<16>(download, source),
            _ => unreachable!("unsupported image element size"),
        }
    }

    fn transfer_width<const BYTES: usize>(&mut self, download: bool, source: Option<&[u8]>) {
        let guest_base = unsafe { self.buffer.contents().as_ptr().cast::<u8>().add(self.offset) };
        let input = source.map_or(guest_base.cast_const(), |bytes| bytes.as_ptr());
        for level in 0..self.levels {
            for slice in 0..self.slices {
                let mip = &self.layout.mips[self.first + level];
                let metal_bytes = if BYTES == 12 { 16 } else { BYTES };
                let row = mip.width as usize * metal_bytes;
                let mut data = vec![0u8; row * mip.height as usize];
                let (texel_width, texel_height) = self.compressed_extent.map_or((mip.width, mip.height), |(w, h)| {
                    ((w >> (self.first + level)).max(1), (h >> (self.first + level)).max(1))
                });
                let region = MTLRegion {
                    origin: MTLOrigin {
                        x: 0,
                        y: 0,
                        z: if self.volume { slice as usize } else { 0 },
                    },
                    size: MTLSize {
                        width: texel_width as usize,
                        height: texel_height as usize,
                        depth: 1,
                    },
                };
                let ptr = NonNull::new(data.as_mut_ptr().cast()).unwrap();
                unsafe {
                    if download {
                        self.staging
                            .getBytes_bytesPerRow_bytesPerImage_fromRegion_mipmapLevel_slice(
                                ptr,
                                row,
                                row * mip.height as usize,
                                region,
                                level,
                                if self.volume { 0 } else { slice as usize },
                            );
                    }
                    if let Some(clear) = self.clear {
                        debug_assert!(!download && !self.written);
                        for texel in data.chunks_exact_mut(metal_bytes) {
                            texel.copy_from_slice(&clear[..metal_bytes]);
                        }
                    } else {
                        let offsets = self.layout.plane_offsets(self.first + level, self.base_slice + slice);
                        for y in 0..mip.height as usize {
                            for (x, guest_offset) in offsets.row(y).enumerate() {
                                let guest_offset = guest_offset - self.layout_offset as usize;
                                let packed = data
                                    .as_mut_ptr()
                                    .add(y * row + x * metal_bytes);
                                if download {
                                    std::ptr::copy_nonoverlapping(packed, guest_base.add(guest_offset), BYTES);
                                } else {
                                    std::ptr::copy_nonoverlapping(input.add(guest_offset), packed, BYTES);
                                    if BYTES == 12 {
                                        packed.add(12).cast::<u32>().write_unaligned(self.alpha);
                                    }
                                }
                            }
                        }
                    }
                    if !download {
                        self.staging
                            .replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                                region,
                                level,
                                if self.volume { 0 } else { slice as usize },
                                ptr,
                                row,
                                row * mip.height as usize,
                            );
                    }
                }
            }
        }
    }
}

fn layout_pipeline(device: &Device, pipeline: &OnceLock<Option<Pipeline>>) -> Option<Pipeline> {
    pipeline.get_or_init(|| {
            let source = NSString::from_str(r#"
                #include <metal_stdlib>
                using namespace metal;
                // Use equal-width types so comparison preserves NaN payloads
                // and padding and never invokes float conversions.
                #define TRANSFER(T, equal) { \
                    device T& packed_texel = *reinterpret_cast<device T*>(linear + packed); \
                    device T* tile = reinterpret_cast<device T*>(address); \
                    if (!writeback) { packed_texel = address ? *tile : T(0); } \
                    else if (address) { \
                        T before = *tile, after = packed_texel; \
                        if (!(equal)) *tile = after; \
                    } \
                }
                kernel void detile(device uchar* guest [[buffer(0)]],
                                   device uchar* linear [[buffer(1)]],
                                   device const ulong2* offsets [[buffer(2)]],
                                   constant uint4& shape [[buffer(3)]],
                                   constant uint& writeback [[buffer(5)]],
                                   device const ulong* spans [[buffer(6)]],
                                   constant uint& count [[buffer(7)]],
                                   uint2 pos [[thread_position_in_grid]]) {
                    if (pos.x >= shape.x || pos.y >= shape.y) return;
                    ulong2 col = offsets[pos.x], row = offsets[shape.x + pos.y];
                    ulong tiled = col.x + row.x + (col.y ^ row.y);
                    ulong packed = pos.y * shape.w + pos.x * shape.z;
                    ulong address = reinterpret_cast<ulong>(guest) + tiled;
                    if (count) {
                        address = 0;
                        uint lo = 0, hi = count;
                        while (lo < hi) {
                            uint mid = lo + (hi - lo) / 2;
                            if (spans[3 * mid] <= tiled) lo = mid + 1;
                            else hi = mid;
                        }
                        if (lo) {
                            device const ulong* span = spans + 3 * (lo - 1);
                            if (tiled + shape.z <= span[1]) address = span[2] + (tiled - span[0]);
                        }
                    }
                    switch (shape.z) {
                        case 1: TRANSFER(uchar, before == after); break;
                        case 2: TRANSFER(ushort, before == after); break;
                        case 4: TRANSFER(uint, before == after); break;
                        case 8: TRANSFER(uint2, all(before == after)); break;
                        case 16: TRANSFER(uint4, all(before == after)); break;
                    }
                }
            "#);
            let library = device.newLibraryWithSource_options_error(&source, Some(&compile_options())).ok()?;
            let function = library.newFunctionWithName(&NSString::from_str("detile"))?;
            device.newComputePipelineStateWithFunction_error(&function).ok()
    }).clone()
}

#[derive(Default)]
struct TransferGeometry {
    table: Vec<[u64; 2]>,
    planes: Vec<TransferPlane>,
    length: usize,
}

impl TransferGeometry {
    fn push(
        &mut self,
        offsets: Vec<[u64; 2]>,
        [width, height, element]: [u32; 3],
        texture_size: MTLSize,
        level: usize,
        slice: usize,
        volume: bool,
    ) {
        let row = (width * element).next_multiple_of(256);
        self.planes.push(TransferPlane {
            offsets: std::mem::size_of_val(self.table.as_slice()),
            packed: self.length,
            shape: [width, height, element, row],
            texture_size,
            origin: MTLOrigin { x: 0, y: 0, z: if volume { slice } else { 0 } },
            level,
            slice: if volume { 0 } else { slice },
        });
        self.table.extend(offsets);
        self.length += row as usize * height as usize;
    }
}

#[derive(Clone)]
pub(super) struct GpuUpload {
    source: Buffer,
    offset: usize,
    texture: Texture,
    offsets: Buffer,
    linear: Buffer,
    written: bool,
    pipeline: Pipeline,
    planes: Vec<TransferPlane>,
    backing: Option<FragmentedBacking>,
}

#[derive(Clone)]
struct TransferPlane {
    offsets: usize,
    packed: usize,
    shape: [u32; 4],
    texture_size: MTLSize,
    origin: MTLOrigin,
    level: usize,
    slice: usize,
}

impl GpuUpload {
    fn new(
        device: &Device,
        pipeline: Pipeline,
        source: Buffer,
        offset: usize,
        texture: Texture,
        geometry: TransferGeometry,
        written: bool,
    ) -> Option<Arc<Self>> {
        let TransferGeometry { table, planes, length } = geometry;
        let offsets = unsafe {
            device.newBufferWithBytes_length_options(
                NonNull::new(table.as_ptr().cast_mut().cast()).unwrap(),
                std::mem::size_of_val(table.as_slice()),
                MTLResourceOptions::StorageModeShared,
            )
        }?;
        let linear = device.newBufferWithLength_options(length, MTLResourceOptions::StorageModePrivate)?;
        Some(Arc::new(Self {
            source, offset, texture, offsets, linear, written, pipeline, planes, backing: None,
        }))
    }

    pub(super) fn scratch_bytes(&self) -> usize {
        self.offsets.length() + self.linear.length()
    }

    fn select(self: Arc<Self>, planes: &[usize]) -> Arc<Self> {
        if planes.len() == self.planes.len() {
            return self;
        }
        debug_assert!(!self.written);
        Arc::new(Self {
            planes: planes.iter().map(|&index| self.planes[index].clone()).collect(),
            ..(*self).clone()
        })
    }

    fn encode_layout(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>, writeback: bool) {
        let direction = u32::from(writeback);
        encoder.setComputePipelineState(&self.pipeline);
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&self.source), self.offset, 0);
            encoder.setBytes_length_atIndex(NonNull::from(&direction).cast(), 4, 5);
        }
        let count = self.backing.as_ref().map_or(0, |backing| (backing.buffers.len()) as u32);
        if let Some(backing) = &self.backing {
            let usage = if writeback { MTLResourceUsage::Write } else { MTLResourceUsage::Read };
            for buffer in &backing.buffers {
                encoder.useResource_usage(ProtocolObject::from_ref(&**buffer), usage);
            }
        }
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(self.backing.as_ref().map_or(&*self.offsets, |b| &*b.table)), 0, 6);
            encoder.setBytes_length_atIndex(NonNull::from(&count).cast(), 4, 7);
        }
        for plane in &self.planes {
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&self.linear), plane.packed, 1);
                encoder.setBuffer_offset_atIndex(Some(&self.offsets), plane.offsets, 2);
                encoder.setBytes_length_atIndex(NonNull::from(&plane.shape).cast(), 16, 3);
            }
            encoder.dispatchThreads_threadsPerThreadgroup(
                size([plane.shape[0], plane.shape[1], 1]),
                size([8, 8, 1]),
            );
        }
    }

    fn blit(&self, encoder: &ProtocolObject<dyn MTLBlitCommandEncoder>, writeback: bool) {
        for plane in &self.planes {
            let row = plane.shape[3] as usize;
            let bytes = row * plane.shape[1] as usize;
            unsafe {
                if writeback {
                    encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                        &self.texture, plane.slice, plane.level, plane.origin, plane.texture_size,
                        &self.linear, plane.packed, row, bytes,
                    );
                } else {
                    encoder.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        &self.linear, plane.packed, row, bytes, plane.texture_size,
                        &self.texture, plane.slice, plane.level, plane.origin,
                    );
                }
            }
        }
    }
}

/// Each sparse mip has one transfer grid, with its resident slices in z.
pub(super) struct SparseUpload {
    texture: Texture,
    sources: Vec<Buffer>,
    addresses: Buffer,
    offsets: Buffer,
    packed: Buffer,
    pipeline: Pipeline,
    shape: [u32; 4],
    texture_size: MTLSize,
    level: usize,
    slices: Vec<usize>,
}

impl SparseUpload {
    fn new(
        device: &Device,
        pipeline: Pipeline,
        texture: Texture,
        sources: Vec<(usize, &Region, usize)>,
        offsets: Vec<[u64; 2]>,
        [width, height, bytes]: [u32; 3],
        texture_size: MTLSize,
        level: usize,
    ) -> Option<Self> {
        let row = (width * bytes).next_multiple_of(256);
        let shared = |data: NonNull<std::ffi::c_void>, length| unsafe {
            device.newBufferWithBytes_length_options(data, length, MTLResourceOptions::StorageModeShared)
        };
        let (slices, addresses): (Vec<_>, Vec<_>) = sources.iter().map(|&(slice, region, offset)| {
            (slice, region.buffer.gpuAddress() + offset as u64)
        }).unzip();
        let addresses = shared(NonNull::from(addresses.first()?).cast(), std::mem::size_of_val(addresses.as_slice()))?;
        let offsets = shared(NonNull::from(offsets.first()?).cast(), std::mem::size_of_val(offsets.as_slice()))?;
        let mut sources: Vec<_> = sources.into_iter().map(|(_, region, _)| region.buffer.clone()).collect();
        sources.sort_unstable_by_key(|buffer| buffer.gpuAddress());
        sources.dedup_by_key(|buffer| buffer.gpuAddress());
        let packed = device.newBufferWithLength_options(
            row as usize * height as usize * slices.len(), MTLResourceOptions::StorageModePrivate,
        )?;
        Some(Self { texture, sources, addresses, offsets, packed, pipeline,
            shape: [width, height, bytes, row], texture_size, level, slices })
    }

    fn detile(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        let resources: Vec<_> = self.sources.iter()
            .map(|b| NonNull::from(ProtocolObject::from_ref(&**b))).collect();
        encoder.setComputePipelineState(&self.pipeline);
        unsafe {
            encoder.useResources_count_usage(NonNull::from(&resources[0]), resources.len(), MTLResourceUsage::Read);
            encoder.setBuffer_offset_atIndex(Some(&self.addresses), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(&self.packed), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(&self.offsets), 0, 2);
            encoder.setBytes_length_atIndex(NonNull::from(&self.shape).cast(), 16, 3);
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size([self.shape[0], self.shape[1], self.slices.len() as u32]), size([8, 8, 1]),
        );
    }

    fn blit(&self, encoder: &ProtocolObject<dyn MTLBlitCommandEncoder>) {
        let row = self.shape[3] as usize;
        let bytes = row * self.shape[1] as usize;
        for (i, &slice) in self.slices.iter().enumerate() {
            unsafe {
                encoder.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    &self.packed, i * bytes, row, bytes, self.texture_size,
                    &self.texture, slice, self.level, MTLOrigin { x: 0, y: 0, z: 0 },
                );
            }
        }
    }
}

fn sparse_pipeline(device: &Device, cache: &OnceLock<Option<Pipeline>>) -> Option<Pipeline> {
    cache.get_or_init(|| {
        let source = NSString::from_str(r#"
            #include <metal_stdlib>
            using namespace metal;
            kernel void sparse_detile(device const ulong* sources [[buffer(0)]],
                                      device uchar* packed [[buffer(1)]],
                                      device const ulong2* offsets [[buffer(2)]],
                                      constant uint4& shape [[buffer(3)]],
                                      uint3 pos [[thread_position_in_grid]]) {
                if (pos.x >= shape.x || pos.y >= shape.y) return;
                ulong2 col = offsets[pos.x], row = offsets[shape.x + pos.y];
                device const uchar* src = reinterpret_cast<device const uchar*>(sources[pos.z]);
                src += col.x + row.x + (col.y ^ row.y);
                device uchar* dst = packed + (ulong(pos.z) * shape.y + pos.y) * shape.w + pos.x * shape.z;
                switch (shape.z) {
                    case 1: *dst = *src; break;
                    case 2: *(device ushort*)dst = *(device const ushort*)src; break;
                    case 4: *(device uint*)dst = *(device const uint*)src; break;
                    case 8: *(device uint2*)dst = *(device const uint2*)src; break;
                    case 16: *(device uint4*)dst = *(device const uint4*)src; break;
                }
            }
        "#);
        let library = device.newLibraryWithSource_options_error(&source, Some(&compile_options())).ok()?;
        let function = library.newFunctionWithName(&NSString::from_str("sparse_detile"))?;
        device.newComputePipelineStateWithFunction_error(&function).ok()
    }).clone()
}

pub(super) fn blit_staged(
    cb: &ProtocolObject<dyn MTLCommandBuffer>,
    copies: &[CopyImage],
    uploads: &[Arc<GpuUpload>],
    sparse: &[Arc<[SparseUpload]>],
    download: bool,
) -> u64 {
    let transfers = || uploads.iter().filter(|u| !download || u.written);
    let sparse = if download { &[] } else { sparse };
    let count = transfers().count() + sparse.iter().map(|mips| mips.len()).sum::<usize>();
    if count == 0 && !copies.iter().any(|copy| !download || copy.written) {
        return 0;
    }
    let encode_layout = || {
        if count != 0 {
            let encoder = cb.computeCommandEncoder().expect("image layout encoder");
            if profile_gpu_purposes() {
                let label = if download { "Retile image" } else { "Detile image" };
                encoder.setLabel(Some(&NSString::from_str(label)));
            }
            for transfer in transfers() {
                transfer.encode_layout(&encoder, download);
            }
            for mip in sparse.iter().flat_map(|mips| mips.iter()) {
                mip.detile(&encoder);
            }
            encoder.endEncoding();
        }
    };
    if !download {
        encode_layout();
    }
    let encoder = cb.blitCommandEncoder().expect("image blit encoder");
    if profile_gpu_purposes() {
        let label = if download { "Texture to staging" } else { "Staging to texture" };
        encoder.setLabel(Some(&NSString::from_str(label)));
    }
    for transfer in transfers() {
        transfer.blit(&encoder, download);
    }
    for mip in sparse.iter().flat_map(|mips| mips.iter()) {
        mip.blit(&encoder);
    }
    for c in copies {
        if !download || c.written {
            let (src, dst) = if download { (&c.texture, &c.staging) } else { (&c.staging, &c.texture) };
            unsafe {
                if let Some(plane) = c.attachment_plane {
                    let staging = (0, 0, MTLOrigin { x: 0, y: 0, z: 0 });
                    let attachment = (
                        plane.level,
                        if plane.volume { 0 } else { plane.slice },
                        MTLOrigin { x: 0, y: 0, z: if plane.volume { plane.slice } else { 0 } },
                    );
                    let (source, destination) = if download { (attachment, staging) } else { (staging, attachment) };
                    let mip = &c.layout.mips[c.first];
                    encoder.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        src, source.1, source.0, source.2, size([mip.width, mip.height, 1]), dst,
                        destination.1, destination.0, destination.2,
                    );
                } else {
                    encoder.copyFromTexture_toTexture(src, dst);
                }
            }
        }
    }
    encoder.endEncoding();
    if download {
        encode_layout();
        0
    } else {
        count as u64
    }
}

pub(super) struct Bound {
    pub table: Buffer,
    textures: Vec<(Texture, bool)>,
    _samplers: Vec<Sampler>,
    descriptors: Vec<Buffer>,
    copies: Vec<CopyImage>,
    gpu_uploads: Vec<Arc<GpuUpload>>,
    sparse_uploads: Vec<Arc<[SparseUpload]>>,
    refilled: Vec<Arc<Resident>>,
    writes: Vec<(SurfaceKey, Range<u64>, Texture, Option<CopyImage>, Option<Arc<GpuUpload>>)>,
    written_owners: Vec<SurfaceKey>,
    ranges: Vec<(ImagePart, MTLResourceID, bool, bool)>,
}
impl Bound {
    #[cfg(test)]
    pub(super) fn texture_for_test(&self) -> &ProtocolObject<dyn MTLTexture> {
        &self.textures[0].0
    }

    pub fn bind(&self, encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        for buffer in &self.descriptors {
            encoder.useResource_usage(ProtocolObject::from_ref(&**buffer), MTLResourceUsage::Read);
        }
        for (texture, written) in &self.textures {
            encoder.useResource_usage(
                ProtocolObject::from_ref(&**texture),
                if *written {
                    MTLResourceUsage::Read | MTLResourceUsage::Write
                } else {
                    MTLResourceUsage::Read
                },
            );
        }
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&self.table), 0, shader_msl::IMAGE_BUFFER);
        }
    }
    pub fn bind_render(&self, encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>, stages: MTLRenderStages) {
        for buffer in &self.descriptors {
            encoder.useResource_usage_stages(
                ProtocolObject::from_ref(&**buffer),
                MTLResourceUsage::Read,
                stages,
            );
        }
        for (texture, written) in &self.textures {
            encoder.useResource_usage_stages(
                ProtocolObject::from_ref(&**texture),
                if *written {
                    MTLResourceUsage::Read | MTLResourceUsage::Write
                } else {
                    MTLResourceUsage::Read
                },
                stages,
            );
        }
        unsafe {
            if stages == MTLRenderStages::Vertex {
                encoder.setVertexBuffer_offset_atIndex(Some(&self.table), 0, shader_msl::IMAGE_BUFFER);
            } else if stages == MTLRenderStages::Mesh {
                encoder.setMeshBuffer_offset_atIndex(
                    Some(&self.table),
                    0,
                    shader_msl::IMAGE_BUFFER,
                );
            } else {
                encoder.setFragmentBuffer_offset_atIndex(
                    Some(&self.table),
                    0,
                    shader_msl::IMAGE_BUFFER,
                );
            }
        }
    }

    pub fn feedback_conflicts(&self, range: Range<u64>) -> bool {
        // A staged read-only view is a snapshot taken after the preceding
        // pass was written back. Direct or writable aliases still conflict.
        self.ranges.iter().any(|(r, _, written, staged)| {
            (*written || !*staged) && r.bytes.start < range.end && range.start < r.bytes.end
        })
    }

    pub fn conflicts(&self, other: &Self) -> bool {
        self.ranges.iter().any(|(a, _, aw, _)| {
            other
                .ranges
                .iter()
                .any(|(b, _, bw, _)| (*aw || *bw) && a.overlaps(b))
        })
    }

    pub fn guest_written_ranges(&self) -> impl Iterator<Item = &Range<u64>> {
        self.ranges.iter().filter_map(|(part, _, written, private)| (*written && !*private).then_some(&part.bytes))
    }

    pub fn invalidate_refills(&self) {
        for entry in &self.refilled {
            entry.encoded.store(false, Ordering::Relaxed);
        }
    }

    pub fn blit(&self, cb: &ProtocolObject<dyn MTLCommandBuffer>, download: bool) -> u64 {
        let uploads = blit_staged(cb, &self.copies, &self.gpu_uploads, &self.sparse_uploads, download);
        if !download {
            for entry in &self.refilled {
                entry.encoded.store(true, Ordering::Relaxed);
            }
        }
        uploads
    }

    pub(super) fn store(&mut self, cache: &mut Cache, mut span: Option<&mut Span>) {
        for (key, range, texture, cpu, gpu) in self.writes.drain(..) {
            let ready = span.as_deref_mut().map(Span::mark_image_write);
            cache.own(key, range, texture, cpu, gpu, ready);
        }
        for key in self.written_owners.drain(..) {
            if let Some(image) = cache.owned.get_mut(&key.address).and_then(|surfaces| surfaces.get_mut(&key)) {
                image.ready = span.as_deref_mut().map(Span::mark_image_write);
                cache.write_generation += 1;
                image.written_at = cache.write_generation;
            }
        }
    }

    pub(super) fn count_uploads(&self, counts: &mut Counts) {
        let mut recorded = 0;
        for entry in &self.refilled {
            *counts.image_copies.entry(entry.cause).or_default() += 1;
            recorded += 1;
        }
        let transfers = self.copies.len() + self.gpu_uploads.iter().map(|upload| upload.planes.len()).sum::<usize>()
            + self.sparse_uploads.iter().map(|uploads| uploads.len()).sum::<usize>();
        if transfers > recorded {
            *counts.image_copies.entry("upload: uncached image").or_default() += (transfers - recorded) as u64;
        }
    }

    pub fn needs_upload(&self) -> bool {
        !self.copies.is_empty() || !self.gpu_uploads.is_empty() || !self.sparse_uploads.is_empty()
    }


}

pub(super) struct ImageView {
    id: u16,
    format: MTLPixelFormat,
    class: usize,
    bytes: usize,
    compressed: bool,
    width: u32,
    height: u32,
    first: usize,
    levels: usize,
    sw: u32,
    volume: bool,
    cube: bool,
    array: bool,
    base_slice: u32,
    texture_type: MTLTextureType,
    slices: u32,
    layout: Layout,
    pub(super) address: u64,
    size: u64,
}

#[derive(Clone, Debug)]
pub(super) struct ImagePart {
    pub(super) bytes: Range<u64>,
    tail: Option<TailRect>,
}

#[derive(Clone, Debug)]
struct TailRect {
    swizzle: u32,
    bytes_per_element: usize,
    x: Range<u32>,
    y: Range<u32>,
}

impl ImagePart {
    pub(super) fn overlaps(&self, other: &Self) -> bool {
        if self.bytes.start >= other.bytes.end || other.bytes.start >= self.bytes.end {
            return false;
        }
        if let (Some(a), Some(b)) = (&self.tail, &other.tail) {
            // Within the same block and address pattern, disjoint element
            // rectangles cannot alias, even though the mips share a block.
            if self.bytes == other.bytes && a.swizzle == b.swizzle && a.bytes_per_element == b.bytes_per_element {
                return a.x.start < b.x.end && b.x.start < a.x.end
                    && a.y.start < b.y.end && b.y.start < a.y.end;
            }
        }
        true
    }
}

/// Component selection and sampling LOD are applied by MSL. They do
/// not change the Metal resource backing an otherwise identical view.
pub(super) fn texture_words(mut t: [u32; 8]) -> [u32; 8] {
    t[1] &= !(0xfff << 8);
    t[3] &= !0xfff;
    t
}

pub(super) fn plane_range(layout: &Layout, address: u64, bytes: usize, mip: usize, slice: u32) -> Range<u64> {
    let plane = &layout.mips[mip];
    let start = address + u64::from(slice) * layout.slice_size + plane.offset;
    let size = if plane.tail.is_some() {
        1u64 << layout.block_log2
    } else {
        u64::from(plane.pitch) * u64::from(plane.padded_height) * bytes as u64
    };
    start..start + size
}

impl ImageView {
    pub(super) fn subresources(&self) -> Vec<ImagePart> {
        if self.layout.thick() {
            return vec![ImagePart { bytes: self.address..self.address + self.size, tail: None }];
        }
        (self.first..self.first + self.levels).flat_map(|level| {
            (self.base_slice..self.base_slice + self.slices).map(move |slice| {
                let mip = &self.layout.mips[level];
                let bytes = plane_range(&self.layout, self.address, self.bytes, level, slice);
                let tail = mip.tail.and_then(|(x, y)| {
                    let x = x..x + mip.width;
                    let y = y..y + mip.height;
                    (x.end <= self.layout.block_w && y.end <= self.layout.block_h).then_some(TailRect {
                        swizzle: self.sw,
                        bytes_per_element: self.bytes,
                        x,
                        y,
                    })
                });
                ImagePart { bytes, tail }
            })
        }).collect()
    }

    fn descriptor(&self) -> Retained<MTLTextureDescriptor> {
        let desc = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                self.format,
                (self.width >> self.first).max(1) as usize,
                (self.height >> self.first).max(1) as usize,
                self.levels > 1,
            )
        };
        unsafe {
            desc.setMipmapLevelCount(self.levels);
            desc.setTextureType(self.texture_type);
            desc.setDepth(if self.volume { self.slices as usize } else { 1 });
            desc.setArrayLength(if self.cube {
                self.slices as usize / 6
            } else if self.array {
                self.slices as usize
            } else {
                1
            });
        }
        desc.setStorageMode(MTLStorageMode::Shared);
        desc.setUsage(if self.compressed || self.id == 130 {
            MTLTextureUsage::ShaderRead
        } else {
            MTLTextureUsage::ShaderRead | MTLTextureUsage::ShaderWrite
        });
        desc
    }

    pub(super) fn needs_staging(&self, device: &Device, offset: u64) -> bool {
        if self.compressed || self.id == 130 || self.array || self.volume
            || self.sw != 0 || self.bytes == 12 || self.levels != 1
        {
            return true;
        }
        let alignment = device.minimumLinearTextureAlignmentForPixelFormat(self.format) as u64;
        let mip = &self.layout.mips[self.first];
        alignment == 0 || (offset + mip.offset) % alignment != 0
            || (u64::from(mip.pitch) * self.bytes as u64) % alignment != 0
    }
}

pub(super) fn image_view(
    device: &Device,
    t: [u32; 8],
    dim: u32,
    written: bool,
    sampled: bool,
) -> Result<ImageView, String> {
    let id = ((t[1] >> 20) & 511) as u16;
    let (format, class) = pixel_format(id)?;
    let guest_format = rdna::format::gfx10(id).unwrap();
    let bytes = guest_format.bytes() as usize;
    let compressed = guest_format.block;
    if compressed && (written || !device.supportsBCTextureCompression()) {
        return Err("unsupported writable BC image or device BC support".into());
    }
    if id == 130 && written { return Err("writable sRGB image".into()); }
    let width = ((t[1] >> 30) | ((t[2] & 4095) << 2)) + 1;
    let height = if matches!(dim, 0 | 4) {
        1
    } else {
        ((t[2] >> 14) & 16383) + 1
    };
    let first = ((t[3] >> 12) & 15) as usize;
    let last = ((t[3] >> 16) & 15) as usize;
    let levels = last.checked_sub(first).ok_or("invalid image mip range")? + 1;
    let max_mip = last.max(((t[5] >> 4) & 15) as usize);
    let sw = (t[3] >> 20) & 31;
    let ty = t[3] >> 28;
    let volume = dim == 2;
    let cube = dim == 3 && sampled;
    let array = matches!(dim, 3..=5);
    let depth = (t[4] & 0x1fff) + 1;
    let base_slice = (t[4] >> 16) & 0x1fff;
    let (texture_type, slices) = match (dim, ty) {
        (0, 8) | (1, 9) => (MTLTextureType::Type2D, 1),
        (3 | 5, 9) if !cube && depth == 1 && base_slice == 0 => (MTLTextureType::Type2DArray, 1),
        (2, 10) | (2, 9) => (MTLTextureType::Type3D, depth),
        (3, 11)
            if cube && depth % 6 == 0 && base_slice % 6 == 0 && depth > base_slice =>
        {
            (MTLTextureType::TypeCubeArray, depth - base_slice)
        }
        (3, 11) if cube => return Err("invalid cube array face range".into()),
        (3, 11) | (4, 12) | (5, 13) => (
            MTLTextureType::Type2DArray,
            depth
                .checked_sub(base_slice)
                .filter(|&n| n > 0)
                .ok_or("invalid image slice range")?,
        ),
        _ => {
            return Err(format!(
                "unsupported T# image type {ty} for DIM {}",
                dim
            ));
        }
    };
    if volume && (!matches!(sw, 0 | 9) || max_mip != 0 || base_slice != 0) {
        return Err("unsupported tiled or mipmapped 3D texture".into());
    }
    if !array && !volume && (depth != 1 || base_slice != 0) {
        return Err("unsupported image depth or array slice".into());
    }
    if max_mip >= (32 - width.max(height).leading_zeros()) as usize {
        return Err("invalid image mip count".into());
    }
    if compressed && volume {
        return Err("unsupported BC volume texture".into());
    }
    let layout = if volume && sw == 9 {
        if !bytes.is_power_of_two() {
            return Err("unsupported thick 3D texel format".into());
        }
        tiling::standard_volume(bytes.trailing_zeros(), width, height)
            .ok_or("unsupported thick 3D layout")?
    } else if compressed {
        let mut layout = tiling::layout(sw, bytes.trailing_zeros(), width.div_ceil(4), height.div_ceil(4), max_mip as u32 + 1)
            .ok_or("compressed image layout")?;
        for (level, mip) in layout.mips.iter_mut().enumerate() {
            mip.width = (width >> level).max(1).div_ceil(4);
            mip.height = (height >> level).max(1).div_ceil(4);
        }
        layout
    } else if bytes == 12 && sw == 0 {
        tiling::linear_96(width, height, max_mip as u32 + 1)
    } else if bytes == 12 {
        return Err(format!(
            "unsupported RGB32 gfx10 swizzle {} ({sw})",
            tiling::swizzle_name(sw)
        ));
    } else {
        tiling::layout(
            sw,
            bytes.trailing_zeros(),
            width,
            height,
            max_mip as u32 + 1,
        )
        .ok_or_else(|| {
            format!(
                "unsupported gfx10 swizzle {} ({sw})",
                tiling::swizzle_name(sw)
            )
        })?
    };
    let address = (u64::from(t[0]) << 8) | (u64::from(t[1] & 255) << 40);
    let size = layout
        .slice_size
        .checked_mul(u64::from(layout.padded_slices(base_slice + slices)))
        .ok_or("image size overflow")?;
    Ok(ImageView {
        id, format, class, bytes, compressed, width, height, first, levels, sw, volume, cube, array, base_slice, texture_type, slices, layout, address, size,
    })
}

fn sampler_descriptor(s: [u32; 4], point_taps: bool) -> Retained<MTLSamplerDescriptor> {
    // Address and spatial filter interpretation matches the Vulkan sampler.
    // Shader MSL chooses LOD, blends mip levels and performs comparison taps.
    let address = |axis: u32| match (s[0] >> (axis * 3)) & 7u32 {
        0 => MTLSamplerAddressMode::Repeat,
        1 => MTLSamplerAddressMode::MirrorRepeat,
        2 => MTLSamplerAddressMode::ClampToEdge,
        4 | 6 => MTLSamplerAddressMode::ClampToBorderColor,
        _ => MTLSamplerAddressMode::MirrorClampToEdge,
    };
    let desc = MTLSamplerDescriptor::new();
    desc.setSAddressMode(address(0));
    desc.setTAddressMode(address(1));
    desc.setRAddressMode(address(2));
    desc.setBorderColor(match s[3] >> 30 {
        1 => MTLSamplerBorderColor::OpaqueBlack,
        2 => MTLSamplerBorderColor::OpaqueWhite,
        _ => MTLSamplerBorderColor::TransparentBlack,
    });
    desc.setMipFilter(MTLSamplerMipFilter::Nearest);
    desc.setNormalizedCoordinates(true);
    desc.setSupportArgumentBuffers(true);
    let anisotropy = ((s[0] >> 9) & 7).min(4);
    if !point_taps && (s[2] >> 22) & 3 >= 2 {
        desc.setMaxAnisotropy(1 << anisotropy);
    }
    desc
}

pub(super) fn make_samplers(
    device: &Device,
    s: [u32; 4],
    point_taps: bool,
) -> Result<[Sampler; 2], String> {
    let desc = sampler_descriptor(s, point_taps);
    let create = |shift: u32| -> Result<Sampler, String> {
        let filter = if !point_taps && (s[2] >> shift) & 1 != 0 {
            MTLSamplerMinMagFilter::Linear
        } else {
            MTLSamplerMinMagFilter::Nearest
        };
        desc.setMagFilter(filter);
        desc.setMinFilter(filter);
        device.newSamplerStateWithDescriptor(&desc).ok_or("sampler allocation".into())
    };
    Ok([create(20)?, create(22)?])
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ImageAccess {
    Linear,
    Device,
    Host,
}

/// Only SGPR and inline descriptors can be resolved while preceding GPU work is in flight.
pub(super) fn direct_bindings(bindings: &[shader_msl::ImageBinding]) -> bool {
    let direct = |words: &[Prov]| words.iter().all(|p| matches!(p, Prov::User(_) | Prov::Const(_)));
    bindings.iter().all(|binding| {
        binding.table.is_none()
            && direct(&binding.texture)
            && binding.sampler.as_deref().is_none_or(direct)
    })
}

impl Cache {
    pub(super) fn next_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        self.uploaded.retain(|_, fence| fence.event.signaledValue() < fence.value);
    }

    pub(super) fn attachment_load(
        &mut self, span: &mut Span, regions: &Regions, texture: &Texture,
        range: &Range<u64>, level: usize, slice: usize,
    ) -> Option<Arc<Resident>> {
        let bytes = range.end - range.start;
        let (base, region) = regions.find(range.start, bytes)?;
        let backing = ((range.start - base) as usize, &region.buffer);
        span.clear_completed_writes();
        let borrowed = span.cp_writes.iter().any(|write| overlaps(write, range));
        let plane = level * texture.arrayLength() + slice;
        let id = (resource_id(texture), Some(plane));
        self.resident_read(regions.image_write_watch, id, range.start,
            [(range.start, bytes as usize, Some(backing))], borrowed)
    }

    pub(super) fn attachment_loaded(&mut self, span: &mut Span, texture: &Texture, entry: &Resident) {
        self.uploaded.insert(resource_id(texture), span.mark_image_write());
        entry.encoded.store(true, Ordering::Relaxed);
        *span.counts.lock().unwrap().image_copies.entry("upload: attachment load").or_default() += 1;
    }

    pub(super) fn encode_uploads(&mut self, span: &mut Span, bound: &Bound) {
        if !bound.needs_upload() {
            return;
        }
        span.end_encoding();
        span.gpu_detile_uploads += bound.blit(span.command_buffer(GpuPurpose::Upload), false);
        let fence = span.mark_image_write();
        for texture in bound.copies.iter().map(|copy| &copy.texture)
            .chain(bound.gpu_uploads.iter().map(|copy| &copy.texture))
            .chain(bound.sparse_uploads.iter().flat_map(|uploads| uploads.iter().map(|upload| &upload.texture)))
        {
            self.uploaded.insert(resource_id(texture), fence.clone());
        }
        bound.count_uploads(&mut span.counts.lock().unwrap());
    }

    fn upload_dependency(&self, id: u64) -> Option<&ImageFence> {
        self.uploaded.get(&id).filter(|fence| fence.event.signaledValue() < fence.value)
    }

    pub(super) fn wait_for_upload(&self, span: &mut Span, texture: &Texture) -> Result<(), String> {
        if let Some(fence) = self.upload_dependency(resource_id(texture)) {
            span.wait_for_image(fence)?;
        }
        Ok(())
    }

    pub(super) fn prepare_buffers(&mut self, span: &mut Span, accesses: &[BufferAccess]) -> Result<(), String> {
        for access in accesses {
            let cause = if access.read { GiveBack::BufferRead } else if access.written {
                GiveBack::BufferWrite
            } else {
                continue;
            };
            self.give_back(span, &access.range, cause)?;
        }
        Ok(())
    }

    pub(super) fn buffer_writes(&mut self, span: &mut Span, accesses: &[BufferAccess]) {
        for access in accesses.iter().filter(|access| access.written) {
            span.cp_write(access.range.clone());
            self.guest_write(&access.range);
        }
    }

    pub(super) fn own(
        &mut self, key: SurfaceKey, range: Range<u64>, texture: Texture,
        cpu: Option<CopyImage>, gpu: Option<Arc<GpuUpload>>, ready: Option<ImageFence>,
    ) {
        if cpu.is_none() && gpu.is_none() {
            return;
        }
        self.longest_owned_range = self.longest_owned_range.max(range.end - key.address);
        self.write_generation += 1;
        let image = self.owned.entry(key.address).or_default().entry(key)
            .or_insert_with(|| OwnedImage { texture, planes: Vec::new(), ready: None, written_at: 0 });
        image.ready = ready;
        image.written_at = self.write_generation;
        if let Some(plane) = image.planes.iter_mut().find(|plane| {
            plane.range == range && plane.cpu.as_ref().and_then(|copy| copy.attachment_plane.map(|p| p.level))
                == cpu.as_ref().and_then(|copy| copy.attachment_plane.map(|p| p.level))
                && plane.gpu.as_ref().map(|copy| (copy.planes[0].level, copy.planes[0].slice))
                    == gpu.as_ref().map(|copy| (copy.planes[0].level, copy.planes[0].slice))
        }) {
            *plane = OwnedPlane { range, cpu, gpu };
        } else {
            image.planes.push(OwnedPlane { range, cpu, gpu });
        }
    }

    fn owned_view(&mut self, key: SurfaceKey, view: &ImageView, parts: &[ImagePart], written: bool) -> Option<(Texture, Option<ImageFence>, Option<SurfaceKey>)> {
        let images = self.owned.get(&key.address)?;
        let (source, image) = images.iter().filter(|(source, image)| {
            source.covers(key)
                && (!written || image.texture.usage().contains(MTLTextureUsage::ShaderWrite))
                && parts.iter().enumerate().all(|(index, part)| {
                    let level = view.first + index / view.slices as usize;
                    let slice = view.base_slice + index as u32 % view.slices;
                    image.planes.iter().any(|plane| plane.range.start <= part.bytes.start
                        && plane.range.end >= part.bytes.end && plane.contains_subresource(**source, level, slice))
                })
        }).max_by_key(|(source, image)| (source.format == key.format, image.written_at))?;
        let texture = &image.texture;
        let written_owner = written.then_some(*source);
        let first = view.first - source.first_level;
        let first_slice = view.base_slice - source.first_slice;
        if texture.pixelFormat() == key.format && texture.textureType() == key.texture_type
            && first == 0 && first_slice == 0 && texture.mipmapLevelCount() == view.levels
            && (view.volume || texture.arrayLength() == view.slices as usize)
        {
            return Some((texture.clone(), image.ready.clone(), written_owner));
        }
        let alias = (resource_id(texture), key.format, key.texture_type, first,
            view.levels, first_slice, view.slices);
        if let Some(texture) = self.aliases.get(&alias) {
            return Some((texture.clone(), image.ready.clone(), written_owner));
        }
        if !view_formats(texture.pixelFormat(), key.format) || view.volume {
            return None;
        }
        let result = unsafe {
            texture.newTextureViewWithPixelFormat_textureType_levels_slices(
                key.format, key.texture_type, objc2_foundation::NSRange::new(first, view.levels),
                objc2_foundation::NSRange::new(first_slice as usize, view.slices as usize),
            )
        }?;
        self.aliases.insert(alias, result.clone());
        Some((result, image.ready.clone(), written_owner))
    }

    fn depth_view(
        &mut self, span: Option<&mut Span>, device: &Device, key: SurfaceKey,
        view: &ImageView, access: ImageAccess,
    ) -> Result<Option<(Texture, Option<ImageFence>, Option<SurfaceKey>)>, String> {
        use MTLPixelFormat as F;
        let source_format = match key.format {
            F::R32Float => F::Depth32Float,
            F::R16Unorm => F::Depth16Unorm,
            _ => return Ok(None),
        };
        // A depth image and its color alias have the same sample footprint.
        // The formats use different Metal aspects, so copy in queue order.
        if view.texture_type != MTLTextureType::Type2D || view.levels != 1 || view.first != 0 {
            return Ok(None);
        }
        let Some(surfaces) = self.owned.get(&key.address) else { return Ok(None) };
        let Some(image) = surfaces.iter().filter(|(source, image)| {
            source.format == source_format && source.generation == key.generation
                && (source.width, source.height) == (key.width, key.height)
                && source.texture_type == key.texture_type
                && image.planes.iter().any(|plane| {
                    plane.cpu.as_ref().is_some_and(|copy| copy.first == 0)
                        || plane.gpu.as_ref().is_some_and(|copy| copy.planes.iter().any(|plane| plane.level == 0))
                })
        }).map(|(_, image)| image).max_by_key(|image| image.written_at) else { return Ok(None) };
        if surfaces.get(&key).is_some_and(|color| color.written_at > image.written_at) {
            return Ok(None);
        }
        let version = image.written_at;
        if let Some((_, texture, ready)) = self.depth_views.get(&key).filter(|(stamp, _, _)| *stamp == version) {
            return Ok(Some((texture.clone(), Some(ready.clone()), None)));
        }
        let Some(span) = span.filter(|_| access != ImageAccess::Linear) else { return Ok(None) };
        if let Some(ready) = &image.ready {
            span.wait_for_image(ready)?;
        }
        span.end_encoding();
        let row = (view.width as usize * view.bytes).next_multiple_of(256);
        let bytes = row * view.height as usize;
        let scratch = device.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModePrivate)
            .ok_or("depth alias buffer")?;
        let desc = view.descriptor();
        desc.setStorageMode(MTLStorageMode::Private);
        let texture = device.newTextureWithDescriptor(&desc).ok_or("depth alias texture")?;
        let blit = span.command_buffer(GpuPurpose::ImageAlias).blitCommandEncoder().ok_or("depth alias encoder")?;
        let origin = MTLOrigin { x: 0, y: 0, z: 0 };
        let extent = size([view.width, view.height, 1]);
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &image.texture, 0, 0, origin, extent, &scratch, 0, row, bytes,
            );
            blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                &scratch, 0, row, bytes, extent, &texture, 0, 0, origin,
            );
        }
        blit.endEncoding();
        let ready = span.mark_image_write();
        if self.depth_views.len() >= 128 { self.depth_views.clear(); }
        self.depth_views.insert(key, (version, texture.clone(), ready.clone()));
        *span.counts.lock().unwrap().image_copies.entry("alias: depth view").or_default() += 1;
        Ok(Some((texture, Some(ready), None)))
    }

    pub(super) fn overlaps_owned(&self, range: &Range<u64>) -> bool {
        self.owned.range(range.start.saturating_sub(self.longest_owned_range)..range.end).any(|(_, images)| images.values().any(|image| {
            image.planes.iter().any(|plane| overlaps(&plane.range, range))
        }))
    }

    pub(super) fn give_back(&mut self, span: &mut Span, range: &Range<u64>, cause: GiveBack) -> Result<(), String> {
        if !self.overlaps_owned(range) {
            return Ok(());
        }
        span.end_pass()?;
        span.end_encoding();
        let mut cpu = Vec::new();
        let mut gpu = Vec::new();
        let mut invalidate = Vec::new();
        let mut dependencies = Vec::new();
        self.owned.retain(|_, images| {
            images.retain(|_, image| {
                image.planes.retain(|plane| {
                    if !overlaps(&plane.range, range) {
                        return true;
                    }
                    if !matches!(cause, GiveBack::BufferOverwrite)
                        || range.start > plane.range.start || range.end < plane.range.end
                    {
                        cpu.extend(plane.cpu.clone());
                        gpu.extend(plane.gpu.clone());
                        dependencies.extend(image.ready.clone());
                    }
                    invalidate.push(plane.range.clone());
                    false
                });
                !image.planes.is_empty()
            });
            !images.is_empty()
        });
        self.aliases.clear();
        for dependency in dependencies {
            span.wait_for_image(&dependency)?;
        }
        if !cpu.is_empty() || !gpu.is_empty() {
            blit_staged(span.command_buffer(GpuPurpose::Writeback), &cpu, &gpu, &[], true);
        }
        if !cpu.is_empty() {
            span.finish_buffer(cause.label())?;
            for mut copy in cpu.iter().cloned() {
                copy.transfer(true);
            }
        }
        for range in invalidate {
            if cpu.is_empty() && !gpu.is_empty() {
                span.cp_write(range.clone());
            }
            self.invalidate(&range);
        }
        *span.counts.lock().unwrap().image_copies.entry(cause.label()).or_default() += (cpu.len() + gpu.len()) as u64;
        Ok(())
    }

    pub(super) fn display_image(
        &self, address: u64, generation: u64, width: u32, height: u32, swizzle: u32,
    ) -> Option<(Texture, Option<ImageFence>, bool)> {
        use MTLPixelFormat as F;
        let (key, image) = self.owned.get(&address)?.iter().filter(|(key, image)| {
            key.generation == generation && (key.width, key.height) == (width, height)
                && matches!(key.format, F::RGBA8Unorm | F::RGBA8Unorm_sRGB | F::BGRA8Unorm | F::BGRA8Unorm_sRGB | F::RGB10A2Unorm)
                && key.texture_type == MTLTextureType::Type2D && key.first_level == 0 && image.planes.iter().any(|plane| {
                    plane.cpu.as_ref().is_some_and(|copy| copy.first == 0)
                        || plane.gpu.as_ref().is_some_and(|copy| copy.planes.iter().any(|plane| plane.level == 0))
                })
        }).max_by_key(|(key, image)| (key.swizzle == swizzle, image.written_at))?;
        let texture = match key.format {
            F::RGBA8Unorm_sRGB => image.texture.newTextureViewWithPixelFormat(F::RGBA8Unorm)?,
            F::BGRA8Unorm_sRGB => image.texture.newTextureViewWithPixelFormat(F::BGRA8Unorm)?,
            _ => image.texture.clone(),
        };
        let native_bgra = texture.pixelFormat() == F::BGRA8Unorm;
        Some((texture, image.ready.clone(), native_bgra))
    }

    pub(super) fn render_texture(&self, key: SurfaceKey) -> Option<Texture> {
        let image = self.textures.get(&key)?;
        image.texture.usage().contains(MTLTextureUsage::RenderTarget).then(|| image.texture.clone())
    }

    pub(super) fn owned_attachment(
        &self, key: SurfaceKey, range: &Range<u64>, level: usize, slice: usize,
    ) -> Option<(Texture, Option<CopyImage>, Option<Arc<GpuUpload>>, Option<ImageFence>)> {
        let image = self.owned.get(&key.address)?.get(&key)?;
        let plane = image.planes.iter().find(|plane| {
            plane.range == *range && (plane.cpu.as_ref().and_then(|copy| copy.attachment_plane)
                .is_some_and(|p| (p.level, p.slice) == (level, slice))
                || plane.gpu.as_ref().is_some_and(|copy| {
                    copy.planes.len() == 1 && (copy.planes[0].level, copy.planes[0].slice) == (level, slice)
                }))
        })?;
        Some((image.texture.clone(), plane.cpu.clone(), plane.gpu.clone(), image.ready.clone()))
    }

    pub(super) fn guest_write(&mut self, range: &Range<u64>) {
        self.invalidate(range);
        self.pending_attachment_clears.retain(|clear| !overlaps(&clear.range, range));
        self.depth_views.retain(|key, _| !range.contains(&key.address));
        if !self.overlaps_owned(range) { return; }
        self.owned.retain(|_, images| {
            images.retain(|_, image| {
                image.planes.retain(|plane| !overlaps(&plane.range, range));
                !image.planes.is_empty()
            });
            !images.is_empty()
        });
    }

    pub(super) fn metadata_clears(&mut self, regions: &Regions) {
        let mut clears = regions.image_clears.borrow_mut();
        for clear in clears.iter() {
            self.guest_write(&clear.range);
        }
        if self.pending_attachment_clears.len() + clears.len() > 4096 {
            self.pending_attachment_clears.clear();
        }
        self.pending_attachment_clears.append(&mut clears);
    }

    pub(super) fn take_attachment_clear(&mut self, address: u64, range: &Range<u64>, level: usize, slice: u32) -> Option<[u8; 16]> {
        let index = self.pending_attachment_clears.iter().position(|clear| {
            clear.address == address && clear.range == *range && clear.level == level && clear.slice == slice
        })?;
        Some(self.pending_attachment_clears.swap_remove(index).texel)
    }

    pub(super) fn forget_mapping(&mut self, range: &Range<u64>) {
        self.guest_write(range);
        let mut evicted = std::collections::HashSet::new();
        self.textures.retain(|_, image| {
            let keep = !overlaps(&image.range, range);
            if !keep { evicted.insert(resource_id(&image.texture)); }
            keep
        });
        self.sparse_reads.retain(|_, image| {
            let keep = image.sources.iter().flatten().all(|source| !range.contains(&source.0));
            if !keep { evicted.insert(resource_id(&image.texture)); }
            keep
        });
        self.fragmented.retain(|_, image| {
            let keep = image.spans.iter().all(|&(start, end, _, _)| !overlaps(&(start..end), range));
            if !keep { evicted.insert(resource_id(&image.upload.texture)); }
            keep
        });
        self.transfers.retain(|(id, _), transfer| {
            if evicted.contains(id) {
                self.transfer_bytes -= transfer.scratch_bytes();
                false
            } else {
                true
            }
        });
        self.aliases.retain(|(id, ..), _| !evicted.contains(id));
    }

    pub fn invalidate(&mut self, range: &Range<u64>) {
        self.descriptor_tables.invalidate(range);
        let earliest = range.start.saturating_sub(self.longest_resident_range);
        let dirty: Vec<_> = self.resident_by_address.range(earliest..range.end)
            .flat_map(|(_, ids)| ids.iter().copied())
            .filter(|id| overlaps(&self.resident[id].range, range))
            .collect();
        for id in dirty {
            self.remove_residency(id);
        }
    }

    fn remove_residency(&mut self, id: (u64, Option<usize>)) {
        if let Some(entry) = self.resident.remove(&id)
            && let Some(ids) = self.resident_by_address.get_mut(&entry.range.start)
        {
            ids.retain(|&other| other != id);
            if ids.is_empty() { self.resident_by_address.remove(&entry.range.start); }
        }
    }

    fn remove_texture_residency(&mut self, texture: u64) {
        let ids: Vec<_> = self.resident.keys().copied().filter(|&(id, _)| id == texture).collect();
        for id in ids {
            self.remove_residency(id);
        }
    }

    /// Check the watch generation or one slice of the page hashes for each
    /// selected plane. A changed plane is uploaded as a unit.
    fn resident_read<'a>(
        &mut self,
        watch: Option<ImageWriteWatch>,
        id: (u64, Option<usize>),
        address: u64,
        sources: impl IntoIterator<Item = (u64, usize, Option<(usize, &'a Buffer)>)>,
        borrowed: bool,
    ) -> Option<Arc<Resident>> {
        static DEBUG_HASH: OnceLock<bool> = OnceLock::new();
        let debug = *DEBUG_HASH.get_or_init(|| std::env::var_os("DS_METAL_CHECK_WRITE_WATCH").is_some());
        let started = debug.then(Instant::now);
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        let old = self.resident.get(&id);
        // A queued GPU fill cannot supply a CPU hash at record time.
        // Watching that borrowed range lets it keep its ordered upload
        // through retirement until an actual CPU store is reported.
        let was_borrowed = old.is_some_and(|entry| entry.borrowed);
        let watch = watch.filter(|watch| watch.texture_refresh || debug || borrowed || was_borrowed);
        if watch.is_none() && !borrowed && old.is_some_and(|entry| !entry.hashes.is_empty()
            && entry.checked_frame.load(Ordering::Relaxed) == self.frame && entry.encoded.load(Ordering::Relaxed))
        {
            self.residency_hits += 1;
            return None;
        }
        if borrowed && old.is_some_and(|entry| entry.borrowed
            && entry.encoded.load(Ordering::Relaxed) && watch.is_none())
        {
            self.residency_hits += 1;
            return None;
        }
        let rearm_after = old.map_or(0, |entry| entry.rearm_after);
        let sources: Vec<_> = sources.into_iter().collect();
        let hash_bytes = std::cell::Cell::new(0);
        let sample = |index: usize, (buffer, offset, len): (&Buffer, usize, usize)| {
            hash_bytes.set(hash_bytes.get() + len as u64);
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            let data = unsafe { std::slice::from_raw_parts(buffer.contents().cast::<u8>().as_ptr().add(offset), len) };
            data.hash(&mut hash);
            (index, hash.finish())
        };
        let mut pages = Vec::new();
        let mut hashes = Vec::new();
        let watch = watch.filter(|_| debug || rearm_after == 0);
        let epoch = watch.map(|watch| (watch.epoch)());
        let mut newest = epoch.map(|_| 0);
        let mut watched_range: Option<Range<u64>> = None;
        let stamp = |newest: &mut Option<u64>, range: Range<u64>| {
            if let (Some(previous), Some(watch)) = (*newest, watch) {
                *newest = (watch.stamp)(range.start, range.end - range.start)
                    .map(|epoch| previous.max(epoch));
            }
        };
        let mut end = address;
        for (start, size, source) in sources {
            if let Some((offset, buffer)) = source {
                if newest.is_some() {
                    let next = start..start + size as u64;
                    if let Some(pending) = &mut watched_range
                        && pending.start <= next.end && next.start <= pending.end
                    {
                        pending.start = pending.start.min(next.start);
                        pending.end = pending.end.max(next.end);
                    } else if let Some(pending) = watched_range.replace(next) {
                        stamp(&mut newest, pending);
                    }
                }
                if !borrowed {
                    pages.extend((0..size).step_by(4096).map(|page| (buffer, offset + page, (size - page).min(256))));
                }
                if debug {
                    let data = unsafe {
                        std::slice::from_raw_parts(buffer.contents().cast::<u8>().as_ptr().add(offset), size)
                    };
                    data.hash(&mut hash);
                    self.residency_hash_bytes += size as u64;
                }
            }
            end = end.max(start + size as u64);
        }
        if let Some(pending) = watched_range {
            stamp(&mut newest, pending);
        }
        let leaving_borrow = was_borrowed && !borrowed
            && !debug && !watch.is_some_and(|watch| watch.texture_refresh);
        let unchanged_borrow = leaving_borrow && old.is_some_and(|entry| {
            entry.encoded.load(Ordering::Relaxed)
                && entry.epoch.zip(newest).is_some_and(|(epoch, newest)| newest <= epoch)
        });
        if unchanged_borrow {
            self.residency_hits += 1;
            return None;
        }
        if (newest.is_none() || leaving_borrow) && !borrowed && !pages.is_empty() {
            let started = Instant::now();
            if let Some(old) = old.filter(|old| old.hashes.len() == pages.len()
                && old.encoded.load(Ordering::Relaxed))
            {
                let frame = old.checked_frame.swap(self.frame, Ordering::Relaxed);
                let start = (self.frame as usize) % 8;
                let unchanged = frame == self.frame || pages.iter().copied().enumerate()
                    .skip(if pages.len() < 8 { 0 } else { start }).step_by(if pages.len() < 8 { 1 } else { 8 })
                    .map(|(index, page)| sample(index, page)).all(|(index, hash)| hash == old.hashes[index]);
                if unchanged {
                    self.residency_hits += 1;
                    self.residency_hash_bytes += hash_bytes.get();
                    self.residency_hash_ns += started.elapsed().as_nanos() as u64;
                    return None;
                }
            }
            hashes = pages.iter().copied().enumerate().map(|(index, page)| sample(index, page).1).collect();
            self.residency_hash_bytes += hash_bytes.get();
            self.residency_hash_ns += started.elapsed().as_nanos() as u64;
        }
        let debug_fingerprint = started.map(|started| {
            self.residency_hash_ns += started.elapsed().as_nanos() as u64;
            hash.finish()
        });
        if let Some(old) = old.filter(|old| {
            old.epoch.zip(newest).is_some_and(|(epoch, newest)| newest <= epoch)
                && old.encoded.load(Ordering::Relaxed)
        }) {
            if old.debug_fingerprint == debug_fingerprint {
                old.consecutive_changes.store(0, Ordering::Relaxed);
                self.residency_hits += 1;
                return None;
            }
            eprintln!("Metal texture {address:#x} changed without a write-watch generation change");
        }
        // Frequently rewritten textures need a new upload anyway. Leave
        // their pages writable for a few uses, then test for reuse again.
        let changed = old.filter(|entry| {
            entry.encoded.load(Ordering::Relaxed)
                && entry.epoch.zip(newest).is_some_and(|(old, newest)| newest > old)
        }).map_or(0, |entry| entry.consecutive_changes.load(Ordering::Relaxed).saturating_add(1));
        let rearm_after = if !debug && changed >= 2 { 8 } else { rearm_after.saturating_sub(1) };
        let new = Arc::new(Resident {
            range: address..end,
            // Take the cutoff before visiting the first page. A store that
            // races a multi-page snapshot must remain visible to the next one.
            epoch: newest.and(epoch),
            debug_fingerprint,
            consecutive_changes: AtomicU8::new(changed),
            rearm_after,
            encoded: AtomicBool::new(false),
            hashes,
            borrowed,
            checked_frame: AtomicU64::new(self.frame),
            cause: if borrowed { "upload: ordered buffer write" }
                else if old.is_some_and(|entry| entry.borrowed) { "upload: borrowed refresh" }
                else if old.is_some() { "upload: guest refresh" } else { "upload: first use" },
        });
        self.remove_residency(id);
        self.longest_resident_range = self.longest_resident_range.max(new.range.end - new.range.start);
        self.resident_by_address.entry(new.range.start).or_default().push(id);
        self.resident.insert(id, new.clone());
        self.residency_refills += 1;
        Some(new)
    }

    /// Resolve tiled offsets through the mapped pieces of the selected planes.
    /// The layout shader reads zero and discards writes at unmapped texels.
    fn fragmented_image(
        &mut self,
        device: &Device,
        regions: &Regions,
        key: ([u32; 8], u32, bool, bool),
        view: &ImageView,
        parts: &[ImagePart],
    ) -> Option<Arc<GpuUpload>> {
        let start = parts.iter().map(|part| part.bytes.start).min()?;
        let end = parts.iter().map(|part| part.bytes.end).max()?;
        let extent = end - start;
        if extent > 64 * 1024 * 1024 {
            return None;
        }
        let mut spans = Vec::new();
        for part in parts {
            let lo = part.bytes.start;
            let hi = part.bytes.end;
            let first = regions.entries.range(..=lo).next_back().map_or(lo, |(&base, _)| base);
            for (&base, region) in regions.entries.range(first..hi) {
                let from = lo.max(base);
                let to = hi.min(base + region.size);
                if from < to {
                    spans.push((from, to, base, region.generation));
                }
            }
        }
        spans.sort_unstable();
        let mut merged: Vec<(u64, u64, u64, u64)> = Vec::new();
        for (lo, hi, base, generation) in spans {
            if let Some(previous) = merged.last_mut()
                && previous.2 == base && lo <= previous.1
            {
                previous.1 = previous.1.max(hi);
            } else {
                merged.push((lo, hi, base, generation));
            }
        }
        let spans = merged;
        if spans.is_empty() {
            return None;
        }
        if let Some(entry) = self.fragmented.get(&key).filter(|entry| entry.spans == spans) {
            return Some(entry.upload.clone());
        }
        let pipeline = layout_pipeline(device, &self.detile_pipeline)?;
        let desc = view.descriptor();
        desc.setStorageMode(MTLStorageMode::Private);
        desc.setUsage(desc.usage() | MTLTextureUsage::PixelFormatView);
        let texture = device.newTextureWithDescriptor(&desc)?;
        let mut geometry = TransferGeometry::default();
        for level in 0..view.levels {
            let mip_index = view.first + level;
            let mip = &view.layout.mips[mip_index];
            let (width, height) = if view.compressed {
                ((view.width >> mip_index).max(1), (view.height >> mip_index).max(1))
            } else {
                (mip.width, mip.height)
            };
            for slice in 0..view.slices {
                geometry.push(
                    view.layout.plane_offsets(mip_index, view.base_slice + slice)
                        .upload_table(start - view.address),
                    [mip.width, mip.height, view.bytes as u32],
                    size([width, height, 1]), level, slice as usize, view.volume,
                );
            }
        }
        let mut words = Vec::new();
        let buffers: Vec<_> = spans.iter().map(|&(from, to, base, _)| {
            let buffer = &regions.entries[&base].buffer;
            words.extend([from - start, to - start, buffer.gpuAddress() + from - base]);
            buffer.clone()
        }).collect();
        let table = unsafe {
            device.newBufferWithBytes_length_options(
                NonNull::new(words.as_mut_ptr().cast()).unwrap(),
                std::mem::size_of_val(words.as_slice()),
                MTLResourceOptions::StorageModeShared,
            )
        }?;
        let mut upload = GpuUpload::new(
            device, pipeline, buffers[0].clone(), 0, texture, geometry, key.3,
        )?;
        Arc::get_mut(&mut upload).unwrap().backing = Some(FragmentedBacking { table, buffers });
        let bytes = upload.scratch_bytes();
        if bytes <= 64 * 1024 * 1024 {
            let cached: usize = self.fragmented.values().map(|entry| entry.upload.scratch_bytes()).sum();
            if cached + bytes > 64 * 1024 * 1024 {
                self.fragmented.clear();
            }
            self.fragmented.insert(key, FragmentedImage { spans, upload: upload.clone() });
        }
        Some(upload)
    }

    /// Streamed textures may have only a subset of their (mip, slice) planes
    /// mapped. Match the Vulkan upload path's zero-filled missing planes.
    fn sparse_read(
        &mut self,
        device: &Device,
        regions: &Regions,
        key: ([u32; 8], u32, bool),
        view: &ImageView,
        parts: &[ImagePart],
    ) -> Result<(Texture, Arc<[SparseUpload]>), String> {
        let sources: Vec<_> = parts.iter().map(|part| {
            regions.find(part.bytes.start, part.bytes.end - part.bytes.start)
        }).collect();
        let identity: Vec<_> = sources.iter().map(|source| source.map(|(base, region)| {
            (base, region.generation, region.buffer.gpuAddress())
        })).collect();
        if let Some(current) = self.sparse_reads.get(&key).filter(|entry| entry.sources == identity) {
            return Ok((current.texture.clone(), current.uploads.clone()));
        }
        if let Some(old) = self.sparse_reads.get(&key) {
            let id = resource_id(&old.texture);
            self.remove_texture_residency(id);
        }
        let desc = view.descriptor();
        desc.setUsage(MTLTextureUsage::ShaderRead);
        let texture = device.newTextureWithDescriptor(&desc).ok_or("sparse image allocation")?;
        let mut staged = Vec::new();
        // The residency signature owns a fresh texture. Zero its missing
        // planes once, and refresh resident data on the device at every use.
        let mut zeroes = Vec::new();
        let slices = view.slices as usize;
        for (level, (parts, sources)) in parts.chunks_exact(slices).zip(sources.chunks_exact(slices)).enumerate() {
            let mip_index = view.first + level;
            let mip = &view.layout.mips[mip_index];
            let (width, height) = if view.compressed {
                ((view.width >> mip_index).max(1), (view.height >> mip_index).max(1))
            } else {
                (mip.width, mip.height)
            };
            let texture_size = size([width, height, 1]);
            let mut resident = Vec::new();
            for (slice, (part, source)) in parts.iter().zip(sources).enumerate() {
                if let Some((base, region)) = *source {
                    resident.push((slice, region, (part.bytes.start - base) as usize));
                    continue;
                }
                let row = mip.width as usize * view.bytes;
                let bytes = row * mip.height as usize;
                zeroes.resize(bytes, 0u8);
                unsafe {
                    texture.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                        MTLRegion {
                            origin: MTLOrigin { x: 0, y: 0, z: 0 },
                            size: texture_size,
                        },
                        level, slice, NonNull::new(zeroes.as_mut_ptr().cast()).unwrap(), row, bytes,
                    );
                }
            }
            if let Some(&(slice, _, _)) = resident.first() {
                let offsets = view.layout.plane_offsets(mip_index, view.base_slice + slice as u32)
                    .upload_table(parts[slice].bytes.start - view.address);
                let pipeline = sparse_pipeline(device, &self.sparse_pipeline)
                    .ok_or("sparse image layout pipeline")?;
                let upload = SparseUpload::new(
                    device, pipeline, texture.clone(), resident, offsets,
                    [mip.width, mip.height, view.bytes as u32], texture_size, level,
                ).ok_or("sparse image transfer allocation")?;
                staged.push(upload);
            }
        }
        let uploads: Arc<[_]> = staged.into();
        self.sparse_reads.insert(key, SparseRead {
            texture: texture.clone(), sources: identity, uploads: uploads.clone(),
        });
        Ok((texture, uploads))
    }

    #[cfg(test)]
    pub fn prepare(
        &mut self,
        device: &Device,
        bindings: &[shader_msl::ImageBinding],
        regions: &Regions,
        user: &[u32],
        code_base: u64,
    ) -> Result<Option<Bound>, String> {
        self.prepare_impl(device, bindings, regions, user, code_base, ImageAccess::Host, None, &[])
    }

    pub(super) fn prepare_ordered(
        &mut self, span: &mut Span, device: &Device, bindings: &[shader_msl::ImageBinding],
        regions: &Regions, user: &[u32], code_base: u64, feedback: &[Range<u64>],
    ) -> Result<Option<Bound>, String> {
        self.prepare_impl(device, bindings, regions, user, code_base, ImageAccess::Host, Some(span), feedback)
    }

    /// Try a descriptor set that needs no CPU image transfers. A nonempty set
    /// returning None needs a pass boundary and the normal prepare path.
    pub fn prepare_linear(
        &mut self,
        device: &Device,
        bindings: &[shader_msl::ImageBinding],
        regions: &Regions,
        user: &[u32],
        code_base: u64,
        span: Option<&mut Span>,
        feedback: &[Range<u64>],
    ) -> Result<Option<Bound>, String> {
        self.prepare_impl(device, bindings, regions, user, code_base, ImageAccess::Linear, span, feedback)
    }

    pub fn prepare_device(
        &mut self,
        span: &mut Span,
        device: &Device,
        bindings: &[shader_msl::ImageBinding],
        regions: &Regions,
        user: &[u32],
        code_base: u64,
    ) -> Result<Option<Bound>, String> {
        if !direct_bindings(bindings) {
            return Ok(None);
        }
        self.prepare_impl(device, bindings, regions, user, code_base, ImageAccess::Device, Some(span), &[])
    }

    fn bind_descriptor_words(
        &mut self,
        device: &Device,
        entries: &Arc<[[u32; 8]]>,
        ids: &mut [u64],
        index: usize,
        descriptors: &mut Vec<Buffer>,
    ) -> Result<(), String> {
        let buffer = if let Some(buffer) = self.descriptor_buffers.get(entries) {
            buffer.clone()
        } else {
            let mut words = vec![entries.len() as u32];
            for t in entries.iter() {
                words.extend(t);
            }
            let buffer = unsafe {
                device.newBufferWithBytes_length_options(
                    NonNull::new(words.as_mut_ptr().cast()).unwrap(),
                    words.len() * 4,
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .ok_or("image descriptor metadata buffer")?;
            // Drop argument buffers containing indirect addresses before
            // releasing their metadata buffers.
            if self.descriptor_buffers.len() >= 512 {
                self.argument_tables.clear();
                self.descriptor_buffers.clear();
            }
            self.descriptor_buffers.insert(entries.clone(), buffer.clone());
            buffer
        };
        ids[index] = buffer.gpuAddress();
        descriptors.push(buffer);
        Ok(())
    }

    fn prepare_impl(
        &mut self,
        device: &Device,
        bindings: &[shader_msl::ImageBinding],
        regions: &Regions,
        user: &[u32],
        code_base: u64,
        access: ImageAccess,
        mut span: Option<&mut Span>,
        feedback: &[Range<u64>],
    ) -> Result<Option<Bound>, String> {
        if bindings.is_empty() {
            return Ok(None);
        }
        let mut ids = vec![0u64; bindings.iter().map(|b| b.argument_slots()).sum()];
        let mut descriptors = Vec::new();
        let mut id_base = 0;
        let mut textures: Vec<(Texture, bool)> = Vec::new();
        let mut samplers = Vec::new();
        let mut copies: Vec<(SurfaceKey, bool, CopyImage)> = Vec::new();
        let mut writes = Vec::new();
        let mut written_owners = Vec::new();
        let mut gpu_uploads = Vec::new();
        let mut sparse_uploads = Vec::new();
        let mut refilled = Vec::new();
        let mut ranges: Vec<(ImagePart, MTLResourceID, bool, bool)> = Vec::new();
        let mut resolver = Resolver {
            user,
            regions,
            code_base,
        };
        for binding in bindings {
            let slots = binding.texture_slots();
            let inline;
            let table;
            let entries: &[[u32; 8]] = if binding.table.is_none() {
                inline = [resolver.resolve(&binding.texture)?];
                &inline
            } else {
                table = self.descriptor_tables.textures(&mut resolver, binding)?;
                if binding.dynamic() {
                    self.bind_descriptor_words(device, &table, &mut ids, id_base + slots * 3 + 2, &mut descriptors)?;
                }
                &table
            };
            for (entry, &t) in entries.iter().enumerate() {
                let format_id = (t[1] >> 20) & 511;
                if matches!(format_id, 1 | 5 | 6 | 14 | 18 | 19 | 175 | 176)
                    && std::env::var_os("DS_METAL_TRACE_IMAGE").is_some()
                {
                    trace_image(code_base, binding, &t, "single or dual channel",
                        format_args!("sampled={}", binding.sampler.is_some()));
                }
                let words = texture_words(t);
                // The old preparation keys a sampled binding by its live
                // descriptor shape. A 2D binding consumes the first two
                // coordinates of a cube-addressed sample.
                let flat_cube = binding.sampled_cube() && t[3] >> 28 == 9;
                let dim = if flat_cube { 1 } else { binding.dim };
                let tex_id_base = id_base + if flat_cube { binding.fallback_2d_offset() } else { 0 };
                let key = (words, dim, binding.written, binding.sampler.is_some());
                let geometry = if let Some(geometry) = self.views.get(&key) {
                    geometry.clone()
                } else {
                    let view = image_view(device, t, dim, binding.written, binding.sampler.is_some())?;
                    let parts = view.subresources();
                    let geometry = Arc::new((view, parts));
                    if self.views.len() >= 4096 {
                        self.views.clear();
                    }
                    self.views.insert(key, geometry.clone());
                    geometry
                };
                let (view, subresources) = geometry.as_ref();
                let class = view.class;
                let backing = regions.find(view.address, view.size)
                    .map(|(base, region)| (view.address - base, 0, region))
                    .or_else(|| {
                        // An image view can select mapped planes of a larger
                        // allocation whose other mips or layers are unmapped.
                        let start = subresources.iter().map(|part| part.bytes.start).min()?;
                        let end = subresources.iter().map(|part| part.bytes.end).max()?;
                        regions.find(start, end - start)
                            .map(|(base, region)| (start - base, start - view.address, region))
                    });
                let surface = SurfaceKey::view(view, backing.map_or(u64::MAX, |(_, _, region)| region.generation));
                let dcc = t[6] & (1 << 21) != 0;
                let clear = if dcc && backing.is_some() {
                        if access != ImageAccess::Host {
                            return Ok(None);
                        }
                        let result = regions.resolve_dcc_view(t, view.format, &view.layout, binding.written).inspect_err(|reason| {
                            if std::env::var_os("DS_METAL_TRACE_IMAGE").is_some() {
                                trace_image(code_base, binding, &t, reason, format_args!(""));
                            }
                        });
                        self.metadata_clears(regions);
                        match result {
                            Err(reason) if matches!(reason.as_str(),
                                "DCC image clear registers unavailable" | "mipmapped DCC clear registers unavailable")
                                && self.owned_view(surface, view, subresources, binding.written).is_some() =>
                            {
                                // The image already has these planes. An
                                // unproved metadata clear leaves them intact.
                                None
                            }
                            result => result?,
                        }
                    } else {
                        None
                    };
                let owner = if clear.is_some() {
                    None
                } else {
                    let depth = if binding.written { None } else {
                        self.depth_view(span.as_deref_mut(), device, surface, view, access)?
                    };
                    depth.or_else(|| self.owned_view(surface, view, subresources, binding.written))
                };
                if owner.is_none() && subresources.iter().any(|part| self.overlaps_owned(&part.bytes)) {
                    if access != ImageAccess::Host { return Ok(None); }
                    let Some(span) = span.as_deref_mut() else { return Ok(None) };
                    for part in subresources {
                        self.give_back(span, &part.bytes, GiveBack::IncompatibleView)?;
                    }
                    // A later GPU upload reads the retiled bytes in queue order.
                    // Host snapshots still require the guest bytes to be ready.
                    if backing.is_none() && regions.guest_reader.is_some() && !binding.written {
                        span.finish_buffer("image alias guest snapshot")?;
                    }
                }
                let snapshot = if backing.is_none() && !binding.written {
                    if let Some(read) = regions.guest_reader {
                        if access != ImageAccess::Host {
                            return Ok(None);
                        }
                        let start = subresources.iter().map(|part| part.bytes.start).min().unwrap();
                        let end = subresources.iter().map(|part| part.bytes.end).max().unwrap();
                        let size = (end - start) as usize;
                        // Keep the CPU fallback per view bounded. Streams with
                        // unmapped planes still use the sparse path.
                        if size <= 8 * 1024 * 1024 {
                            let buffer = device.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
                                .ok_or("guest image snapshot allocation")?;
                            let bytes = unsafe {
                                std::slice::from_raw_parts_mut(buffer.contents().cast::<u8>().as_ptr(), size)
                            };
                            read(start, bytes).then_some((start - view.address, buffer))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                let split_backing = backing.is_none() && snapshot.is_none()
                    && !view.layout.thick() && view.bytes != 12;
                if split_backing && dcc && access != ImageAccess::Host {
                    return Ok(None);
                }
                let partial = split_backing
                    && (!dcc || regions.fragmented_dcc_is_expanded(t, view.format, &view.layout));
                let incomplete_plane = |part: &ImagePart| {
                    let lo = part.bytes.start;
                    let hi = part.bytes.end;
                    regions.find(lo, hi - lo).is_none()
                        && (regions.find(lo, 1).is_some() || regions.entries.range(lo..hi).next().is_some())
                };
                let fragmented = partial && (binding.written || view.volume
                    || subresources.iter().any(incomplete_plane));
                let sparse = partial && !fragmented;

                let from_owner = owner.is_some();
                let (texture, copy) = if let Some((mut texture, ready, written_owner)) = owner {
                    written_owners.extend(written_owner);
                    if let Some(ready) = &ready && ready.event.signaledValue() < ready.value {
                        let Some(span) = span.as_deref_mut() else { return Ok(None) };
                        if access == ImageAccess::Linear && span.id != ready.queue { return Ok(None); }
                        span.wait_for_image(ready)?;
                    }
                    if feedback.iter().any(|range| subresources.iter().any(|part| overlaps(range, &part.bytes))) {
                        if binding.written { return Err("render target image feedback".into()); }
                        if access == ImageAccess::Linear { return Ok(None); }
                        let Some(span) = span.as_deref_mut() else { return Ok(None); };
                        span.end_pass()?;
                        span.end_encoding();
                        let desc = view.descriptor();
                        desc.setStorageMode(MTLStorageMode::Private);
                        let snapshot = device.newTextureWithDescriptor(&desc).ok_or("feedback snapshot texture")?;
                        let blit = span.command_buffer(GpuPurpose::ImageAlias).blitCommandEncoder().ok_or("feedback blit encoder")?;
                        unsafe { blit.copyFromTexture_toTexture(&texture, &snapshot) };
                        blit.endEncoding();
                        texture = snapshot;
                        *span.counts.lock().unwrap().image_copies.entry("alias: render feedback").or_default() += 1;
                    }
                    (texture, None)
                } else if fragmented {
                    let upload = self.fragmented_image(
                        device, regions, (words, binding.dim, view.cube, binding.written), view, subresources,
                    ).ok_or_else(|| {
                        trace_unmapped_image(regions, view, code_base, binding, &t, "unmapped image");
                        "unmapped image".to_owned()
                    })?;
                    let texture = upload.texture.clone();
                    if !gpu_uploads.iter().any(|other| Arc::ptr_eq(other, &upload)) {
                        if access == ImageAccess::Linear { return Ok(None); }
                        if binding.written {
                            let lo = subresources.iter().map(|part| part.bytes.start).min().unwrap();
                            let hi = subresources.iter().map(|part| part.bytes.end).max().unwrap();
                            writes.push((surface, lo..hi, texture.clone(), None, Some(upload.clone())));
                        }
                        gpu_uploads.push(upload);
                    }
                    (texture, None)
                } else if sparse {
                    let (texture, uploads) = self.sparse_read(
                        device, regions, (words, binding.dim, view.cube), view, subresources,
                    ).inspect_err(|reason| trace_unmapped_image(regions, view, code_base, binding, &t, reason))?;
                    // The reference zero-initializes missing read-only planes,
                    // including a view whose complete selected range is absent.
                    if !uploads.is_empty() && !textures.iter().any(|(other, _)| other.gpuResourceID() == texture.gpuResourceID()) {
                        let id = resource_id(&texture);
                        {
                            let sources = subresources.iter().map(|part| {
                                let start = part.bytes.start;
                                let size = part.bytes.end - start;
                                let source = regions.find(start, size).map(|(base, region)| {
                                    ((start - base) as usize, &region.buffer)
                                });
                                (start, size as usize, source)
                            });
                            if let Some(entry) = self.resident_read(regions.image_write_watch, (id, None), view.address, sources, false) {
                                if access == ImageAccess::Linear { return Ok(None); }
                                sparse_uploads.push(uploads);
                                refilled.push(entry);
                            }
                        }
                    }
                    (texture, None)
                } else {
                    let (offset, layout_offset, buffer) = if let Some((offset, layout_offset, region)) = backing {
                        (offset, layout_offset, &region.buffer)
                    } else if let Some((layout_offset, buffer)) = &snapshot {
                        (0, *layout_offset, buffer)
                    } else {
                        trace_unmapped_image(regions, view, code_base, binding, &t, "unmapped image");
                        return Err("unmapped image".into());
                    };
                    let needs_staging = snapshot.is_some() || layout_offset != 0 || view.needs_staging(device, offset);
                    let offset = offset as usize;
                    let (texture, staging) = if let Some(cached) = self.textures.get(&surface) {
                        (cached.texture.clone(), cached.staging.clone())
                    } else {
                        let mip = &view.layout.mips[view.first];
                        let desc = view.descriptor();
                        let row = mip.pitch as usize * view.bytes;
                        let at = offset + mip.offset as usize;
                        let linear = if !needs_staging {
                            buffer.newTextureWithDescriptor_offset_bytesPerRow(&desc, at, row)
                        } else {
                            None
                        };
                        let pair = if let Some(linear) = linear {
                            (linear, None)
                        } else {
                            let staging = device
                                .newTextureWithDescriptor(&desc)
                                .ok_or("image staging allocation")?;
                            desc.setStorageMode(MTLStorageMode::Private);
                            desc.setUsage(desc.usage() | MTLTextureUsage::PixelFormatView
                                | if renderable(view.format) { MTLTextureUsage::RenderTarget } else { MTLTextureUsage::Unknown });
                            let texture = device
                                .newTextureWithDescriptor(&desc)
                                .ok_or("private image allocation")?;
                            (texture, Some(staging))
                        };
                        self.textures.insert(surface, CachedTexture {
                            range: view.address..view.address + view.size,
                            texture: pair.0.clone(), staging: pair.1.clone(),
                        });
                        pair
                    };
                    let ImageView {
                        bytes, compressed, width, height, first, levels, volume, base_slice, slices, ref layout, ..
                    } = *view;
                    let copy = staging.map(|staging| CopyImage {
                        texture: texture.clone(),
                        staging,
                        buffer: buffer.clone(),
                        offset,
                        layout: layout.clone(),
                        first,
                        levels,
                        slices,
                        base_slice,
                        attachment_plane: None,
                        layout_offset,
                        volume,
                        compressed_extent: compressed.then_some((width, height)),
                        bytes,
                        alpha: if class == 0 { 1.0f32.to_bits() } else { 1 },
                        written: binding.written,
                        clear,
                    });
                    (texture, copy)
                };
                // Descriptor extents can cover an entire mip chain even when the
                // shader accesses a single level. Test the actual selected subresources.
                let texture_id = texture.gpuResourceID();
                if let Some(fence) = self.upload_dependency(resource_id(&texture)) {
                    let Some(span) = span.as_deref_mut() else { return Ok(None) };
                    if access == ImageAccess::Linear && span.id != fence.queue { return Ok(None); }
                    span.wait_for_image(fence)?;
                }
                let private = copy.is_some() || partial || from_owner;

                if ranges.iter().any(|(other, id, written, other_private)| {
                    *id != texture_id
                        && (binding.written || *written)
                        && (private || *other_private)
                        && subresources.iter().any(|part| part.overlaps(other))
                }) {
                    if std::env::var_os("DS_METAL_TRACE_IMAGE").is_some() {
                        trace_image(code_base, binding, &t, "private overlap", format_args!("ranges={subresources:x?}"));
                    }
                    return Err(
                        "unsupported overlapping private image views in one dispatch".into(),
                    );
                }
                ranges.extend(subresources.iter().cloned().map(|range| (range, texture_id, binding.written, private)));
                ids[tex_id_base + class * slots + entry] =
                    unsafe { std::mem::transmute::<MTLResourceID, u64>(texture.gpuResourceID()) };
                if let Some(copy) = copy {
                    if let Some((_, _, old)) = copies
                        .iter_mut()
                        .find(|(_, _, c)| c.texture.gpuResourceID() == texture.gpuResourceID())
                    {
                        old.written |= binding.written;
                    } else {
                        copies.push((surface, snapshot.is_some(), copy));
                    }
                }
                if let Some((_, written)) = textures
                    .iter_mut()
                    .find(|(other, _)| other.gpuResourceID() == texture_id)
                {
                    *written |= binding.written;
                } else {
                    textures.push((texture, binding.written));
                }
                if let Some(words) = &binding.sampler {
                    let s = resolver.resolve::<4>(words)?;
                    if class != 0 && (binding.depth_compare
                        || !binding.point_taps && ((s[2] >> 20) & 15 != 0 || (s[2] >> 26) & 3 == 2))
                    {
                        if std::env::var_os("DS_METAL_TRACE_IMAGE").is_some() {
                            trace_image(code_base, binding, &t, "integer image sampler",
                                format_args!("sampler={s:08x?}"));
                        }
                        return Err("integer image sampling".into());
                    }
                    let key = (s, binding.point_taps);
                    let pair = if let Some(samplers) = self.samplers.get(&key) {
                        samplers.clone()
                    } else {
                        let pair = make_samplers(device, s, binding.point_taps)?;
                        self.samplers.insert(key, pair.clone());
                        pair
                    };
                    for (k, sampler) in pair.into_iter().enumerate() {
                        ids[id_base + 3 * slots + k] = unsafe {
                            std::mem::transmute::<MTLResourceID, u64>(sampler.gpuResourceID())
                        };
                        samplers.push(sampler);
                    }
                }
            }
            id_base += binding.argument_slots();
        }
        let mut cpu_copies = Vec::new();
        for (surface, snapshot, mut copy) in copies {
            let address = surface.address;
            let id = resource_id(&copy.texture);
            let owned_write = copy.written;
            let write_range = || {
                let id = copy.texture.gpuResourceID();
                let mut parts = ranges.iter().filter(|(_, other, _, _)| *other == id);
                let first = &parts.next().expect("stored image range").0.bytes;
                parts.fold(first.clone(), |range, (part, ..)| {
                    range.start.min(part.bytes.start)..range.end.max(part.bytes.end)
                })
            };
            let pending = span.as_deref_mut().is_some_and(|span| {
                span.clear_completed_writes();
                let id = copy.texture.gpuResourceID();
                ranges.iter().any(|(part, other, _, _)| *other == id
                    && span.cp_writes.iter().any(|write| overlaps(write, &part.bytes)))
            });
            let resident = !snapshot && !copy.written && copy.clear.is_none();
            let mut dirty = Vec::new();
            if resident {
                let texture_id = copy.texture.gpuResourceID();
                let source = ranges.iter().filter(|(_, other, _, _)| *other == texture_id)
                    .map(|(part, _, _, _)| {
                        let start = part.bytes.start;
                        let size = (part.bytes.end - start) as usize;
                        let offset = copy.offset + (start - address - copy.layout_offset) as usize;
                        (start, size, Some((offset, &copy.buffer)))
                    });
                let plane_count = copy.levels * copy.slices as usize;
                if !copy.layout.thick() && plane_count > 1 {
                    // Repeated bindings can name the same texture. The first
                    // binding's range list has the transfer plane order.
                    for (plane, part) in source.take(plane_count).enumerate() {
                        if let Some(entry) = self.resident_read(
                            regions.image_write_watch, (id, Some(plane)), part.0, [part], pending,
                        ) {
                            refilled.push(entry);
                            dirty.push(plane);
                        }
                    }
                    if dirty.is_empty() {
                        continue;
                    }
                } else {
                    let Some(entry) = self.resident_read(regions.image_write_watch, (id, None), address, source, pending) else { continue };
                    refilled.push(entry);
                }
            } else {
                self.remove_texture_residency(id);
            }
            if access == ImageAccess::Linear {
                return Ok(None);
            }
            let transfer_key = (id, copy.written);
            let upload = self.transfers.get(&transfer_key).cloned().or_else(|| {
                let upload = copy.gpu_upload(device, &self.detile_pipeline)?;
                // Keep the cache bounded. Metal retains resources already encoded.
                const MAX_TRANSFER_BYTES: usize = 64 * 1024 * 1024;
                let bytes = upload.scratch_bytes();
                if bytes <= MAX_TRANSFER_BYTES {
                    if self.transfer_bytes + bytes > MAX_TRANSFER_BYTES || self.transfers.len() >= 512 {
                        self.transfers.clear();
                        self.transfer_bytes = 0;
                    }
                    self.transfers.insert(transfer_key, upload.clone());
                    self.transfer_bytes += bytes;
                }
                Some(upload)
            }).filter(|_| copy.clear.is_none());
            if let Some(upload) = upload {
                let upload = if dirty.is_empty() { upload } else { upload.select(&dirty) };
                if owned_write {
                    writes.push((surface, write_range(), copy.texture.clone(), None, Some(upload.clone())));
                }
                gpu_uploads.push(upload);
            } else if access == ImageAccess::Device {
                return Ok(None);
            } else {
                if pending {
                    if access != ImageAccess::Host { return Ok(None); }
                    span.as_deref_mut().unwrap().finish_buffer("CPU texture upload after buffer write")?;
                }
                let range = owned_write.then(write_range);
                if self.upload_dependency(id).is_some() {
                    copy.staging = copy.fresh_staging(device)?;
                }
                copy.transfer(false);
                if let Some(range) = range {
                    writes.push((surface, range, copy.texture.clone(), Some(copy.clone()), None));
                }
                cpu_copies.push(copy);
            }
        }
        let table = if let Some(table) = self.argument_tables.get(&ids) {
            table.clone()
        } else {
            let table = unsafe {
                device.newBufferWithBytes_length_options(
                    NonNull::new(ids.as_mut_ptr().cast()).unwrap(),
                    ids.len() * 8,
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .ok_or("image table allocation")?;
            if self.argument_tables.len() >= 512 {
                self.argument_tables.clear();
            }
            self.argument_tables.insert(ids, table.clone());
            table
        };
        Ok(Some(Bound {
            table,
            textures,
            _samplers: samplers,
            descriptors,
            copies: cpu_copies,
            gpu_uploads,
            sparse_uploads,
            refilled,
            writes,
            written_owners,
            ranges,
        }))
    }
}

fn trace_unmapped_image(
    regions: &Regions, view: &ImageView, code: u64, binding: &shader_msl::ImageBinding, t: &[u32; 8], reason: &str,
) {
    if std::env::var_os("DS_METAL_TRACE_IMAGE").is_none() {
        return;
    }
    let prev = regions.entries.range(..=view.address).next_back().map(|(&base, r)| (base, r.size));
    let next = regions.entries.range(view.address..).next().map(|(&base, r)| (base, r.size));
    trace_image(code, binding, t, reason,
        format_args!("span={:#x}+{:#x} prev={prev:x?} next={next:x?}", view.address, view.size));
}

fn trace_image(code: u64, binding: &shader_msl::ImageBinding, t: &[u32; 8], reason: &str, context: std::fmt::Arguments<'_>) {
    type Key = (u64, u32, [u32; 8], String);
    static SEEN: std::sync::LazyLock<Mutex<std::collections::HashSet<Key>>> = std::sync::LazyLock::new(Mutex::default);
    let mut seen = SEEN.lock().unwrap();
    if seen.len() < 4096 && seen.insert((code, binding.pc, *t, reason.to_owned())) {
        eprintln!("Metal image {reason}: shader={code:#x}+{:#x} write={} dynamic={} descriptor={t:08x?} {context}", binding.pc, binding.written, binding.dynamic());
    }
}

#[test]
fn dynamic_table_reloads_after_write_watch_generation_changes() {
    use rdna::analysis::{Prov::Const, TableLayout};
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let base = 0x10000u64;
    let count = 9000;
    let size = count * 32;
    let buffer = device.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared).unwrap();
    let words = buffer.contents().cast::<[u32; 8]>().as_ptr();
    let first = [0x200, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
    let second = [0x300, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
    unsafe {
        words.write_bytes(0, count);
        words.add(count - 1).write(first);
    }
    static VERSION: AtomicU64 = AtomicU64::new(1);
    let mut regions = Regions {
        image_write_watch: Some(ImageWriteWatch {
            texture_refresh: true,
            stamp: |_, _| Some(VERSION.load(Ordering::Relaxed)),
            epoch: || VERSION.load(Ordering::Relaxed),
        }),
        ..Regions::default()
    };
    regions.entries.insert(base, Region { size: size as u64, generation: 1, buffer, retire: None });
    let binding = shader_msl::ImageBinding {
        pc: 0,
        dim: 1,
        texture: vec![Const(base as u32), Const(32 << 16), Const(count as u32), Const(0)],
        table: Some(TableLayout::default()),
        table_extent: None,
        sampler: None,
        written: false,
        point_taps: false,
        depth_compare: false,
        unnormalized: false,
    };
    let mut cache = DescriptorTables::default();
    let mut resolver = Resolver { user: &[], code_base: 0, regions: &regions };
    let entries = cache.textures(&mut resolver, &binding).unwrap();
    assert_eq!(&*entries, &[first]);
    assert!(Arc::ptr_eq(&entries, &cache.textures(&mut resolver, &binding).unwrap()));
    unsafe { words.add(count - 1).write(second) };
    VERSION.fetch_add(1, Ordering::Relaxed);
    assert_eq!(&*cache.textures(&mut resolver, &binding).unwrap(), &[second]);
}

#[test]
fn fragmented_image_reads_zero_and_writes_only_resident_texels() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    let make_buffer = |bytes| device.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared).unwrap();
    let guest = make_buffer(8);
    let guest_words = guest.contents().cast::<[u32; 2]>().as_ptr();
    unsafe { guest_words.write([17, 19]) };
    let desc = unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            MTLPixelFormat::R32Uint, 4, 1, false,
        )
    };
    desc.setStorageMode(MTLStorageMode::Private);
    let texture = device.newTextureWithDescriptor(&desc).unwrap();
    let mut geometry = TransferGeometry::default();
    geometry.push(vec![[0, 0], [4, 0], [8, 0], [12, 0], [0, 0]],
        [4, 1, 4], size([4, 1, 1]), 0, 0, false);
    let pipeline = layout_pipeline(&device, &OnceLock::new()).unwrap();
    let mut upload = GpuUpload::new(&device, pipeline, guest.clone(), 0, texture.clone(), geometry, true).unwrap();
    let spans = make_buffer(24);
    unsafe { spans.contents().cast::<[u64; 3]>().as_ptr().write([4, 12, guest.gpuAddress()]) };
    Arc::get_mut(&mut upload).unwrap().backing = Some(FragmentedBacking { table: spans, buffers: vec![guest] });
    let read = make_buffer(256);
    let write = make_buffer(256);
    unsafe { write.contents().cast::<[u32; 4]>().as_ptr().write([1, 23, 29, 2]) };
    let cb = device.newCommandQueue().unwrap().commandBuffer().unwrap();
    blit_staged(&cb, &[], std::slice::from_ref(&upload), &[], false);
    let blit = cb.blitCommandEncoder().unwrap();
    unsafe {
        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
            &texture, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, size([4, 1, 1]), &read, 0, 256, 256,
        );
        blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
            &write, 0, 256, 256, size([4, 1, 1]), &texture, 0, 0, MTLOrigin { x: 0, y: 0, z: 0 },
        );
    }
    blit.endEncoding();
    blit_staged(&cb, &[], &[upload.clone()], &[], true);
    cb.commit();
    cb.waitUntilCompleted();
    assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
    assert_eq!(unsafe { read.contents().cast::<[u32; 4]>().as_ptr().read() }, [0, 17, 19, 0]);
    assert_eq!(unsafe { guest_words.read() }, [23, 29]);
}

#[cfg(test)]
#[test]
fn refresh_uploads_only_the_dirty_array_layer() {
    use rdna::analysis::Prov::Const;
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    const BASE: u64 = 0x10000;
    const LAYER_BYTES: u64 = 64 * 64 * 4;
    static EPOCH: AtomicU64 = AtomicU64::new(0);
    let t = [(BASE >> 8) as u32, (56 << 20) | (3 << 30), 15 | (63 << 14), 13 << 28, 1, 0, 0, 0];
    let view = image_view(&device, t, 5, false, false).unwrap();
    assert_eq!(view.subresources()[1].bytes.start, BASE + LAYER_BYTES);
    let binding = shader_msl::ImageBinding {
        pc: 0, dim: 5, texture: t.into_iter().map(Const).collect(), table: None,
        table_extent: None, sampler: None, written: false, point_taps: false,
        depth_compare: false, unnormalized: false,
    };
    let make_buffer = |bytes| device.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared).unwrap();
    let guest = make_buffer(view.size as usize);
    let pixels = guest.contents().cast::<u32>().as_ptr();
    unsafe {
        pixels.write(17);
        pixels.add(LAYER_BYTES as usize / 4).write(19);
    }
    let mut regions = Regions {
        image_write_watch: Some(ImageWriteWatch {
            texture_refresh: true,
            stamp: |address, _| Some(if address < BASE + LAYER_BYTES { 0 } else { EPOCH.load(Ordering::Relaxed) }),
            epoch: || EPOCH.load(Ordering::Relaxed),
        }),
        ..Regions::default()
    };
    regions.entries.insert(BASE, Region { size: view.size, generation: 1, buffer: guest, retire: None });
    let queue = device.newCommandQueue().unwrap();
    let output = make_buffer(512);
    let mut cache = Cache::default();
    let mut probe = |expected_planes: &[usize]| {
        let bound = cache.prepare(&device, std::slice::from_ref(&binding), &regions, &[], 0).unwrap().unwrap();
        let planes: Vec<_> = bound.gpu_uploads.iter().flat_map(|upload| upload.planes.iter().map(|plane| plane.slice)).collect();
        assert_eq!(planes, expected_planes);
        let cb = queue.commandBuffer().unwrap();
        bound.blit(&cb, false);
        let blit = cb.blitCommandEncoder().unwrap();
        for slice in 0..2 {
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                    &bound.textures[0].0, slice, 0, MTLOrigin { x: 0, y: 0, z: 0 }, size([1, 1, 1]),
                    &output, slice * 256, 256, 256,
                );
            }
        }
        blit.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        assert_eq!(cb.status(), MTLCommandBufferStatus::Completed);
        let words = output.contents().cast::<u32>().as_ptr();
        unsafe { [words.read(), words.add(64).read()] }
    };
    assert_eq!(probe(&[0, 1]), [17, 19]);
    assert_eq!(probe(&[]), [17, 19]);
    unsafe { pixels.add(LAYER_BYTES as usize / 4).write(29) };
    EPOCH.fetch_add(1, Ordering::Relaxed);
    assert_eq!(probe(&[1]), [17, 29]);
}

#[cfg(test)]
#[test]
fn partially_resident_bc_array_gpu_oracle() {
    use rdna::analysis::Prov::Const;
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    assert!(device.supportsBCTextureCompression());
    let address = 0x10000;
    let t = [
        (address >> 8) as u32, (170 << 20) | (3 << 30),
        3 << 14, (13 << 28) | 0xfac, 1, 0, 0, 0,
    ];
    let binding = shader_msl::ImageBinding {
        pc: 0,
        dim: 5,
        texture: t.into_iter().map(Const).collect(),
        table: None,
        table_extent: None,
        sampler: None,
        written: false,
        point_taps: false,
        depth_compare: false,
        unnormalized: false,
    };
    let source = NSString::from_str(r#"
        #include <metal_stdlib>
        using namespace metal;
        struct Images { texture2d_array<float, access::read> tex [[id(0)]]; };
        kernel void read_array(constant Images& images [[buffer(5)]], device float4* out [[buffer(0)]]) {
            out[0] = images.tex.read(uint2(0), 0);
            out[1] = images.tex.read(uint2(0), 1);
        }
    "#);
    let library = device.newLibraryWithSource_options_error(&source, Some(&compile_options())).unwrap();
    let function = library.newFunctionWithName(&NSString::from_str("read_array")).unwrap();
    let pipeline = device.newComputePipelineStateWithFunction_error(&function).unwrap();
    let queue = device.newCommandQueue().unwrap();
    let make_buffer = |size| device.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared).unwrap();
    let region = |rgb565: u16, generation| {
        let buffer = make_buffer(256);
        unsafe {
            buffer.contents().cast::<u8>().as_ptr().write_bytes(0, 256);
            buffer.contents().cast::<u16>().as_ptr().write(rgb565.to_le());
        }
        Region { size: 256, generation, buffer, retire: None }
    };
    static EPOCH: AtomicU64 = AtomicU64::new(0);
    let mut regions = Regions {
        image_write_watch: Some(ImageWriteWatch {
            texture_refresh: true,
            stamp: |_, _| Some(EPOCH.load(Ordering::Relaxed)),
            epoch: || EPOCH.load(Ordering::Relaxed),
        }),
        ..Regions::default()
    };
    regions.entries.insert(address, region(0xf800, 1));
    let mut cache = Cache::default();
    let mut probe = |regions: &Regions, uploads: u64| {
        let bound = cache.prepare(&device, std::slice::from_ref(&binding), regions, &[], 0).unwrap().unwrap();
        let output = make_buffer(32);
        let cmd = queue.commandBuffer().unwrap();
        assert_eq!(bound.blit(&cmd, false), uploads);
        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pipeline);
        bound.bind(&enc);
        unsafe { enc.setBuffer_offset_atIndex(Some(&output), 0, 0) };
        let one = size([1, 1, 1]);
        enc.dispatchThreadgroups_threadsPerThreadgroup(one, one);
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        unsafe { output.contents().cast::<[[f32; 4]; 2]>().as_ptr().read() }
    };
    let red = [1., 0., 0., 1.];
    let black = [0., 0., 0., 1.];
    assert_eq!(probe(&regions, 1), [red, black]);
    assert_eq!(probe(&regions, 0), [red, black]);
    regions.entries.insert(address + 256, region(0x07e0, 2));
    assert_eq!(probe(&regions, 1), [red, [0., 1., 0., 1.]]);
    unsafe {
        regions.entries[&(address + 256)].buffer.contents().cast::<u16>().as_ptr().write(0x001f_u16.to_le());
    }
    EPOCH.fetch_add(1, Ordering::Relaxed);
    assert_eq!(probe(&regions, 1), [red, [0., 0., 1., 1.]]);
    regions.entries.remove(&(address + 256));
    assert_eq!(probe(&regions, 1), [red, black]);
}

#[cfg(test)]
#[test]
fn bc4_sampler_and_dcc_snapshot_gpu_oracle() {
    use rdna::analysis::Prov::Const;
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    assert!(device.supportsBCTextureCompression());
    let make_buffer = |size| {
        device.newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared).unwrap()
    };
    let guest = make_buffer(256);
    // Two 4x4 BC4 blocks encode constant 64/255 and 192/255 respectively.
    unsafe {
        let ptr = guest.contents().as_ptr().cast::<u8>();
        ptr.write_bytes(0, 256);
        ptr.write(64);
        ptr.add(8).write(192);
    }
    let address = 0x10000u64;
    let mut regions = Regions::default();
    regions.entries.insert(address, Region { size: 256, generation: 0, buffer: guest, retire: None });
    let t = [
        (address >> 8) as u32, (175 << 20) | (3 << 30),
        1 | (3 << 14), 9 << 28, 0, 0, 0, 0,
    ];
    // Clamp to an opaque white border. The anisotropic-linear code also
    // selects a linear spatial filter when the anisotropy field is zero.
    let s = [4 | (2 << 3) | (2 << 6), 0, (3 << 20) | (3 << 22), 2 << 30];
    let binding = shader_msl::ImageBinding {
        pc: 0,
        dim: 1,
        texture: t.into_iter().map(Const).collect(),
        table: None,
        table_extent: None,
        sampler: Some(s.into_iter().map(Const).collect()),
        written: false,
        point_taps: false,
        depth_compare: false,
        unnormalized: false,
    };
    let mut cache = Cache::default();
    let images = cache.prepare(&device, std::slice::from_ref(&binding), &regions, &[], 0).unwrap().unwrap();
    let source = NSString::from_str(r#"
        #include <metal_stdlib>
        using namespace metal;
        struct Images {
            texture2d<float> tex [[id(0)]];
            texture2d<uint, access::read> ut [[id(1)]];
            texture2d<int, access::read> it [[id(2)]];
            sampler mag [[id(3)]];
            sampler min [[id(4)]];
        };
        kernel void sample_bc4(constant Images& images [[buffer(5)]], device float4* out [[buffer(0)]]) {
            out[0] = images.tex.sample(images.mag, float2(0.25, 0.5), level(0));
            out[1] = images.tex.sample(images.mag, float2(0.75, 0.5), level(0));
            out[2] = images.tex.sample(images.mag, float2(0.5, 0.5), level(0));
            out[3] = images.tex.sample(images.mag, float2(-1.0, 0.5), level(0));
        }
    "#);
    let library = device.newLibraryWithSource_options_error(&source, Some(&compile_options())).unwrap();
    let function = library.newFunctionWithName(&NSString::from_str("sample_bc4")).unwrap();
    let pipeline = device.newComputePipelineStateWithFunction_error(&function).unwrap();
    let output = make_buffer(64);
    let queue = device.newCommandQueue().unwrap();
    let probe = |images: &Bound| {
        let cmd = queue.commandBuffer().unwrap();
        images.blit(&cmd, false);
        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(&pipeline);
        images.bind(&enc);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&output), 0, 0);
        }
        let one = MTLSize { width: 1, height: 1, depth: 1 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(one, one);
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
        unsafe { output.contents().cast::<[[f32; 4]; 4]>().as_ptr().read() }
    };
    let got = probe(&images);
    for (rgba, expected) in got.iter().zip([64.0 / 255.0, 192.0 / 255.0, 128.0 / 255.0, 1.0]) {
        assert!((rgba[0] - expected).abs() < 0.002, "{got:?}");
    }
    assert_eq!(got[3], [1.0, 0.0, 0.0, 1.0]);
    let bind_bc4 = |cache: &mut Cache| {
        cache.prepare(&device, std::slice::from_ref(&binding), &regions, &[], 0).unwrap().unwrap()
    };
    assert_eq!(probe(&bind_bc4(&mut cache)), got);
    unsafe { regions.entries[&address].buffer.contents().cast::<u8>().as_ptr().write(128) };
    cache.next_frame();
    assert!((probe(&bind_bc4(&mut cache))[0][0] - 128.0 / 255.0).abs() < 0.002);
    let absent = cache.prepare(&device, std::slice::from_ref(&binding), &Regions::default(), &[], 0)
        .unwrap().unwrap();
    assert!(!absent.needs_upload());
    assert_eq!(probe(&absent).map(|rgba| rgba[0]), [0.0, 0.0, 0.0, 1.0]);
    let layout = tiling::layout(27, 2, 8, 4, 1).unwrap();
    let guest = make_buffer(layout.slice_size as usize);
    let meta = 0x31000u64;
    let metadata = make_buffer(4096);
    unsafe {
        guest.contents().cast::<u8>().as_ptr().write_bytes(0, layout.slice_size as usize);
        metadata.contents().cast::<u8>().as_ptr().write_bytes(0xc0, 4096);
    }
    regions.entries.insert(address, Region {
        size: layout.slice_size, generation: 1, buffer: guest.clone(), retire: None,
    });
    regions.entries.insert(meta, Region {
        size: 4096, generation: 2, buffer: metadata.clone(), retire: None,
    });
    let t = [
        (address >> 8) as u32, (56 << 20) | (3 << 30),
        1 | (3 << 14), (9 << 28) | (27 << 20), 0, 0,
        ((meta >> 8) as u32 & 255) << 24 | (1 << 21) | (1 << 19) | (2 << 15),
        (meta >> 16) as u32,
    ];
    let dcc_view = shader_msl::ImageBinding {
        texture: t.into_iter().map(Const).collect(),
        ..binding
    };
    let images = Cache::default().prepare(&device, std::slice::from_ref(&dcc_view), &regions, &[], 0).unwrap().unwrap();
    assert_eq!(probe(&images), [[1.0; 4]; 4]);
    assert_eq!(unsafe { metadata.contents().cast::<u8>().as_ptr().read() }, 0xc0);
    assert_eq!(unsafe { guest.contents().cast::<u32>().as_ptr().read() }, 0);

    let storage = shader_msl::ImageBinding { written: true, sampler: None, ..dcc_view.clone() };
    let mut cache = Cache::default();
    let _ = cache.prepare(&device, &[storage], &regions, &[], 0).unwrap().unwrap();
    assert_eq!(unsafe { metadata.contents().cast::<u8>().as_ptr().read() }, 0xff);
    assert_eq!(unsafe { guest.contents().cast::<u32>().as_ptr().read() }, u32::MAX);
    let images = cache.prepare(&device, &[dcc_view], &regions, &[], 0).unwrap().unwrap();
    assert_eq!(probe(&images), [[1.0; 4]; 4]);
}

#[cfg(test)]
#[test]
fn descriptor_alias_gpu_oracle() {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        assert!(std::env::var_os("MSL_REQUIRE_GPU").is_none());
        return;
    };
    for (swizzle, width, levels, read, write) in [(1, 2, 1, 0, 0), (9, 16, 3, 1, 2)] {
        check_descriptor_alias(&device, swizzle, width, levels, read, write);
    }
}

#[cfg(test)]
fn check_descriptor_alias(device: &Device, swizzle: u32, width: u32, levels: u32, read_mip: u32, write_mip: u32) {
    use rdna::analysis::Prov::Const;
    let layout = tiling::layout(swizzle, 2, width, width, levels).unwrap();
    let guest = device.newBufferWithLength_options(layout.slice_size as usize, MTLResourceOptions::StorageModeShared).unwrap();
    let read_offset = layout.offset(read_mip as usize, 0, 0, 0) as usize;
    unsafe { guest.contents().cast::<u8>().add(read_offset).cast::<u32>().as_ptr().write(0x3f80_0000) };
    let address = 0x10000u64;
    let mut regions = Regions::default();
    regions.entries.insert(address, Region {
        size: layout.slice_size, generation: 0, buffer: guest.clone(), retire: None,
    });
    let mut descriptor = [
        (address >> 8) as u32, (20 << 20) | (((width - 1) & 3) << 30),
        ((width - 1) >> 2) | ((width - 1) << 14),
        9 << 28 | swizzle << 20 | read_mip << 16 | read_mip << 12 | 0xfac,
        0, (levels - 1) << 4, 0, 0,
    ];
    let read = shader_msl::ImageBinding {
        pc: 0, dim: 5, texture: descriptor.into_iter().map(Const).collect(),
        table: None, table_extent: None, sampler: None, written: false,
        point_taps: false, depth_compare: false, unnormalized: false,
    };
    descriptor[3] = (descriptor[3] & !0xfffff) | write_mip << 16 | write_mip << 12;
    let write = shader_msl::ImageBinding {
        pc: 4, texture: descriptor.into_iter().map(Const).collect(), written: true,
        ..read.clone()
    };
    let mut cache = Cache::default();
    let mut images = cache.prepare(device, &[read.clone(), write], &regions, &[], 0).unwrap().unwrap();
    assert_eq!(images.textures.len(), if read_mip == write_mip { 1 } else { 2 });
    let source = NSString::from_str(r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void image_alias(texture2d_array<uint, access::read> src [[texture(0)]],
                               texture2d_array<uint, access::write> dst [[texture(1)]]) {
            dst.write(src.read(uint2(0), 0) + 5u, uint2(1, 0), 0);
        }
    "#);
    let lib = device.newLibraryWithSource_options_error(&source, Some(&compile_options())).unwrap();
    let f = lib.newFunctionWithName(&NSString::from_str("image_alias")).unwrap();
    let pipe = device.newComputePipelineStateWithFunction_error(&f).unwrap();
    let queue = device.newCommandQueue().unwrap();
    let cmd = queue.commandBuffer().unwrap();
    images.blit(&cmd, false);
    let enc = cmd.computeCommandEncoder().unwrap();
    enc.setComputePipelineState(&pipe);
    unsafe {
        enc.setTexture_atIndex(Some(&images.textures[0].0), 0);
        enc.setTexture_atIndex(Some(&images.textures.last().unwrap().0), 1);
    }
    let one = MTLSize { width: 1, height: 1, depth: 1 };
    enc.dispatchThreadgroups_threadsPerThreadgroup(one, one);
    enc.endEncoding();
    cmd.commit();
    cmd.waitUntilCompleted();
    assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
    images.store(&mut cache, None);
    let offset = layout.offset(write_mip as usize, 0, 1, 0) as usize;
    assert_eq!(unsafe { guest.contents().cast::<u8>().add(offset).cast::<u32>().as_ptr().read() }, 0);

    // Binding the just-written mip with a different pixel format reads the
    // new bytes. Unsigned 32-bit and float32 use the same guest layout.
    descriptor[1] = (descriptor[1] & !(511 << 20)) | 22 << 20;
    let alias = shader_msl::ImageBinding {
        texture: descriptor.into_iter().map(Const).collect(),
        ..read
    };
    let bound = cache.prepare(device, &[alias], &regions, &[], 0).unwrap().unwrap();
    let source = NSString::from_str(r#"
        #include <metal_stdlib>
        using namespace metal;
        kernel void probe(texture2d_array<float, access::read> src [[texture(0)]],
                          device uint* out [[buffer(0)]]) {
            out[0] = as_type<uint>(src.read(uint2(1, 0), 0).x);
        }
    "#);
    let lib = device.newLibraryWithSource_options_error(&source, Some(&compile_options())).unwrap();
    let f = lib.newFunctionWithName(&NSString::from_str("probe")).unwrap();
    let pipe = device.newComputePipelineStateWithFunction_error(&f).unwrap();
    let output = device.newBufferWithLength_options(4, MTLResourceOptions::StorageModeShared).unwrap();
    let cmd = queue.commandBuffer().unwrap();
    bound.blit(&cmd, false);
    let enc = cmd.computeCommandEncoder().unwrap();
    enc.setComputePipelineState(&pipe);
    unsafe {
        enc.setTexture_atIndex(Some(&bound.textures[0].0), 0);
        enc.setBuffer_offset_atIndex(Some(&output), 0, 0);
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(one, one);
    enc.endEncoding();
    cmd.commit();
    cmd.waitUntilCompleted();
    assert_eq!(cmd.status(), MTLCommandBufferStatus::Completed);
    assert_eq!(unsafe { output.contents().cast::<u32>().as_ptr().read() }, 0x3f80_0005);
}

#[cfg(test)]
#[test]
fn borrowed_texture_refreshes_after_cpu_write() {
    borrowed_refresh(false);
}

#[cfg(test)]
#[test]
fn borrowed_texture_keeps_ordered_upload_until_write_watch_changes() {
    borrowed_refresh(true);
}

#[cfg(test)]
fn borrowed_refresh(watch: bool) {
    use rdna::analysis::Prov::Const;
    static GENERATION: AtomicU64 = AtomicU64::new(0);
    const ADDRESS: u64 = 0x10000;

    let gpu = MetalGpu::open(None).expect("Metal device");
    let words = [(ADDRESS >> 8) as u32, (20 << 20) | (3 << 30), 31 | (127 << 14),
        (9 << 28) | (27 << 20), 0, 0, 0, 0];
    let binding = shader_msl::ImageBinding {
        pc: 0, dim: 1, texture: words.into_iter().map(Const).collect(), table: None,
        table_extent: None, sampler: None, written: false, point_taps: false,
        depth_compare: false, unnormalized: false,
    };
    let image = image_view(&gpu.device, words, 1, false, false).unwrap();
    let buffer = |bytes| gpu.device.newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared).unwrap();
    let guest = buffer(image.size as usize);
    let output = buffer(256);
    let mut regions = Regions {
        image_write_watch: watch.then_some(ImageWriteWatch {
            texture_refresh: false,
            stamp: |_, _| Some(GENERATION.load(Ordering::Relaxed)),
            epoch: || GENERATION.load(Ordering::Relaxed),
        }),
        ..Regions::default()
    };
    regions.entries.insert(ADDRESS, Region {
        size: image.size, generation: 1, buffer: guest.clone(), retire: None,
    });
    let mut cache = Cache::default();
    let mut span = Span::new(&gpu, QueueId(0));
    let fill = span.command_buffer(GpuPurpose::CommandProcessor).blitCommandEncoder().unwrap();
    fill.fillBuffer_range_value(&guest, objc2_foundation::NSRange::new(0, guest.length()), 0x32);
    fill.endEncoding();
    span.cp_write(ADDRESS..ADDRESS + image.size);

    let read = |cache: &mut Cache, span: &mut Span, expected: Option<&str>| {
        let bound = cache.prepare_device(span, &gpu.device, std::slice::from_ref(&binding), &regions, &[], 0)
            .unwrap().unwrap();
        assert_eq!(bound.refilled.first().map(|entry| entry.cause), expected);
        bound.blit(span.command_buffer(GpuPurpose::Upload), false);
        let blit = span.command_buffer(GpuPurpose::Draw).blitCommandEncoder().unwrap();
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                bound.texture_for_test(), 0, 0, MTLOrigin { x: 0, y: 0, z: 0 }, size([1, 1, 1]),
                &output, 0, 256, 256,
            );
        }
        blit.endEncoding();
        span.finish("borrowed image probe").unwrap();
        unsafe { output.contents().cast::<u32>().as_ptr().read() }
    };
    assert_eq!(read(&mut cache, &mut span, Some("upload: ordered buffer write")), 0x32323232);
    let on_retire = (!watch).then_some("upload: borrowed refresh");
    assert_eq!(read(&mut cache, &mut span, on_retire), 0x32323232);
    assert_eq!(read(&mut cache, &mut span, None), 0x32323232);
    unsafe { guest.contents().cast::<u32>().as_ptr().write(0x12345678) };
    GENERATION.fetch_add(1, Ordering::Relaxed);
    for _ in 0..8 { cache.next_frame(); }
    let cause = if watch { "upload: borrowed refresh" } else { "upload: guest refresh" };
    assert_eq!(read(&mut cache, &mut span, Some(cause)), 0x12345678);
}

#[cfg(test)]
#[test]
fn cross_queue_image_wait_submits_the_prior_signal() {
    let gpu = MetalGpu::open(None).expect("Metal device");
    let mut first = Span::new(&gpu, QueueId(0));
    let mut second = Span::new(&gpu, QueueId(1));
    first.command_buffer(GpuPurpose::Draw);
    let first_write = first.mark_image_write();
    second.wait_for_image(&first_write).unwrap();
    second.command_buffer(GpuPurpose::Dispatch);
    let second_write = second.mark_image_write();

    first.wait_for_image(&second_write).unwrap();
    assert!(first.cb.is_none());
    assert!(!first.signal_images);
    first.command_buffer(GpuPurpose::Draw);
    let (send, receive) = std::sync::mpsc::channel();
    first.on_complete(Box::new(move || { let _ = send.send(()); }));
    first.submit_buffer();
    second.submit_buffer();
    receive.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
    assert!(first_write.event.signaledValue() >= first_write.value);
    assert!(second_write.event.signaledValue() >= second_write.value);
}
