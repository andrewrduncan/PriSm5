//! The backend contract: what every backend provides, checked by the compiler (`Backend`).
//!
//! The core reaches the selected backend through `hal::B` (`<hal::B as Backend>::...`). Handles
//! are small `Copy` values; the null handle is `Default`. Resource constructors return owned
//! values that the core gives back to `destroy_*`.
//!
//! Areas move onto the contract one at a time (docs/gpu-backends.md); this is the resource part
//! (buffers, guest memory imports, images, views, samplers) and format capabilities.

use super::{Format, SamplerDesc, Swizzle};


flag_set! {
    /// How a buffer is used.
    BufUsage {
        STORAGE = 0,
        UNIFORM = 1,
        INDEX = 2,
        INDIRECT = 3,
        TRANSFER_SRC = 4,
        TRANSFER_DST = 5,
        /// Shaders reach it by GPU address (`buffer_address`).
        ADDRESS = 6,
        /// Holds the dwords `begin_conditional` looks at (`conditional`).
        PREDICATE = 7,
    }
}

flag_set! {
    /// How an image is used.
    ImageUsage {
        SAMPLED = 0,
        STORAGE = 1,
        COLOR_TARGET = 2,
        DEPTH_TARGET = 3,
        TRANSFER_SRC = 4,
        TRANSFER_DST = 5,
    }
}

flag_set! {
    /// What a format supports on this device (optimal tiling).
    FormatCaps {
        SAMPLED = 0,
        STORAGE = 1,
        COLOR_TARGET = 2,
        DEPTH_TARGET = 3,
        /// Sampled with linear filtering.
        FILTER_LINEAR = 4,
        /// Depth-compare sampling.
        DEPTH_COMPARE = 5,
    }
}

/// Where a buffer's memory lives.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Placement {
    /// GPU memory, not mapped.
    Device,
    /// GPU memory with a GPU address (`buffer_address`).
    DeviceAddressed,
    /// Host memory, coherent, persistently mapped (cached for reads where available).
    Host,
    /// GPU memory the host maps (resizable BAR), persistently mapped.
    Bar,
    /// Memory the host writes and the GPU reads (uploads), persistently mapped.
    Upload,
}

/// A buffer and the memory behind it.
#[derive(Clone, Copy, Debug)]
pub struct OwnedBuffer<B: Backend> {
    pub buffer: B::Buffer,
    pub memory: B::Memory,
    /// The mapping (host-visible placements), else null.
    pub ptr: *mut u8,
    /// The GPU address (addressed placements and imports), else 0.
    pub address: u64,
    pub size: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ImageDim {
    D2,
    D3,
}

/// The use that caused the guest cache allocation; its supported usage flags
/// still cover later translated binds of the same image.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GuestImageUse {
    Target,
    Texture,
    Storage,
    /// To leave video memory: made in system memory or not at all, also where a slab has room.
    MovedOut,
    /// A texture that changes its place in video memory: made in free room the slabs have, or not
    /// at all.
    Moved,
}

/// An image: always optimally tiled and single-sampled.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ImageDesc {
    pub format: Format,
    pub dim: ImageDim,
    pub width: u32,
    pub height: u32,
    /// Depth (3D) or array layers (2D; cube faces in sixes when `cube`).
    pub depth_or_layers: u32,
    pub levels: u32,
    pub usage: ImageUsage,
    /// Viewable as a cube (2D, layers a multiple of six).
    pub cube: bool,
    /// Viewable in other formats of the same texel size (colour formats).
    pub mutable_format: bool,
    /// A block-compressed image whose blocks are also stored through views of their size, a texel a
    /// block (`Images::placed`).
    pub block_views: bool,
    /// Samples a texel (1; 2/4/8 for a multisampled target, one level, `tune msaa_real`).
    pub samples: u8,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ViewDim {
    D2,
    D2Array,
    D3,
    Cube,
    CubeArray,
}

/// What a view is used for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ViewUsage {
    Sampled,
    /// Read/write in shaders.
    Storage,
    ColorTarget,
    /// Whatever the image allows (depth targets, placeholder views).
    Any,
}

/// A view of an image.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ViewDesc {
    pub format: Format,
    pub dim: ViewDim,
    pub swizzle: [Swizzle; 4],
    pub range: super::Subresources,
    pub usage: ViewUsage,
    /// Sampling never uses levels below this (`Caps::view_min_lod`; 0: none).
    pub min_lod: f32,
}

/// What the device offers that the core chooses by.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Caps {
    pub device_addresses: bool,
    /// MIRROR_CLAMP_TO_EDGE sampling.
    pub mirror_clamp: bool,
    /// Per-view minimum LOD (`ViewDesc::min_lod`).
    pub view_min_lod: bool,
    /// Sparse (partially resident) buffers: the residency mirror (`gpu::resident`).
    pub sparse: bool,
    /// A sparse buffer's pages without memory read as 0, and stores to them are dropped.
    pub sparse_zeros: bool,
    /// Timestamp queries reset from the host (`GpuBackend::host_reset_queries`).
    pub host_query_reset: bool,
    /// Draw parameters in shaders (base vertex and instance, draw index).
    pub draw_parameters: bool,
    /// The largest uniform buffer range a shader binds, bytes.
    pub max_uniform_range: u64,
    /// Out-of-bounds buffer loads read zero and null descriptors are allowed (robustness2):
    /// translations may leave their own bounds checks out.
    pub robust_null: bool,
    /// An image slot a shader writes may be bound with no image: its stores are dropped and its
    /// loads read zero (no promise about buffers, unlike `robust_null`).
    pub null_images: bool,
    /// Fragment shaders read per-vertex values (barycentrics) natively.
    pub barycentric: bool,
    /// Without native barycentrics, a generated stage passes the three vertices' values (a
    /// geometry stage on Vulkan, a mesh stage on Metal).
    pub bary_gs: bool,
    /// ... through tessellation stages instead (MoltenVK, which has no geometry stages).
    pub bary_tess: bool,
    /// The most bindings a pushed set holds (larger sets are allocated and written).
    pub max_push_bindings: u32,
    /// Indirect draws with a GPU-written count.
    pub draw_indirect_count: bool,
    /// Mesh stages (`draw_mesh_tasks`): NGG primitive shaders that make their own primitives.
    pub mesh_shader: bool,
    /// Storage buffer binding offsets are multiples of this, bytes.
    pub min_storage_align: u64,
    /// Pipelines come back from stored binaries (VK_KHR_pipeline_binary).
    pub pipeline_binaries: bool,
    /// Guest memory imports start and end on multiples of this, bytes.
    pub import_align: u64,
    /// Uniform buffer binding offsets are multiples of this, bytes.
    pub min_uniform_align: u64,
    /// The API's validation is on (its messages name what was being made, `vk::creating`).
    pub validation: bool,
    /// The most timestamps one query pool holds (Metal's counter heaps: 4096; Vulkan: no
    /// limit of its own).
    pub max_queries: u32,
    /// The most workgroup (threadgroup) memory a compute program declares, bytes: programs
    /// whose LDS is over it hold LDS in device memory (`rdna::translate::Spec::lds_device`).
    pub max_workgroup_bytes: u64,
    /// Pipelines clamp fragment depth to the viewport's range while still clipping at the near
    /// and far planes (`GfxBuild::viewport_clamp`; Vulkan: VK_EXT_depth_clip_enable).
    pub viewport_clamp: bool,
    /// A batch ended early costs little: the front end sends its open batch to a GPU about to
    /// run out of work (`exec::feed_after`). Vulkan: some 20 us. Not Metal, where each command
    /// buffer starts behind all earlier work on the queue and beginning and submitting one costs
    /// the recording thread ~65 us under Rosetta: Demon's Souls ran 2-3 ms more GPU time a frame
    /// with the feeding on (2026-12-18: 24.2/21.7 fps vs 25.2-25.9 without).
    pub cheap_batches: bool,
    /// The CPU and the GPU share one memory (Apple silicon; an integrated GPU): the GPU reads
    /// guest memory through an import as fast as from its own buffers, so the core reads it in
    /// place instead of copying it first (`Images::upload_gpu`). Decided once with the device.
    /// Off where guest memory is across a bus from the GPU (a discrete GPU), where one copy on
    /// the copy queue beats the detiling's scattered reads over it.
    pub shared_memory: bool,
}

/// How shaders are translated for the device (chosen when it opened; readable before that, as
/// the defaults).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Translation {
    /// Translations declare maximal reconvergence (the device honours it).
    pub max_reconvergence: bool,
    /// Float widths whose NaN, infinity and signed zero translations declare preserved (bit 0:
    /// 16, bit 1: 32, bit 2: 64; only with bit 1 is preservation on).
    pub nan_preserve_widths: u32,
    /// Partitioned subgroup operations (NV_shader_subgroup_partitioned).
    pub subgroup_partitioned: bool,
    /// The subgroup modes were checked on this device (`vk::subgroup_modes_checked`).
    pub subgroup_modes_checked: bool,
    /// Compute pipelines can run in subgroups of 64 lanes, each a wave, with maximal
    /// reconvergence (`rdna::translate::Spec::wave_sg64`).
    pub wave64_compute: bool,
    /// Compute pipelines run in subgroups of exactly 32 lanes, each 32 consecutive invocations
    /// of the workgroup, with ballots and shuffles (Metal's SIMD groups; Vulkan where compute is
    /// required 32 lanes or the device has no other size). Decided once with the device; the
    /// translator then runs a wave64 that needs whole masks as a pair of them where 64 is
    /// missing (`rdna::translate::Spec::pair_waves`).
    pub compute_subgroups32: bool,
    /// Pixel programs can run as ordered critical sections (`rdna::translate::Spec::pops_interlock`).
    pub pixel_interlock: bool,
    /// The device runs the console's ray-node test as its own instruction, on nodes in the
    /// console's format (`rdna::translate::Spec::bvh_hw`).
    pub bvh_intersect_ray: bool,
}

impl Translation {
    /// NaN, infinity and signed-zero preservation is declared (32-bit floats).
    pub fn nan_preserve(&self) -> bool {
        self.nan_preserve_widths & 2 != 0
    }
}

/// Which device and driver: what compiled pipelines and prepared stores are valid for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Identity {
    pub name: String,
    pub driver: u64,
    /// The driver's pipeline-cache identity (stores of another are stale).
    pub cache_uuid: [u8; 16],
}

/// What a backend provides. Associated functions only: a backend's device is a process-wide
/// singleton opened at start-up.
pub trait Backend: Sized + 'static {
    type Buffer: Copy + Eq + std::hash::Hash + Default + std::fmt::Debug + Send + Sync;
    /// A buffer's memory, freed with it. Not an identity: on Metal it is empty (resources own
    /// their memory), so the core keys anything per buffer by the `Buffer`.
    type Memory: Copy + Default + std::fmt::Debug + Send + Sync;
    type Image: Copy + Eq + std::hash::Hash + Default + std::fmt::Debug + Send + Sync;
    type ImageMemory: std::fmt::Debug + Send + Sync;
    type ImageView: Copy + Eq + std::hash::Hash + Default + std::fmt::Debug + Send + Sync;
    type Sampler: Copy + Eq + std::hash::Hash + Default + std::fmt::Debug + Send + Sync;

    /// Opens the device (idempotent): before anything else is made.
    fn init() -> Result<(), String>;
    /// Whether the device is open.
    fn ready() -> bool;
    fn identity() -> Identity;
    fn caps() -> Caps;
    /// The translation choices (no device needed: before it opens, the defaults).
    fn translation() -> Translation;
    fn format_caps(f: Format) -> FormatCaps;

    // ---- buffers ----
    /// A new buffer reads as zero until written, in every placement (as on the console; titles
    /// rely on it for buffers they never clear).
    fn create_buffer(size: u64, usage: BufUsage, placement: Placement) -> Result<OwnedBuffer<Self>, String>;
    /// Guest memory [ptr, ptr+size) as a buffer in place (page aligned): the GPU uses the
    /// game's pages directly. Has a GPU address.
    fn import_guest(ptr: u64, size: u64, usage: BufUsage) -> Result<OwnedBuffer<Self>, String>;
    /// [offset, offset+size) of an imported buffer (`import_guest`, or one of these) as a buffer
    /// of its own over the same memory, at the same GPU addresses; the memory is freed with the
    /// last buffer over it (`destroy_buffer` of each, with the memory they return). Backends that
    /// cannot refuse it (the caller imports those pages again instead).
    fn sub_buffer(buffer: Self::Buffer, memory: Self::Memory, offset: u64, size: u64) -> Result<OwnedBuffer<Self>, String> {
        let _ = (buffer, memory, offset, size);
        Err("pieces of an import are not offered here".into())
    }
    /// Uses only `b.buffer` and `b.memory` (the core keeps those two and frees with them).
    fn destroy_buffer(b: OwnedBuffer<Self>);
    /// The GPU address of an addressed buffer (addressed placement, ADDRESS usage, imports); 0
    /// otherwise.
    fn buffer_address(b: Self::Buffer) -> u64;

    // ---- images ----
    /// `system_first`: the caller prefers host memory for it (a fallback the backend may ignore).
    /// The image, its memory and the memory's size in bytes. A new image reads as zero in every
    /// level, layer and plane until written (as on the console: titles read history and volume
    /// images before their first write; GPU memory reused without clearing showed old contents,
    /// e.g. half floats reading as infinity). The backend clears it before any work that can use it.
    fn create_image(d: &ImageDesc, system_first: bool) -> Result<(Self::Image, Self::ImageMemory, u64), String>;
    /// Guest cache images may use backend-specific shared backing when opted in.
    fn create_guest_image(d: &ImageDesc, system_first: bool, _purpose: GuestImageUse) -> Result<(Self::Image, Self::ImageMemory, u64), String> {
        Self::create_image(d, system_first)
    }
    fn destroy_image(image: Self::Image, memory: Self::ImageMemory);
    /// Whether an image's memory is system memory the GPU reaches over the bus (a texture moved
    /// out of video memory under pressure); false where there is one pool.
    fn in_system(memory: &Self::ImageMemory) -> bool;
    /// Whether an image's memory is an allocation of its own, no range of a slab (status lines).
    fn own_memory(_memory: &Self::ImageMemory) -> bool {
        false
    }
    /// Whether `set_purgeable` does anything (the image cache parks cold textures by default only
    /// then: `images::purgeable`).
    const PURGEABLE: bool = false;
    /// An image's memory made purgeable (`volatile`: the OS may discard its contents under memory
    /// pressure; it still counts in the footprint until the OS takes it) or kept again. Kept again: Some(false) when
    /// its contents were discarded meanwhile. None: not supported (nothing changed).
    fn set_purgeable(_image: Self::Image, _volatile: bool) -> Option<bool> {
        None
    }
    /// Whether a purgeable image's contents were discarded (state unchanged). None: not supported.
    fn purged(_image: Self::Image) -> Option<bool> {
        None
    }
    fn create_view(image: Self::Image, d: &ViewDesc) -> Result<Self::ImageView, String>;
    fn destroy_view(v: Self::ImageView);
    fn create_sampler(d: &SamplerDesc) -> Result<Self::Sampler, String>;
    fn destroy_sampler(s: Self::Sampler);
}

// ---- the selected backend's handles and resource calls, in the shapes the core uses ----------

pub type Buffer = <super::B as Backend>::Buffer;
pub type Memory = <super::B as Backend>::Memory;
pub type Image = <super::B as Backend>::Image;
pub type ImageMemory = <super::B as Backend>::ImageMemory;
pub type ImageView = <super::B as Backend>::ImageView;
pub type Sampler = <super::B as Backend>::Sampler;

/// A GPU-only buffer.
#[track_caller]
pub fn device_buffer(size: u64, usage: BufUsage) -> Result<(Buffer, Memory), String> {
    let b = super::B::create_buffer(size, usage, Placement::Device)?;
    Ok((b.buffer, b.memory))
}

/// A GPU-only buffer with a GPU address (0 without device addresses).
#[track_caller]
pub fn device_buffer_addressed(size: u64, usage: BufUsage) -> Result<(Buffer, Memory, u64), String> {
    let b = super::B::create_buffer(size, usage, Placement::DeviceAddressed)?;
    Ok((b.buffer, b.memory, b.address))
}

/// A host buffer, persistently mapped.
#[track_caller]
pub fn host_buffer(size: u64, usage: BufUsage) -> Result<(Buffer, Memory, *mut u8), String> {
    let b = super::B::create_buffer(size, usage, Placement::Host)?;
    Ok((b.buffer, b.memory, b.ptr))
}

/// A host-mapped GPU buffer (resizable BAR), persistently mapped.
#[track_caller]
pub fn bar_buffer(size: u64, usage: BufUsage) -> Result<(Buffer, Memory, *mut u8), String> {
    let b = super::B::create_buffer(size, usage, Placement::Bar)?;
    Ok((b.buffer, b.memory, b.ptr))
}

/// An upload buffer (the host writes, the GPU reads), persistently mapped.
#[track_caller]
pub fn upload_buffer(size: u64, usage: BufUsage) -> Result<(Buffer, Memory, *mut u8), String> {
    let b = super::B::create_buffer(size, usage, Placement::Upload)?;
    Ok((b.buffer, b.memory, b.ptr))
}

/// Guest memory [ptr, ptr+size) as a buffer in place; the third value is its GPU address.
#[track_caller]
pub fn import_guest(ptr: u64, size: u64, usage: BufUsage) -> Result<(Buffer, Memory, u64), String> {
    let b = super::B::import_guest(ptr, size, usage)?;
    Ok((b.buffer, b.memory, b.address))
}

/// [offset, offset+size) of an imported buffer as a buffer of its own over the same memory
/// (`Backend::sub_buffer`): its buffer, memory (freed with `free_buffer` as any) and GPU address.
pub fn sub_buffer(buffer: Buffer, memory: Memory, offset: u64, size: u64) -> Result<(Buffer, Memory, u64), String> {
    let b = super::B::sub_buffer(buffer, memory, offset, size)?;
    Ok((b.buffer, b.memory, b.address))
}

/// What the device offers (`Backend::caps`), fixed once the device is open (cached then).
#[inline]
pub fn caps() -> Caps {
    static CAPS: std::sync::OnceLock<Caps> = std::sync::OnceLock::new();
    match CAPS.get() {
        Some(c) => *c,
        None if super::B::ready() => *CAPS.get_or_init(super::B::caps),
        None => super::B::caps(),
    }
}

/// Opens the GPU device (`Backend::init`).
pub fn init() -> Result<(), String> {
    // (Pages are flagged as held by the mirror only with front end 2: without it translations
    // leave the mirror out, `rdna::translate::set_mirror_pages`.)
    rdna::translate::set_mirror_pages(crate::gpu::fe2::wanted());
    // (Diagnosis: lookups through the guest page table counted by chunk, `pagetable::count_lookups`.)
    rdna::translate::set_pt_count(std::env::var("DS_PT_COUNT").ok().as_deref() == Some("1"));
    super::B::init()
}

/// Whether the GPU device is open.
pub fn ready() -> bool {
    super::B::ready()
}

pub fn identity() -> Identity {
    super::B::identity()
}

#[inline]
pub fn translation() -> Translation {
    super::B::translation()
}

/// Frees a buffer made by any of the above. A mapped buffer's mapping goes with it (Vulkan
/// unmaps memory implicitly when it is freed), so callers never unmap first.
pub fn free_buffer(buffer: Buffer, memory: Memory) {
    super::B::destroy_buffer(OwnedBuffer { buffer, memory, ptr: std::ptr::null_mut(), address: 0, size: 0 });
}

/// `device_buffer` as on a card without room: in system memory where the backend has that (tests).
#[track_caller]
pub fn device_buffer_in_system(size: u64, usage: BufUsage) -> Result<(Buffer, Memory), String> {
    #[cfg(gpu_vulkan)]
    let _full = crate::gpu::vk::AsFull::new();
    device_buffer(size, usage)
}

/// Whether a buffer asked for in video memory got system memory, that being full (`free_buffer`'s
/// `memory`). Only the Vulkan backend places one so.
pub fn buffer_in_system(memory: &Memory) -> bool {
    #[cfg(gpu_vulkan)]
    return crate::gpu::vk::buffer_in_system(*memory);
    #[cfg(not(gpu_vulkan))]
    {
        let _ = memory;
        false
    }
}

pub fn buffer_address(buffer: Buffer) -> u64 {
    super::B::buffer_address(buffer)
}
