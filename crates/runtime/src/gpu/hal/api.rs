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
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ViewDim {
    D2,
    D2Array,
    D3,
    Cube,
    CubeArray,
}

/// A view of an image.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ViewDesc {
    pub format: Format,
    pub dim: ViewDim,
    pub swizzle: [Swizzle; 4],
    pub range: super::Subresources,
    /// Read/write in shaders (else sampled).
    pub storage: bool,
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
    /// Sparse (partially resident) buffers and images.
    pub sparse: bool,
}

/// What a backend provides. Associated functions only: a backend's device is a process-wide
/// singleton opened at start-up.
pub trait Backend: Sized + 'static {
    type Buffer: Copy + Eq + std::hash::Hash + Default + std::fmt::Debug + Send + Sync;
    type Memory: Copy + Default + std::fmt::Debug + Send + Sync;
    type Image: Copy + Eq + std::hash::Hash + Default + std::fmt::Debug + Send + Sync;
    type ImageMemory: std::fmt::Debug + Send + Sync;
    type ImageView: Copy + Eq + std::hash::Hash + Default + std::fmt::Debug + Send + Sync;
    type Sampler: Copy + Eq + std::hash::Hash + Default + std::fmt::Debug + Send + Sync;

    fn caps() -> Caps;
    fn format_caps(f: Format) -> FormatCaps;

    // ---- buffers ----
    fn create_buffer(size: u64, usage: BufUsage, placement: Placement) -> Result<OwnedBuffer<Self>, String>;
    /// Guest memory [ptr, ptr+size) as a buffer in place (page aligned): the GPU uses the
    /// game's pages directly. Has a GPU address.
    fn import_guest(ptr: u64, size: u64, usage: BufUsage) -> Result<OwnedBuffer<Self>, String>;
    fn destroy_buffer(b: OwnedBuffer<Self>);

    // ---- images ----
    /// `system_first`: the caller prefers host memory for it (a fallback the backend may ignore).
    fn create_image(d: &ImageDesc, system_first: bool) -> Result<(Self::Image, Self::ImageMemory), String>;
    fn destroy_image(image: Self::Image, memory: Self::ImageMemory);
    fn create_view(image: Self::Image, d: &ViewDesc) -> Result<Self::ImageView, String>;
    fn destroy_view(v: Self::ImageView);
    fn create_sampler(d: &SamplerDesc) -> Result<Self::Sampler, String>;
}
