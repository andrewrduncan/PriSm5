//! `hal::Backend` on Metal: buffers, guest memory imports, textures, texture views and samplers.
//!
//! **Device.** One process-wide `device::Device`, opened on first use (`device`).
//!
//! **Handles.** A Metal object is a reference-counted Objective-C object, and the contract wants
//! `Copy` handles, so objects live in handle tables (`Table`) and a handle is a 64-bit id: the
//! slot index + 1 in the low half, the slot's generation in the high half (0 is the null handle).
//! A table is a fixed array of lazily allocated chunks of slots that are never freed or moved;
//! a lookup is two loads and a generation compare, without a lock. Creating and destroying take a
//! mutex over the free list (cold paths). Next to its object each slot keeps two words of plain
//! data the hot paths need without touching the object: GPU addresses, `gpuResourceID`s, image
//! shape, a sampler's shader LOD bias. A stale handle (destroyed, slot reused) fails the
//! generation check. As with Vulkan handles, the core never destroys a handle while another thread
//! uses it; the unsafe object accessors (`buffer_object` ...) rely on that.
//!
//! **Residency.** Every buffer and texture joins the device's residency set when made and leaves
//! it when destroyed (views share their parent's allocation and do not join). Changes are batched:
//! the set is committed by `commit_residency`, which the submission path calls before it commits
//! command buffers (cheap when nothing changed), and by a thread of its own ahead of that. A destroyed
//! allocation is kept alive until the commit that drops it from the set.
//!
//! **Storage.** Apple silicon has one memory pool. `Device`/`DeviceAddressed` buffers are private
//! (the GPU may compress and lay them out freely); `Host`/`Bar`/`Upload` are shared and mapped
//! (`contents`). All shared buffers use the default (cached) CPU mode: on Apple silicon the
//! caches are coherent with the GPU, and write-combined memory would make the core's occasional
//! reads of BAR and upload memory slow for no gain. Resources are untracked (Metal 4 orders
//! nothing for us; the core's barriers do). Textures are private.
//!
//! **Guest imports.** A no-copy shared `MTLBuffer` over the guest's pages
//! (`newBufferWithBytesNoCopy`, no deallocator: the guest owns the memory). Metal wants the
//! pointer and length aligned to the process's page size (`import_align`): 4 KiB for the x86_64
//! game under Rosetta 2, although the hardware page is 16 KiB. Measured: Metal takes 4 KiB-aligned
//! ranges there that start inside a 16 KiB page and end mid-page, and the GPU reads and writes
//! exactly those bytes (`import_alignment_is_the_process_page`); natively (arm64) the page is
//! 16 KiB. (macOS 26 in fact takes any alignment, down to 16 bytes, and the GPU addresses the
//! bytes correctly, API validation included; the backend keeps to the documented page rule.)

use super::device::Device;
use super::format::{Substitute, pixel_format};
use super::state;
use crate::gpu::hal::{
    Aspects, Backend, BufUsage, Caps, Format, FormatCaps, ImageDesc, ImageDim, ImageUsage, OwnedBuffer, Placement, SamplerDesc, Subresources, Swizzle, ViewDesc, ViewDim, ViewUsage,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLAllocation, MTLBuffer, MTLDevice, MTLHazardTrackingMode, MTLPixelFormat, MTLPurgeableState, MTLResidencySet, MTLResource, MTLResourceOptions, MTLSamplerState, MTLStorageMode, MTLTexture, MTLTextureDescriptor,
    MTLTextureSwizzleChannels, MTLTextureType, MTLTextureUsage,
};
use std::ffi::c_void;
use std::ptr::{NonNull, null_mut};
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// The Metal backend (`hal::Backend`).
pub struct Metal;

/// The process-wide device. Panics when there is no usable Metal 4 GPU: the backend is chosen at
/// compile time, so without one nothing can render.
pub fn device() -> &'static Device {
    match try_device() {
        Ok(d) => d,
        Err(e) => panic!("Metal backend: {e}"),
    }
}

static DEVICE: OnceLock<Result<Device, String>> = OnceLock::new();

/// The process-wide device, opened on first use.
pub fn try_device() -> Result<&'static Device, String> {
    DEVICE.get_or_init(Device::new).as_ref().map_err(|e| e.clone())
}

/// Pointer and length alignment `import_guest` needs: the process's page size (module docs).
pub fn import_align() -> u64 {
    static PAGE: OnceLock<u64> = OnceLock::new();
    *PAGE.get_or_init(|| unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64)
}

// ---- handle tables ---------------------------------------------------------------------------

const CHUNK_BITS: u32 = 12;
const CHUNK: usize = 1 << CHUNK_BITS;
/// 4 Mi slots per table.
const CHUNKS: usize = 1024;

/// What a table owns per slot: a retained Metal object, or a boxed Rust value.
pub trait Owned: Sized {
    type Target;
    fn into_raw(self) -> *mut Self::Target;
    /// # Safety
    /// `p` came from `into_raw` and is taken back once.
    unsafe fn from_raw(p: *mut Self::Target) -> Self;
}

impl<P: ?Sized + 'static> Owned for Retained<ProtocolObject<P>> {
    type Target = ProtocolObject<P>;
    fn into_raw(self) -> *mut ProtocolObject<P> {
        Retained::into_raw(self)
    }
    unsafe fn from_raw(p: *mut ProtocolObject<P>) -> Self {
        unsafe { Retained::from_raw(p) }.unwrap()
    }
}

impl<T> Owned for Box<T> {
    type Target = T;
    fn into_raw(self) -> *mut T {
        Box::into_raw(self)
    }
    unsafe fn from_raw(p: *mut T) -> Self {
        unsafe { Box::from_raw(p) }
    }
}

/// A retained Metal object.
pub type Mtl<P> = Retained<ProtocolObject<P>>;

struct Slot<T> {
    /// The value (owned), null when free.
    obj: AtomicPtr<T>,
    /// Bumped on every free; part of the handle.
    generation: AtomicU32,
    /// Plain data kept next to the object (per table, see the users).
    meta: [AtomicU64; 2],
}

/// Values of one kind behind 64-bit ids (module docs).
pub struct Table<O: Owned> {
    chunks: [OnceLock<Box<[Slot<O::Target>]>>; CHUNKS],
    /// Free slot indices, and the next never-used index.
    free: Mutex<(Vec<u32>, u32)>,
    live: AtomicUsize,
}

impl<O: Owned> Table<O> {
    pub const fn new() -> Self {
        Self { chunks: [const { OnceLock::new() }; CHUNKS], free: Mutex::new((Vec::new(), 0)), live: AtomicUsize::new(0) }
    }

    fn new_chunk() -> Box<[Slot<O::Target>]> {
        (0..CHUNK).map(|_| Slot { obj: AtomicPtr::new(null_mut()), generation: AtomicU32::new(0), meta: [AtomicU64::new(0), AtomicU64::new(0)] }).collect()
    }

    #[inline]
    fn lookup(&self, id: u64) -> Option<&Slot<O::Target>> {
        let i = (id as u32).checked_sub(1)?;
        let chunk = self.chunks.get((i >> CHUNK_BITS) as usize)?.get()?;
        let s = &chunk[i as usize & (CHUNK - 1)];
        (s.generation.load(Ordering::Acquire) == (id >> 32) as u32).then_some(s)
    }

    /// Stores `obj`; its id. Gives the value back when the table is full.
    pub(crate) fn insert(&self, obj: O, meta: [u64; 2]) -> Result<u64, O> {
        let i = {
            let mut f = self.free.lock().unwrap();
            match f.0.pop() {
                Some(i) => i,
                None if (f.1 as usize) < CHUNK * CHUNKS => {
                    f.1 += 1;
                    f.1 - 1
                }
                None => return Err(obj),
            }
        };
        let s = &self.chunks[(i >> CHUNK_BITS) as usize].get_or_init(Self::new_chunk)[i as usize & (CHUNK - 1)];
        s.meta[0].store(meta[0], Ordering::Relaxed);
        s.meta[1].store(meta[1], Ordering::Relaxed);
        s.obj.store(obj.into_raw(), Ordering::Release);
        self.live.fetch_add(1, Ordering::Relaxed);
        Ok(((s.generation.load(Ordering::Relaxed) as u64) << 32) | (i as u64 + 1))
    }

    /// Takes the value out; None for the null handle or a stale one.
    pub(crate) fn remove(&self, id: u64) -> Option<O> {
        let s = self.lookup(id)?;
        let p = s.obj.swap(null_mut(), Ordering::AcqRel);
        if p.is_null() {
            return None;
        }
        s.generation.fetch_add(1, Ordering::Release);
        self.free.lock().unwrap().0.push(id as u32 - 1);
        self.live.fetch_sub(1, Ordering::Relaxed);
        // SAFETY: `insert` stored an owned value, and the swap took it out exactly once.
        Some(unsafe { O::from_raw(p) })
    }

    /// The slot's plain data; None for the null handle or a stale one.
    #[inline]
    pub(crate) fn meta(&self, id: u64) -> Option<[u64; 2]> {
        let s = self.lookup(id)?;
        if s.obj.load(Ordering::Acquire).is_null() {
            return None;
        }
        Some([s.meta[0].load(Ordering::Relaxed), s.meta[1].load(Ordering::Relaxed)])
    }

    /// The value.
    ///
    /// # Safety
    /// The handle must not be destroyed while the reference is used.
    #[inline]
    pub(crate) unsafe fn object(&'static self, id: u64) -> Option<&'static O::Target> {
        let p = self.lookup(id)?.obj.load(Ordering::Acquire);
        // SAFETY: non-null slots hold a live value until `remove` (caller's contract).
        unsafe { p.as_ref() }
    }

    /// Live values.
    pub fn len(&self) -> usize {
        self.live.load(Ordering::Relaxed)
    }
}

macro_rules! handle {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Debug)]
        pub struct $name(u64);
        impl $name {
            pub const NULL: Self = Self(0);
            pub const fn is_null(self) -> bool {
                self.0 == 0
            }
            /// The raw id (slot + 1, generation in the high half).
            pub const fn raw(self) -> u64 {
                self.0
            }
        }
        impl crate::gpu::hal::AsRaw for $name {
            fn as_raw(self) -> u64 {
                self.0
            }
            fn from_raw(raw: u64) -> Self {
                Self(raw)
            }
        }
    };
}

handle!(
    /// A buffer (meta: GPU address, mapping | 1 when the address is the contract's).
    Buffer
);
handle!(
    /// A texture (meta: `gpuResourceID`, `ImageInfo`).
    Image
);
handle!(
    /// A texture view (meta: `gpuResourceID`, the image's id).
    ImageView
);
handle!(
    /// A sampler (meta: `gpuResourceID`, shader LOD bias as f32 bits).
    Sampler
);

/// Large images let go, kept for a moment for the next ones of the same shape (`tune
/// image_keep_mib`): a title that moves its render targets has each made again at another address,
/// and new ones of 32 to 64 MiB each took gigabytes the system had to find and wire at once (STAR
/// WARS: Galactic Racer, 2026-12-28). They stay in the residency set.
struct Spare {
    shape: Shape,
    tex: Mtl<dyn MTLTexture>,
    bytes: u64,
    since: std::time::Instant,
}
unsafe impl Send for Spare {}

/// What makes two textures interchangeable: format, type, width, height, depth, slices, levels,
/// usage.
type Shape = [usize; 8];

fn shape_of(t: &ProtocolObject<dyn MTLTexture>) -> Shape {
    [t.pixelFormat().0, t.textureType().0, t.width(), t.height(), t.depth(), t.arrayLength(), t.mipmapLevelCount(), t.usage().0]
}

static SPARES: Mutex<Vec<Spare>> = Mutex::new(Vec::new());
/// How many there are, read without the lock.
static SPARES_N: AtomicUsize = AtomicUsize::new(0);
/// Those kept at some time, those given out again.
static SPARES_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The least bytes of an image worth keeping, and for how long.
const SPARE_FROM: u64 = 8 << 20;
const SPARE_FOR: std::time::Duration = std::time::Duration::from_secs(2);

/// Keeps `tex`, which the GPU is done with, or gives it back.
fn spare_keep(tex: Mtl<dyn MTLTexture>) -> Option<Mtl<dyn MTLTexture>> {
    spare_keep_within(tex, crate::gpu::tune::image_keep_mib() << 20)
}

/// `spare_keep` with at most `most` bytes kept.
fn spare_keep_within(tex: Mtl<dyn MTLTexture>, most: u64) -> Option<Mtl<dyn MTLTexture>> {
    let bytes = MTLResource::allocatedSize(&*tex) as u64;
    // (Not one the system may have taken the memory of, or that a clear still writes.)
    if bytes < SPARE_FROM || bytes > most || tex.setPurgeableState(MTLPurgeableState::KeepCurrent) != MTLPurgeableState::NonVolatile || gpu::zeroing_pending(&tex) {
        return Some(tex);
    }
    let mut out = Vec::new();
    {
        let mut v = SPARES.lock().unwrap();
        let mut held: u64 = v.iter().map(|s| s.bytes).sum();
        // (The oldest make room.)
        while held + bytes > most {
            let s = v.remove(0);
            held -= s.bytes;
            out.push(s.tex);
        }
        v.push(Spare { shape: shape_of(&tex), tex, bytes, since: std::time::Instant::now() });
        SPARES_N.store(v.len(), Ordering::Relaxed);
    }
    SPARES_STATS[0].fetch_add(1, Ordering::Relaxed);
    out.into_iter().for_each(gpu::remove_after_zeroing);
    None
}

/// A kept image of this shape (the one let go last).
fn spare_take(shape: &Shape) -> Option<Mtl<dyn MTLTexture>> {
    if SPARES_N.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let mut v = SPARES.lock().unwrap();
    let s = v.iter().rposition(|s| s.shape == *shape).map(|i| v.remove(i))?;
    SPARES_N.store(v.len(), Ordering::Relaxed);
    SPARES_STATS[1].fetch_add(1, Ordering::Relaxed);
    Some(s.tex)
}

/// Lets go of those kept for `SPARE_FOR` (at each submission; it takes the clears' lock, so never
/// from `commit_residency`, which `gpu::flush_zeroing` calls under it).
fn spares_aged() {
    if SPARES_N.load(Ordering::Relaxed) == 0 {
        return;
    }
    let out: Vec<Spare> = {
        let Ok(mut v) = SPARES.try_lock() else { return };
        let n = v.iter().take_while(|s| s.since.elapsed() >= SPARE_FOR).count();
        let out = v.drain(..n).collect();
        SPARES_N.store(v.len(), Ordering::Relaxed);
        out
    };
    out.into_iter().for_each(|s| gpu::remove_after_zeroing(s.tex));
}

/// The memory of a buffer or image: Metal resources own theirs, so a token with nothing in it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct NoMemory;

static BUFFERS: Table<Mtl<dyn MTLBuffer>> = Table::new();
static IMAGES: Table<Mtl<dyn MTLTexture>> = Table::new();
static VIEWS: Table<Mtl<dyn MTLTexture>> = Table::new();
static SAMPLERS: Table<Mtl<dyn MTLSamplerState>> = Table::new();

/// What a view needs to know about its image (an image slot's second word).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct ImageInfo {
    format: Format,
    ty: MTLTextureType,
    levels: u32,
    /// Array slices (cube faces count one each; 1 for 3D).
    layers: u32,
}

impl ImageInfo {
    fn pack(self) -> u64 {
        (self.format.as_raw() as u16 as u64) | ((self.ty.0 as u8 as u64) << 16) | ((self.levels as u16 as u64) << 32) | ((self.layers as u16 as u64) << 48)
    }
    fn unpack(v: u64) -> Self {
        ImageInfo { format: Format::from_raw(v as u16 as i32), ty: MTLTextureType((v >> 16) as u8 as usize), levels: (v >> 32) as u16 as u32, layers: (v >> 48) as u16 as u32 }
    }
}

// ---- residency -------------------------------------------------------------------------------

/// An allocation, held until the set lets go of it. (Metal resources may be released on any thread.)
struct Resident(Retained<ProtocolObject<dyn MTLAllocation>>);
unsafe impl Send for Resident {}

/// What joins (true) and leaves the residency set with the next commit, in order. A list of its own:
/// a commit makes the new memory resident, which takes milliseconds with a camera cut's textures,
/// and whoever made an image meanwhile waited for it with the image cache locked (NBA 2K27,
/// 2026-12-28).
static CHANGES: Mutex<Vec<(bool, Resident)>> = Mutex::new(Vec::new());
/// Held while changes are taken and committed.
static COMMIT: Mutex<()> = Mutex::new(());
/// Changes at which the committing thread is woken: the submission that needs them finds less to do.
const AHEAD: usize = 4;
/// [commits, ns, the longest ns] by the submissions, and by the committing thread.
static COMMITS: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];

fn change(join: bool, a: Resident) {
    let n = {
        let mut c = CHANGES.lock().unwrap();
        c.push((join, a));
        c.len()
    };
    if n % AHEAD == 0 {
        static AHEAD_THREAD: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
        let run = || loop {
            std::thread::park();
            commit_changes(1);
        };
        let t = AHEAD_THREAD.get_or_init(|| match std::thread::Builder::new().name("metal-residency".into()).spawn(run) {
            Ok(t) => Some(t.thread().clone()),
            Err(e) => {
                crate::warn!("metal: no thread for residency ({e}); submissions commit it all");
                None
            }
        });
        if let Some(t) = t {
            t.unpark();
        }
    }
}

fn commit_changes(by: usize) {
    let _one = COMMIT.lock().unwrap();
    let changes = std::mem::take(&mut *CHANGES.lock().unwrap());
    if changes.is_empty() {
        return;
    }
    let t = std::time::Instant::now();
    let set = &device().residency;
    for (join, a) in &changes {
        if *join {
            set.addAllocation(&a.0);
        } else {
            set.removeAllocation(&a.0);
        }
    }
    set.commit();
    let (ns, c) = (t.elapsed().as_nanos() as u64, &COMMITS[by]);
    c[0].fetch_add(1, Ordering::Relaxed);
    c[1].fetch_add(ns, Ordering::Relaxed);
    c[2].fetch_max(ns, Ordering::Relaxed);
}

/// The status line's part.
pub fn residency_status() -> String {
    let [s, a] = COMMITS.each_ref().map(|c| c.each_ref().map(|v| v.load(Ordering::Relaxed)));
    let part = |c: [u64; 3]| format!("{} ({:.0} ms, the longest {:.1})", c[0], c[1] as f64 / 1e6, c[2] as f64 / 1e6);
    let [kept, again] = SPARES_STATS.each_ref().map(|v| v.load(Ordering::Relaxed));
    format!("residency commits by submissions {}, ahead of them {}; large images kept when let go {kept}, given out again {again}", part(s), part(a))
}

pub(crate) fn resident_add(a: &ProtocolObject<dyn MTLAllocation>) {
    change(true, Resident(objc2::Message::retain(a)));
}

pub(crate) fn resident_remove(a: Retained<ProtocolObject<dyn MTLAllocation>>) {
    change(false, Resident(a));
}

/// Commits what joined or left the residency set before this call. The submission path calls it
/// before committing command buffers.
pub fn commit_residency() {
    commit_changes(0);
}

/// `DS_METAL_ADDR_LOG=1` (diagnosis, off by default): every buffer made (`+`) and destroyed (`-`)
/// with its GPU address and size, in the run directory's `gpu-buffers.txt`: macOS's report of a GPU
/// restart (`gpuEvent-*.ips`) gives a page fault's address and nothing else. Milliseconds of the
/// wall clock, as the report's time.
fn addr_log(made: bool, gpu: u64, size: u64) {
    use std::io::Write;
    type Log = (std::io::BufWriter<std::fs::File>, std::time::Instant);
    static LOG: OnceLock<Option<Mutex<Log>>> = OnceLock::new();
    let log = LOG.get_or_init(|| {
        if std::env::var("DS_METAL_ADDR_LOG").ok().as_deref() != Some("1") {
            return None;
        }
        let f = std::fs::File::create(crate::run_dir()?.join("gpu-buffers.txt")).ok()?;
        Some(Mutex::new((std::io::BufWriter::new(f), std::time::Instant::now())))
    });
    let Some(log) = log else { return };
    let ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
    let mut g = log.lock().unwrap();
    let _ = writeln!(g.0, "{ms} {} {gpu:#x} {size:#x}", if made { '+' } else { '-' });
    if g.1.elapsed().as_millis() >= 200 {
        let _ = g.0.flush();
        g.1 = std::time::Instant::now();
    }
}

// ---- accessors for the rest of the backend ---------------------------------------------------

/// The `gpuResourceID` of a texture (0: null or destroyed).
pub fn image_resource_id(i: Image) -> u64 {
    IMAGES.meta(i.0).map_or(0, |m| m[0])
}

/// The `gpuResourceID` of a view (0: null or destroyed).
pub fn view_resource_id(v: ImageView) -> u64 {
    VIEWS.meta(v.0).map_or(0, |m| m[0])
}

/// The `gpuResourceID` of a sampler (0: null or destroyed).
pub fn sampler_resource_id(s: Sampler) -> u64 {
    SAMPLERS.meta(s.0).map_or(0, |m| m[0])
}

/// The LOD bias shaders add for this sampler (GPUs before Apple10 have no sampler bias; 0 when
/// the sampler carries it, or for a null or destroyed handle).
pub fn sampler_shader_bias(s: Sampler) -> f32 {
    SAMPLERS.meta(s.0).map_or(0.0, |m| f32::from_bits(m[1] as u32))
}

/// # Safety
/// `b` must stay alive while the reference is used.
pub unsafe fn buffer_object(b: Buffer) -> Option<&'static ProtocolObject<dyn MTLBuffer>> {
    unsafe { BUFFERS.object(b.0) }
}

/// # Safety
/// `i` must stay alive while the reference is used.
pub unsafe fn image_object(i: Image) -> Option<&'static ProtocolObject<dyn MTLTexture>> {
    unsafe { IMAGES.object(i.0) }
}

/// The depth plane of each target view of a 3D texture (`create_view`).
static VIEW_PLANES: parking_lot::Mutex<std::collections::BTreeMap<u64, u32>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

/// The depth plane target view `v` stands for (0 for other views').
pub fn view_plane(v: ImageView) -> usize {
    VIEW_PLANES.lock().get(&v.0).map_or(0, |&p| p as usize)
}

/// # Safety
/// `v` must stay alive while the reference is used.
pub unsafe fn view_object(v: ImageView) -> Option<&'static ProtocolObject<dyn MTLTexture>> {
    unsafe { VIEWS.object(v.0) }
}

/// # Safety
/// `s` must stay alive while the reference is used.
pub unsafe fn sampler_object(s: Sampler) -> Option<&'static ProtocolObject<dyn MTLSamplerState>> {
    unsafe { SAMPLERS.object(s.0) }
}

/// The GPU address of any live buffer (0: null or destroyed), for bindings and copies.
pub fn buffer_gpu_address(b: Buffer) -> u64 {
    BUFFERS.meta(b.0).map_or(0, |m| m[0])
}

/// Live objects: buffers, images, views, samplers.
pub fn live_counts() -> [usize; 4] {
    [BUFFERS.len(), IMAGES.len(), VIEWS.len(), SAMPLERS.len()]
}

// ---- formats ---------------------------------------------------------------------------------

/// What `f` supports on an Apple7+ GPU (Metal Feature Set Tables, "Pixel format capabilities"),
/// conservatively; `float32_filter`: the device filters 32-bit float textures.
fn format_caps_on(f: Format, float32_filter: bool) -> FormatCaps {
    let Some((p, _)) = pixel_format(f) else { return FormatCaps::empty() };
    let mut c = FormatCaps::SAMPLED;
    if is_depth_stencil(p) {
        c |= FormatCaps::DEPTH_TARGET;
        if p != MTLPixelFormat::Stencil8 {
            c |= FormatCaps::DEPTH_COMPARE;
            if p == MTLPixelFormat::Depth16Unorm || float32_filter {
                c |= FormatCaps::FILTER_LINEAR;
            }
        }
        return c;
    }
    if f.is_compressed() {
        return c | FormatCaps::FILTER_LINEAR;
    }
    let name = f.name().unwrap_or("");
    let integer = name.contains("UINT") || name.contains("SINT");
    let srgb = name.contains("SRGB");
    let float32 = matches!(f, Format::R32_SFLOAT | Format::R32G32_SFLOAT | Format::R32G32B32A32_SFLOAT);
    let rgb9e5 = f == Format::E5B9G9R9_UFLOAT_PACK32;
    if !integer && (!float32 || float32_filter) {
        c |= FormatCaps::FILTER_LINEAR;
    }
    if !rgb9e5 {
        c |= FormatCaps::COLOR_TARGET;
    }
    // Shader writes: not sRGB, RGB9E5 or the packed 16-bit formats.
    let packed16 = matches!(f, Format::R5G6B5_UNORM_PACK16 | Format::R4G4B4A4_UNORM_PACK16 | Format::R5G5B5A1_UNORM_PACK16 | Format::A1R5G5B5_UNORM_PACK16);
    if !srgb && !rgb9e5 && !packed16 {
        c |= FormatCaps::STORAGE;
    }
    c
}

/// A depth and/or stencil format (by its Metal format: `Format::is_depth` misses X8_D24).
fn is_depth_stencil(p: MTLPixelFormat) -> bool {
    matches!(p, MTLPixelFormat::Depth16Unorm | MTLPixelFormat::Depth32Float | MTLPixelFormat::Depth32Float_Stencil8 | MTLPixelFormat::Stencil8)
}

/// Whether the GPU has 64-bit minimum and maximum on textures (Apple8).
fn texel_atomics64() -> bool {
    device().caps.apple_family >= 8
}

fn texture_usage(u: ImageUsage) -> MTLTextureUsage {
    let mut m = MTLTextureUsage::empty();
    if u.intersects(ImageUsage::SAMPLED | ImageUsage::STORAGE | ImageUsage::TRANSFER_SRC) {
        m |= MTLTextureUsage::ShaderRead;
    }
    if u.contains(ImageUsage::STORAGE) {
        m |= MTLTextureUsage::ShaderWrite;
    }
    if u.intersects(ImageUsage::COLOR_TARGET | ImageUsage::DEPTH_TARGET) {
        m |= MTLTextureUsage::RenderTarget;
    }
    m
}

fn view_type(d: ViewDim) -> MTLTextureType {
    match d {
        ViewDim::D2 => MTLTextureType::Type2D,
        ViewDim::D2Array => MTLTextureType::Type2DArray,
        ViewDim::D3 => MTLTextureType::Type3D,
        ViewDim::Cube => MTLTextureType::TypeCube,
        ViewDim::CubeArray => MTLTextureType::TypeCubeArray,
    }
}

/// `base` + `count` (`REMAINING`: to the end) within `total`.
fn range(base: u32, count: u32, total: u32, what: &str) -> Result<NSRange, String> {
    let count = if count == Subresources::REMAINING { total.saturating_sub(base) } else { count };
    if count == 0 || base as u64 + count as u64 > total as u64 {
        return Err(format!("view {what} {base}+{count} outside 0..{total}"));
    }
    Ok(NSRange::new(base as usize, count as usize))
}

/// Per-vertex pixel inputs through a generated mesh stage (default), or none
/// (`DS_METAL_PER_VERTEX=0`).
fn per_vertex_mesh() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_METAL_PER_VERTEX").ok().as_deref() != Some("0"))
}

/// Whether Metal takes a cube image of `layers` faces of `width` x `height`: it aborts the process
/// on one whose faces are not square or an array of more than 2048 / 6 cubes. (Two Gran
/// Turismo 7 runs ended in texture validation; one named a cube array of 451, not square,
/// 2026-12-28.)
fn cube_fits(width: u32, height: u32, layers: u32) -> Result<(), String> {
    if layers % 6 != 0 {
        return Err(format!("cube image with {layers} layers"));
    }
    if width != height {
        return Err("Metal's cube faces are square".into());
    }
    if layers / 6 > 2048 / 6 {
        return Err(format!("a cube array of {} (Metal takes 341)", layers / 6));
    }
    Ok(())
}

#[cfg(test)]
mod cube_tests {
    /// A cube image Metal would abort the process on is refused as an error.
    #[test]
    fn cubes_metal_aborts_on_are_refused() {
        assert!(super::cube_fits(64, 64, 6).is_ok());
        assert!(super::cube_fits(64, 64, 341 * 6).is_ok());
        assert!(super::cube_fits(64, 64, 342 * 6).is_err());
        assert!(super::cube_fits(64, 32, 6).is_err());
        assert!(super::cube_fits(64, 64, 7).is_err());
    }
}

// ---- the backend -----------------------------------------------------------------------------

impl Backend for Metal {
    type Buffer = Buffer;
    type Memory = NoMemory;
    type Image = Image;
    type ImageMemory = NoMemory;
    type ImageView = ImageView;
    type Sampler = Sampler;

    fn init() -> Result<(), String> {
        try_device()?;
        // Per-vertex pixel inputs through the generated mesh stage (`build_graphics`): pixel
        // stages read the three vertices' values as per-primitive inputs.
        // `DS_METAL_PER_VERTEX=0`: no per-vertex inputs at all (`rdna::translate::NO_PER_VERTEX`,
        // as on MoltenVK): every pipeline a vertex pipeline.
        let mesh = per_vertex_mesh();
        rdna::translate::BARY_MESH.store(mesh, std::sync::atomic::Ordering::Relaxed);
        rdna::translate::NO_PER_VERTEX.store(!mesh, std::sync::atomic::Ordering::Relaxed);
        // The translator's device settings, as the Vulkan backend's start-up makes them
        // (`gpu::vk::init`): the loop watchdog's limit, and f32 -> f16 conversions as the device's
        // own (MSL's float to half rounds to nearest even, keeps denormals and overflows to
        // infinity, as V_CVT_F16_F32 does; the fp16 conformance cases check it). Metal has no
        // f64 arithmetic and no device clock in shaders, so those stay off; of 64-bit image atomics
        // it has the unsigned minimum and maximum (Apple8), what a visibility buffer needs.
        // `DS_IMAGE_INT64=0`: on the low 32 bits, as on Apple7.
        let wide = texel_atomics64() && std::env::var("DS_IMAGE_INT64").ok().as_deref() != Some("0");
        rdna::translate::set_image_int64_minmax(wide);
        rdna::translate::set_image_int64_atomics(wide);
        crate::info!("metal: 64-bit image minimum and maximum: {wide}");
        if let Some(n) = std::env::var("DS_WAIT_IDLE").ok().and_then(|v| v.parse::<u32>().ok()).filter(|&n| n > 0) {
            rdna::translate::set_wait_idle(n);
            crate::info!("gpu: waves leave a loop that waits for others after {n} idle passes (DS_WAIT_IDLE)");
        }
        if let Some(n) = std::env::var("DS_LOOP_LIMIT").ok().and_then(|v| v.parse::<u32>().ok()).filter(|&n| n > 0) {
            rdna::translate::set_loop_limit(n);
            crate::info!("gpu: loop watchdog limit {n} blocks per invocation (DS_LOOP_LIMIT)");
        }
        // (Metal has no buffer robustness: a store past a buffer's range lands in whatever memory of
        // the title follows it, where the console drops it. Black Flag's vertex data went over its
        // sound engine's objects and its command buffers. `DS_SOFT_BOUNDS=0`: unchecked.)
        rdna::translate::SOFT_BOUNDS.store(std::env::var("DS_SOFT_BOUNDS").ok().as_deref() != Some("0"), std::sync::atomic::Ordering::Relaxed);
        rdna::translate::set_native_f16(true);
        crate::info!("metal: f16 conversions native: {}", rdna::translate::native_f16());
        // (Barriers cost an Apple GPU more than others: `rdna::lanespill`.)
        rdna::translate::set_lane_spills(2);
        // Clip distances are MSL's `[[clip_distance]]` (vertex and mesh stages); MSL has no cull
        // distance, so those clip too (`shaders::CULL_AS_CLIP`). `DS_CLIP_DISTANCES=0`: neither,
        // as on Vulkan.
        let distances = std::env::var("DS_CLIP_DISTANCES").ok().as_deref() != Some("0");
        crate::gpu::shaders::CLIP_DISTANCES.store(distances, std::sync::atomic::Ordering::Relaxed);
        crate::gpu::shaders::CULL_AS_CLIP.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    fn ready() -> bool {
        DEVICE.get().is_some_and(|d| d.is_ok())
    }

    fn identity() -> crate::gpu::hal::Identity {
        let d = device();
        // (No driver version on Metal: the OS build names the shader compiler.)
        let os = objc2_foundation::NSProcessInfo::processInfo().operatingSystemVersionString().to_string();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in d.name.bytes().chain(os.bytes()) {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
        let mut uuid = [0u8; 16];
        uuid[..8].copy_from_slice(&h.to_le_bytes());
        uuid[8..].copy_from_slice(&h.rotate_left(29).to_le_bytes());
        crate::gpu::hal::Identity { name: d.name.clone(), driver: h, cache_uuid: uuid }
    }

    fn caps() -> Caps {
        // Every buffer has a GPU address; mirror-clamp and border colours are native; views have
        // no minimum LOD; sparse resources come with the placement-heap work. Translations declare
        // neither maximal reconvergence nor NaN preservation (SPIR-V decorations SPIRV-Cross does
        // not carry into MSL; the libraries compile without fast math instead).
        // No draw parameters for the core's CPU-side argument tricks; uniform buffers are plain
        // device pointers (no range limit worth the name); out-of-bounds loads are undefined, so
        // translations keep their own checks; per-vertex values through the generated mesh stage.
        Caps {
            device_addresses: true,
            mirror_clamp: true,
            view_min_lod: false,
            sparse: false,
            sparse_zeros: false,
            host_query_reset: true,
            // (The start instance as a stage's `[[base_instance]]`: DS_DRAW_PARAMETERS=1 while it is tried.)
            draw_parameters: std::env::var("DS_DRAW_PARAMETERS").is_ok_and(|v| v == "1"),
            max_uniform_range: 1 << 27,
            robust_null: false,
            // (A 1x1 stand-in per shape, `gpu::null_texture`: Metal drops stores outside it.)
            null_images: true,
            barycentric: false,
            bary_gs: per_vertex_mesh(),
            bary_tess: false,
            // (Pushed bindings are merged per command buffer, any number.)
            max_push_bindings: 1024,
            // (The backend emulates the count with a kernel; left off while bring-up runs the
            // plain paths.)
            draw_indirect_count: false,
            // (NGG primitive shaders as mesh pipelines, `render::draw_mesh`; Apple7 and later.
            // DS_MESH=0: off, as on Vulkan.)
            mesh_shader: std::env::var("DS_MESH").ok().as_deref() != Some("0"),
            min_storage_align: 64,
            pipeline_binaries: false,
            min_uniform_align: 256,
            validation: std::env::var_os("MTL_DEBUG_LAYER").is_some(),
            // (Pools are ranges of a few shared 4096-entry counter heaps, `COUNTER_HEAP_LIMIT`:
            // 256 a pool puts 16 in a heap; the profiler then times 64 commands a batch.)
            max_queries: 256,
            max_workgroup_bytes: device().dev.maxThreadgroupMemoryLength() as u64,
            // (Metal's depth clip mode clamps or clips, not both.)
            viewport_clamp: false,
            cheap_batches: false,
            // (Apple silicon: one memory pool, `Storage` above.)
            shared_memory: true,
            import_align: import_align(),
        }
    }

    fn translation() -> crate::gpu::hal::Translation {
        // (Apple GPUs: SIMD groups of 32 consecutive threads, with ballots and shuffles; no 64.)
        crate::gpu::hal::Translation { compute_subgroups32: true, ..Default::default() }
    }

    fn format_caps(f: Format) -> FormatCaps {
        static FLOAT32_FILTER: OnceLock<bool> = OnceLock::new();
        format_caps_on(f, *FLOAT32_FILTER.get_or_init(|| device().dev.supports32BitFloatFiltering()))
    }

    fn create_buffer(size: u64, usage: BufUsage, placement: Placement) -> Result<OwnedBuffer<Self>, String> {
        let shared = !matches!(placement, Placement::Device | Placement::DeviceAddressed);
        let opts = MTLResourceOptions::HazardTrackingModeUntracked
            | if shared { MTLResourceOptions::StorageModeShared | MTLResourceOptions::CPUCacheModeDefaultCache } else { MTLResourceOptions::StorageModePrivate };
        let buf = device().dev.newBufferWithLength_options(size.max(1) as usize, opts).ok_or_else(|| format!("Metal refused a {size}-byte {placement:?} buffer"))?;
        let ptr = if shared { buf.contents().as_ptr() as *mut u8 } else { null_mut() };
        // Every buffer reports its GPU address, as on Vulkan, whose backend gives every buffer
        // SHADER_DEVICE_ADDRESS while device addresses are on (`vk::Device::buffer_usage`): the
        // core takes `buffer_address` of any buffer it binds by address (batch-start copies,
        // snapshots, rings, the zero page). Reporting it only for `ADDRESS` / `DeviceAddressed`
        // gave the batched translations (`tune batch_cs`) 0 for those: their reads 0, their
        // writes lost (the copy kernel's self-check failed 49k times, the image washed out,
        // 2026-12-08). Every MTLBuffer has a GPU address; reporting it costs nothing.
        let _ = (placement, usage);
        insert_buffer(buf, true, ptr, size)
    }

    fn import_guest(ptr: u64, size: u64, usage: BufUsage) -> Result<OwnedBuffer<Self>, String> {
        let _ = usage; // Metal buffers take every use.
        let align = import_align();
        if ptr == 0 || size == 0 || ptr % align != 0 || size % align != 0 {
            return Err(format!("guest import {ptr:#x}+{size:#x}: not aligned to {align:#x}"));
        }
        let opts = MTLResourceOptions::StorageModeShared | MTLResourceOptions::CPUCacheModeDefaultCache | MTLResourceOptions::HazardTrackingModeUntracked;
        // SAFETY: the caller hands over a live, page-aligned range of guest memory that outlives
        // the buffer; no deallocator (the guest owns the pages).
        let buf = unsafe { device().dev.newBufferWithBytesNoCopy_length_options_deallocator(NonNull::new(::platform::guestspace::host(ptr as u64) as *mut c_void).unwrap(), size as usize, opts, None) }
            .ok_or_else(|| format!("newBufferWithBytesNoCopy refused {ptr:#x}+{size:#x}"))?;
        let o = insert_buffer(buf, true, ::platform::guestspace::host(ptr as u64) as *mut u8, size)?;
        IMPORTED.lock().insert(o.buffer.0, size);
        IMPORTED_BYTES.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
        Ok(o)
    }

    fn destroy_buffer(b: OwnedBuffer<Self>) {
        if let Some(size) = IMPORTED.lock().remove(&b.buffer.0) {
            IMPORTED_BYTES.fetch_sub(size, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(buf) = BUFFERS.remove(b.buffer.0) {
            addr_log(false, buf.gpuAddress(), buf.length() as u64);
            resident_remove(ProtocolObject::from_retained(buf));
        }
    }

    fn buffer_address(b: Buffer) -> u64 {
        BUFFERS.meta(b.0).map_or(0, |m| if m[1] & 1 != 0 { m[0] } else { 0 })
    }

    fn create_image(d: &ImageDesc, _system_first: bool) -> Result<(Image, NoMemory, u64), String> {
        let (pf, _) = pixel_format(d.format).ok_or_else(|| format!("image format {:?} has no Metal format", d.format))?;
        // (A float image programs write may take 64-bit atomics, which only a texture made RG32Uint
        // has: made that, its views as asked. GTA VI's hair keeps motion vectors by one.)
        let as_uint = pf == MTLPixelFormat::RG32Float && d.usage.contains(ImageUsage::STORAGE) && texel_atomics64();
        let pf = if as_uint { MTLPixelFormat::RG32Uint } else { pf };
        let n = d.depth_or_layers.max(1);
        let (ty, array_len, depth, layers) = match d.dim {
            ImageDim::D3 => (MTLTextureType::Type3D, 1, n, 1),
            ImageDim::D2 if d.cube => {
                cube_fits(d.width.max(1), d.height.max(1), n).map_err(|e| format!("{e}: {d:?}"))?;
                if n == 6 { (MTLTextureType::TypeCube, 1, 1, n) } else { (MTLTextureType::TypeCubeArray, n / 6, 1, n) }
            }
            ImageDim::D2 if n > 1 => (MTLTextureType::Type2DArray, n, 1, n),
            ImageDim::D2 => (MTLTextureType::Type2D, 1, 1, 1),
        };
        // Metal aborts the process on an invalid descriptor (MTLReportFailure), so the limits it
        // validates are checked here and refused as an error the caller logs and survives.
        let (w, h) = (d.width.max(1), d.height.max(1));
        let extent = w.max(h).max(if ty == MTLTextureType::Type3D { depth } else { 1 });
        let max_levels = 32 - extent.leading_zeros();
        let max_dim = if ty == MTLTextureType::Type3D { 2048 } else { 16384 };
        if w > max_dim || h > max_dim || depth > 2048 || array_len > 2048 || d.levels.max(1) > max_levels {
            return Err(format!("Metal limits refuse the image {d:?} (at most {max_levels} levels, {max_dim} texels a side, 2048 layers)"));
        }
        if d.usage.contains(ImageUsage::STORAGE) && (is_depth_stencil(pf) || d.format.is_compressed()) {
            return Err(format!("Metal has no shader writes to the format of {d:?}"));
        }
        let td = MTLTextureDescriptor::new();
        td.setTextureType(ty);
        td.setPixelFormat(pf);
        unsafe {
            td.setWidth(d.width.max(1) as usize);
            td.setHeight(d.height.max(1) as usize);
            td.setDepth(depth as usize);
            td.setArrayLength(array_len as usize);
            td.setMipmapLevelCount(d.levels.max(1) as usize);
        }
        let mut usage = texture_usage(d.usage);
        // Clears and blits into an image are render passes: a renderable transfer destination
        // is a render target too.
        if d.usage.contains(ImageUsage::TRANSFER_DST) && Self::format_caps(d.format).intersects(FormatCaps::COLOR_TARGET | FormatCaps::DEPTH_TARGET) {
            usage |= MTLTextureUsage::RenderTarget;
        }
        // Views in other formats: reinterpretation, the depth-stencil format's stencil view
        // (X32_Stencil8), and the UNORM storage view of an sRGB image.
        let srgb = d.format.name().is_some_and(|n| n.contains("SRGB"));
        if d.mutable_format || as_uint || pf == MTLPixelFormat::Depth32Float_Stencil8 || (srgb && d.usage.contains(ImageUsage::STORAGE)) {
            usage |= MTLTextureUsage::PixelFormatView;
        }
        if d.usage.contains(ImageUsage::STORAGE) && matches!(pf, MTLPixelFormat::R32Uint | MTLPixelFormat::R32Sint) {
            usage |= MTLTextureUsage::ShaderAtomic;
        }
        // (64-bit minimum and maximum of its two dwords, through an R64 view: RG32Uint alone.)
        if d.usage.contains(ImageUsage::STORAGE) && pf == MTLPixelFormat::RG32Uint && texel_atomics64() {
            usage |= MTLTextureUsage::ShaderAtomic;
        }
        td.setUsage(usage);
        td.setStorageMode(MTLStorageMode::Private);
        td.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
        let shape = [pf.0, ty.0, w as usize, h as usize, depth as usize, array_len as usize, d.levels.max(1) as usize, usage.0];
        let kept = spare_take(&shape);
        let again = kept.is_some();
        let tex = match kept {
            Some(t) => t,
            None => device().dev.newTextureWithDescriptor(&td).ok_or_else(|| format!("Metal refused the image {d:?}"))?,
        };
        let bytes = MTLResource::allocatedSize(&*tex) as u64;
        let info = ImageInfo { format: d.format, ty, levels: d.levels.max(1), layers };
        let rid = tex.gpuResourceID().to_raw();
        if !again {
            resident_add(tex.as_ref());
        }
        // (Reads as zero until written: cleared before the next submission, `gpu::zero_later`.)
        gpu::zero_later(&tex, d.format, layers);
        match IMAGES.insert(tex, [rid, info.pack()]) {
            Ok(id) => Ok((Image(id), NoMemory, bytes)),
            Err(tex) => {
                resident_remove(ProtocolObject::from_retained(tex));
                Err("too many images".into())
            }
        }
    }

    fn in_system(_memory: &NoMemory) -> bool {
        false
    }

    const PURGEABLE: bool = true;

    fn set_purgeable(image: Image, volatile: bool) -> Option<bool> {
        // SAFETY: the core keeps the image alive while it changes its state.
        let tex = unsafe { IMAGES.object(image.0) }?;
        // (Not while its first clear is to come: that needs it resident.)
        if volatile && gpu::zeroing_pending(tex) {
            return None;
        }
        // (Out of the residency set while volatile: a resource the set keeps resident is not one
        // the OS can take back. Back in before it is used again: the set is committed before
        // the next command buffers.)
        let state = if volatile { MTLPurgeableState::Volatile } else { MTLPurgeableState::NonVolatile };
        if !volatile {
            resident_add(tex.as_ref());
        }
        let before = tex.setPurgeableState(state);
        if volatile {
            resident_remove(ProtocolObject::from_retained(objc2::Message::retain(tex)));
        }
        Some(before != MTLPurgeableState::Empty)
    }

    fn purged(image: Image) -> Option<bool> {
        // SAFETY: as `set_purgeable`.
        let tex = unsafe { IMAGES.object(image.0) }?;
        Some(tex.setPurgeableState(MTLPurgeableState::KeepCurrent) == MTLPurgeableState::Empty)
    }

    fn destroy_image(image: Image, _memory: NoMemory) {
        // (A texture without its top levels: its heap goes with it, once no clear can still
        // write it.)
        let block = SPARSE_IMAGE_BLOCKS.lock().remove(&image.0);
        if let Some(tex) = IMAGES.remove(image.0) {
            if block.is_some() {
                gpu::forget_zeroing(&tex);
            }
            // (One without its top levels frees its heap below.)
            let tex = if block.is_some() { Some(tex) } else { spare_keep(tex) };
            if let Some(tex) = tex {
                gpu::remove_after_zeroing(tex);
            }
        }
        if let Some(block) = block {
            gpu::sparse_free_block(block);
        }
    }

    fn create_view(image: Image, d: &ViewDesc) -> Result<ImageView, String> {
        let info = ImageInfo::unpack(IMAGES.meta(image.0).ok_or("view of a null or destroyed image")?[1]);
        // SAFETY: the core keeps the image alive while it makes views of it.
        let tex = unsafe { IMAGES.object(image.0) }.ok_or("view of a null or destroyed image")?;
        let r = d.range;
        let levels = range(r.base_level, r.levels, info.levels, "levels")?;
        // A depth slice of a 3D texture as a target (Vulkan's 2D-array view of one, which Metal
        // refuses): a 3D view, attached at its plane (`view_plane`).
        let is3d = info.ty == MTLTextureType::Type3D;
        let plane = if is3d && matches!(d.usage, ViewUsage::ColorTarget) && matches!(d.dim, ViewDim::D2 | ViewDim::D2Array) {
            Some(range(r.base_layer, r.layers, (tex.depth() as u32 >> r.base_level).max(1), "planes")?.location as u32)
        } else {
            None
        };
        if plane.is_none() && is3d != (d.dim == ViewDim::D3) {
            return Err(format!("Metal has no {:?} view of a {:?} texture", d.dim, info.ty));
        }
        let slices = if is3d { NSRange::new(0, 1) } else { range(r.base_layer, r.layers, info.layers, "layers")? };
        let ty = if is3d { MTLTextureType::Type3D } else { view_type(d.dim) };
        let (ipf, _) = pixel_format(info.format).ok_or("image format")?;
        let (pf, alpha_one) = if is_depth_stencil(ipf) {
            if r.aspects.contains(Aspects::STENCIL) && !r.aspects.contains(Aspects::DEPTH) {
                match ipf {
                    MTLPixelFormat::Depth32Float_Stencil8 => (MTLPixelFormat::X32_Stencil8, false),
                    MTLPixelFormat::Stencil8 => (MTLPixelFormat::Stencil8, false),
                    _ => return Err(format!("stencil view of {:?}", info.format)),
                }
            } else {
                (ipf, false)
            }
        } else {
            // (An image's 64-bit atomics: Metal's 64-bit texels are RG32Uint's.)
            let wide = matches!(d.format, Format::R64_UINT | Format::R64_SINT);
            if wide && tex.pixelFormat() != MTLPixelFormat::RG32Uint {
                // (The memory's image was made for another format of 8-byte texels.)
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| crate::warn!("metal: 64-bit atomics on a {:?} image, which Metal does not define", info.format));
            }
            let format = if wide { Format::R32G32_UINT } else { d.format };
            let (p, sub) = pixel_format(format).ok_or_else(|| format!("view format {:?} has no Metal format", d.format))?;
            (p, sub == Substitute::AlphaOne)
        };
        let identity = [Swizzle::R, Swizzle::G, Swizzle::B, Swizzle::A];
        // Storage and colour-target views take no swizzle.
        let sw = match d.usage {
            ViewUsage::Storage | ViewUsage::ColorTarget => identity,
            ViewUsage::Sampled | ViewUsage::Any => d.swizzle.map(|s| if alpha_one && s == Swizzle::A { Swizzle::One } else { s }),
        };
        let swizzle = MTLTextureSwizzleChannels { red: state::swizzle(sw[0]), green: state::swizzle(sw[1]), blue: state::swizzle(sw[2]), alpha: state::swizzle(sw[3]) };
        // `min_lod`: Metal views have none (`Caps::view_min_lod` is false).
        let view = unsafe { tex.newTextureViewWithPixelFormat_textureType_levels_slices_swizzle(pf, ty, levels, slices, swizzle) }
            .ok_or_else(|| format!("Metal refused the view {d:?} of {info:?}"))?;
        let rid = view.gpuResourceID().to_raw();
        let v = VIEWS.insert(view, [rid, image.0]).map(ImageView).map_err(|_| "too many views".to_string())?;
        if let Some(p) = plane {
            VIEW_PLANES.lock().insert(v.0, p);
        }
        Ok(v)
    }

    fn destroy_view(v: ImageView) {
        VIEW_PLANES.lock().remove(&v.0);
        drop(VIEWS.remove(v.0));
    }

    fn create_sampler(d: &SamplerDesc) -> Result<Sampler, String> {
        let (s, bias) = state::sampler(&device().dev, d)?;
        let rid = s.gpuResourceID().to_raw();
        SAMPLERS.insert(s, [rid, bias.to_bits() as u64]).map(Sampler).map_err(|_| "too many samplers".to_string())
    }

    fn destroy_sampler(s: Sampler) {
        drop(SAMPLERS.remove(s.0));
    }
}

/// The placement heaps (`gpu::sparse_block`) of the textures made without their top levels
/// (`create_image_without_top`), by image id: freed with the image.
static SPARSE_IMAGE_BLOCKS: parking_lot::Mutex<std::collections::BTreeMap<u64, u64>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

/// A 2D texture of `d` (one layer or an array, not a cube) without the memory of its first `drop`
/// levels: a placement-sparse texture whose levels from `drop` on (whole tiles per slice, then the
/// mip tail) are mapped to a placement heap of its own. Its size, levels and coordinates are the
/// whole texture's; the levels left out read as zero (sparse tier 1 or more: unbacked regions
/// read zero and take no writes), so samplers keep off them (`images::dropped`). Sampled and
/// copied only: an image the GPU is to write is made whole (`images::make_whole`). Returns it, its
/// memory's bytes and the whole texture's; None when the format takes no sparse textures or the
/// levels kept all sit in the mip tail (nothing to leave out).
pub(crate) fn create_image_without_top(d: &ImageDesc, drop: u32) -> Result<Option<(Image, NoMemory, u64, u64)>, String> {
    use objc2_metal::{MTL4UpdateSparseTextureMappingOperation as Op, MTLOrigin, MTLRegion, MTLSize, MTLSparsePageSize, MTLSparseTextureMappingMode as Mode};
    let levels = d.levels.max(1);
    if d.dim != ImageDim::D2 || d.cube || drop == 0 || drop >= levels {
        return Ok(None);
    }
    let (pf, _) = pixel_format(d.format).ok_or_else(|| format!("image format {:?} has no Metal format", d.format))?;
    if is_depth_stencil(pf) {
        return Ok(None);
    }
    let layers = d.depth_or_layers.max(1);
    let ty = if layers > 1 { MTLTextureType::Type2DArray } else { MTLTextureType::Type2D };
    let dev = &device().dev;
    let tile = unsafe { dev.sparseTileSizeWithTextureType_pixelFormat_sampleCount_sparsePageSize(ty, pf, 1, MTLSparsePageSize::Size64) };
    if tile.width == 0 || tile.height == 0 {
        return Ok(None);
    }
    let td = MTLTextureDescriptor::new();
    td.setTextureType(ty);
    td.setPixelFormat(pf);
    unsafe {
        td.setWidth(d.width.max(1) as usize);
        td.setHeight(d.height.max(1) as usize);
        td.setArrayLength(layers as usize);
        td.setMipmapLevelCount(levels as usize);
    }
    let mut usage = MTLTextureUsage::ShaderRead;
    let srgb = d.format.name().is_some_and(|n| n.contains("SRGB"));
    if d.mutable_format || srgb {
        usage |= MTLTextureUsage::PixelFormatView;
    }
    td.setUsage(usage);
    td.setStorageMode(MTLStorageMode::Private);
    td.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
    td.setPlacementSparsePageSize(MTLSparsePageSize::Size64);
    let Some(tex) = dev.newTextureWithDescriptor(&td) else { return Ok(None) };
    if tex.sparseTextureTier() == objc2_metal::MTLTextureSparseTier::TierNone {
        return Ok(None);
    }
    let tail = (tex.firstMipmapInTail() as u32).min(levels);
    if tail <= drop {
        return Ok(None);
    }
    let page = gpu::SPARSE_PAGE;
    let tail_tiles = (tex.tailSizeInBytes() as u64).div_ceil(page) as usize;
    let mut ops = Vec::new();
    let mut at = 0usize;
    for slice in 0..layers as usize {
        for l in drop..tail {
            let (w, h) = ((d.width >> l).max(1) as usize, (d.height >> l).max(1) as usize);
            let (tw, th) = (w.div_ceil(tile.width), h.div_ceil(tile.height));
            ops.push(Op { mode: Mode::Map, textureRegion: MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: tw, height: th, depth: 1 } }, textureLevel: l as usize, textureSlice: slice, heapOffset: at });
            at += tw * th;
        }
        if tail < levels && tail_tiles > 0 {
            ops.push(Op { mode: Mode::Map, textureRegion: MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: tail_tiles, height: 1, depth: 1 } }, textureLevel: tail as usize, textureSlice: slice, heapOffset: at });
            at += tail_tiles;
        }
    }
    let bytes = at as u64 * page;
    let whole = dev.heapTextureSizeAndAlignWithDescriptor(&td).size as u64;
    if bytes == 0 || bytes >= whole {
        return Ok(None);
    }
    let block = gpu::sparse_block(bytes)?;
    if let Err(e) = gpu::sparse_texture_map(&tex, block, &ops) {
        drop_tex_and_block(tex, block);
        return Err(e);
    }
    let info = ImageInfo { format: d.format, ty, levels, layers };
    let rid = tex.gpuResourceID().to_raw();
    resident_add(tex.as_ref());
    // (The levels it holds read as zero until written, as a whole image's.)
    gpu::zero_later_from(&tex, d.format, layers, drop);
    match IMAGES.insert(tex, [rid, info.pack()]) {
        Ok(id) => {
            SPARSE_IMAGE_BLOCKS.lock().insert(id, block);
            Ok(Some((Image(id), NoMemory, bytes, whole)))
        }
        Err(tex) => {
            resident_remove(ProtocolObject::from_retained(tex));
            gpu::sparse_free_block(block);
            Err("too many images".into())
        }
    }
}

fn drop_tex_and_block(tex: Retained<ProtocolObject<dyn MTLTexture>>, block: u64) {
    drop(tex);
    gpu::sparse_free_block(block);
}

/// Every buffer's slot keeps its GPU address (bindings need it); the low bit of the mapping word
/// says whether the contract reports it (`buffer_address`).
/// Live guest imports (no-copy buffers over the title's own pages) by buffer id, and their bytes:
/// Metal counts them in `currentAllocatedSize`, but they add no memory (`device_budget`).
static IMPORTED: parking_lot::Mutex<std::collections::BTreeMap<u64, u64>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());
pub(crate) static IMPORTED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The most the GPU side may hold beyond the title's own memory (textures, our buffers): a
/// quarter of the Mac's memory. Metal's `recommendedMaxWorkingSetSize` (~80% of it) is what one
/// process could give the GPU, but the same memory holds the title's own (~10 GB in game),
/// Rosetta, our heaps and every other app: with it as the budget the texture cache never evicted
/// and a session took a 36 GB Mac to swap (2026-12-09). `DS_METAL_BUDGET_MIB` sets a fixed one.
pub(crate) fn unified_budget() -> u64 {
    static B: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        if let Some(m) = fixed_budget() {
            return m;
        }
        let total = crate::platform::sys::physical_memory().map_or(16 << 30, |m| m.0);
        let b = (total / 4).max(3 << 30).min(device().dev.recommendedMaxWorkingSetSize());
        crate::info!("metal: GPU-side memory budget at most {} MiB (a quarter of {} MiB; DS_METAL_BUDGET_MIB), less while the Mac is short of memory", b >> 20, total >> 20);
        b
    })
}

fn fixed_budget() -> Option<u64> {
    static F: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("DS_METAL_BUDGET_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map(|m| m << 20))
}

/// The memory left free for the rest of the Mac: the larger of 4 GiB and an eighth of it.
fn reserve() -> u64 {
    static R: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *R.get_or_init(|| (crate::platform::sys::physical_memory().map_or(16 << 30, |m| m.0) / 8).max(4 << 30))
}

/// macOS's memory pressure: 1 normal, 2 warning, 4 critical (0: unknown).
fn pressure_level() -> u32 {
    let mut v: u32 = 0;
    let mut len = std::mem::size_of::<u32>();
    let r = unsafe { libc::sysctlbyname(c"kern.memorystatus_vm_pressure_level".as_ptr(), (&mut v as *mut u32).cast(), &mut len, std::ptr::null_mut(), 0) };
    if r == 0 { v } else { 0 }
}

/// What the GPU side may hold now, `used` held: the most (`unified_budget`) while the Mac has more
/// than `reserve` free besides, else what is held less the shortfall (the caches evict until the
/// reserve is free again; other apps were paused by macOS when a session took the last of it,
/// 2026-12-10), and at most 70% of it while macOS reports memory pressure. Never under 1.5 GiB.
pub(crate) fn pressure_budget(used: u64) -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let max = unified_budget();
    if fixed_budget().is_some() {
        return max;
    }
    let free = crate::platform::sys::physical_memory().map_or(u64::MAX / 2, |m| m.1);
    let want = reserve();
    let mut b = if free >= want { max.min(used.saturating_add(free - want)) } else { used.saturating_sub(want - free) };
    let level = pressure_level();
    if level >= 2 {
        b = b.min(used / 10 * 7);
    }
    let b = b.max(3 << 29);
    // (Each state change logged, at most every 10 s.)
    static LAST: AtomicU64 = AtomicU64::new(0);
    static LAST_STATE: AtomicU64 = AtomicU64::new(0);
    let state = if level >= 2 { 3 } else if b < max { 2 } else { 1 };
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    if LAST_STATE.load(Relaxed) != state && now >= LAST.load(Relaxed) + 10 {
        LAST.store(now, Relaxed);
        LAST_STATE.store(state, Relaxed);
        crate::info!(
            "metal: GPU-side budget {} MiB ({} MiB held, {} MiB free on the Mac, {} MiB kept free for other apps{})",
            b >> 20,
            used >> 20,
            free >> 20,
            want >> 20,
            if level >= 2 { "; macOS reports memory pressure" } else { "" }
        );
    }
    b
}

fn insert_buffer(buf: Mtl<dyn MTLBuffer>, addressed: bool, ptr: *mut u8, size: u64) -> Result<OwnedBuffer<Metal>, String> {
    let gpu = buf.gpuAddress();
    let address = if addressed { gpu } else { 0 };
    resident_add(buf.as_ref());
    addr_log(true, gpu, size);
    match BUFFERS.insert(buf, [gpu, ptr as u64 | addressed as u64]) {
        Ok(id) => Ok(OwnedBuffer { buffer: Buffer(id), memory: NoMemory, ptr, address, size }),
        Err(buf) => {
            resident_remove(ProtocolObject::from_retained(buf));
            Err("too many buffers".into())
        }
    }
}

/// `insert_buffer` for a buffer made elsewhere in the backend (sparse buffers): GPU-addressed, no
/// CPU mapping.
pub(crate) fn insert_buffer_pub(buf: Mtl<dyn MTLBuffer>, size: u64) -> Result<Buffer, String> {
    insert_buffer(buf, true, std::ptr::null_mut(), size).map(|o| o.buffer)
}

pub(in crate::gpu) mod gpu;
pub use gpu::{commit, encode_external, flush_new_images, sparse_block, sparse_buffer, sparse_free_block, sparse_update, SparseOp, SPARSE_PAGE};

#[cfg(test)]
mod tests;
