//! The Metal backend's resources on the real GPU. Run them with `MTL_DEBUG_LAYER=1` too: API
//! validation then aborts on any usage the format table claims and Metal does not allow.

use super::*;
use crate::gpu::hal::{AddressMode, BorderColor, CompareOp, Filter};
use objc2::Message;
use objc2_foundation::NSString;
use objc2_metal::{
    MTL4ArgumentTable, MTL4ArgumentTableDescriptor, MTL4CommandBuffer, MTL4CommandEncoder, MTL4ComputeCommandEncoder, MTL4RenderPassDescriptor, MTL4VisibilityOptions,
    MTLClearColor, MTLCompileOptions, MTLComputePipelineState, MTLLanguageVersion, MTLLibrary, MTLLoadAction, MTLOrigin, MTLSize, MTLStages, MTLStoreAction,
};

type Enc = ProtocolObject<dyn objc2_metal::MTL4ComputeCommandEncoder>;

fn kernel(src: &str, name: &str) -> Retained<ProtocolObject<dyn MTLComputePipelineState>> {
    let d = device();
    let opts = MTLCompileOptions::new();
    opts.setLanguageVersion(MTLLanguageVersion::Version3_1);
    let lib = d.dev.newLibraryWithSource_options_error(&NSString::from_str(src), Some(&opts)).expect("library");
    let f = lib.newFunctionWithName(&NSString::from_str(name)).expect("function");
    d.dev.newComputePipelineStateWithFunction_error(&f).expect("pipeline")
}

fn table(buffers: usize, textures: usize) -> Retained<ProtocolObject<dyn MTL4ArgumentTable>> {
    let atd = MTL4ArgumentTableDescriptor::new();
    atd.setMaxBufferBindCount(buffers);
    atd.setMaxTextureBindCount(textures);
    device().dev.newArgumentTableWithDescriptor_error(&atd).expect("argument table")
}

/// Records one command buffer (`record` may add render encoders; `compute` then encodes in a
/// compute encoder), submits it after committing the residency set, and waits.
fn run(render: impl FnOnce(&ProtocolObject<dyn MTL4CommandBuffer>), compute: impl FnOnce(&Enc)) {
    let d = device();
    flush_new_images();
    let alloc = d.dev.newCommandAllocator().expect("allocator");
    let cb = d.dev.newCommandBuffer().expect("command buffer");
    cb.beginCommandBufferWithAllocator(&alloc);
    render(&cb);
    let enc = cb.computeCommandEncoder().expect("encoder");
    // Render passes before it are done before the copies.
    enc.barrierAfterQueueStages_beforeStages_visibilityOptions(MTLStages::Fragment | MTLStages::Dispatch, MTLStages::Dispatch | MTLStages::Blit, MTL4VisibilityOptions::Device);
    compute(&enc);
    enc.endEncoding();
    cb.endCommandBuffer();
    let t = d.timeline().expect("timeline");
    d.submit(&[&cb], &[], &[(&t, 1)]);
    assert!(t.wait(1, 10_000), "GPU work did not finish");
}

/// Keeps a retained reference past the handle's destruction (to ask the residency set).
fn alloc_of_buffer(b: Buffer) -> Retained<ProtocolObject<dyn MTLBuffer>> {
    unsafe { buffer_object(b) }.expect("live buffer").retain()
}

fn alloc_of_image(i: Image) -> Retained<ProtocolObject<dyn MTLTexture>> {
    unsafe { image_object(i) }.expect("live image").retain()
}

/// Whether a submission made now would find `a` resident.
fn resident(a: &ProtocolObject<dyn MTLAllocation>) -> bool {
    commit_residency();
    let _r = COMMIT.lock().unwrap();
    device().residency.containsAllocation(a)
}

#[test]
fn buffers_of_every_placement() {
    let placements = [Placement::Device, Placement::DeviceAddressed, Placement::Host, Placement::Bar, Placement::Upload];
    for p in placements {
        for usage in [BufUsage::STORAGE, BufUsage::STORAGE | BufUsage::ADDRESS] {
            let b = Metal::create_buffer(65536, usage, p).expect("buffer");
            assert!(!b.buffer.is_null());
            let shared = !matches!(p, Placement::Device | Placement::DeviceAddressed);
            assert_eq!(!b.ptr.is_null(), shared, "{p:?} mapping");
            // (Every buffer reports its GPU address, as on Vulkan: `create_buffer`, since 2026-12-08.)
            let addressed = true;
            assert_eq!(b.address != 0, addressed, "{p:?} {usage:?} address");
            assert_eq!(Metal::buffer_address(b.buffer), b.address);
            let obj = alloc_of_buffer(b.buffer);
            assert_eq!(obj.length(), 65536);
            assert_eq!(obj.storageMode(), if shared { MTLStorageMode::Shared } else { MTLStorageMode::Private });
            if addressed {
                assert_eq!(obj.gpuAddress(), b.address);
            }
            if shared {
                // The mapping is the buffer's contents.
                unsafe { b.ptr.write_bytes(0xa5, 65536) };
                assert_eq!(obj.contents().as_ptr() as *mut u8, b.ptr);
            }
            assert!(resident(obj.as_ref()), "{p:?} joined the residency set");
            // The core frees with only the handles kept.
            Metal::destroy_buffer(OwnedBuffer { buffer: b.buffer, memory: NoMemory, ptr: null_mut(), address: 0, size: 0 });
            assert!(!resident(obj.as_ref()), "{p:?} left the residency set");
            assert_eq!(Metal::buffer_address(b.buffer), 0, "stale handle");
            assert!(unsafe { buffer_object(b.buffer) }.is_none(), "stale handle");
            // Destroying twice (a stale handle) does nothing.
            Metal::destroy_buffer(b);
        }
    }
    flush_new_images();
}

/// An anonymous mapping of at least `len` bytes starting at a 16 KiB boundary (the hardware
/// page), freed on drop.
struct Guest {
    base: *mut libc::c_void,
    map_len: usize,
    ptr: *mut u8,
}

impl Guest {
    fn new(len: usize) -> Guest {
        let map_len = len + 16384;
        let base = unsafe { libc::mmap(null_mut(), map_len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_ANON | libc::MAP_PRIVATE, -1, 0) };
        assert_ne!(base, libc::MAP_FAILED);
        let ptr = ((base as usize).next_multiple_of(16384)) as *mut u8;
        Guest { base, map_len, ptr }
    }
}

impl Drop for Guest {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.base, self.map_len) };
    }
}

/// Imports [ptr, ptr+len) and has the GPU double its first half into its second half: the GPU
/// reads guest bytes the CPU wrote after the import, and the CPU sees the GPU's writes in the
/// guest's own pages.
fn round_trip(ptr: *mut u8, len: usize) {
    let half = len / 8; // u32s per half
    let b = Metal::import_guest(ptr as u64, len as u64, BufUsage::STORAGE).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(b.ptr, ptr);
    assert_ne!(b.address, 0);
    assert_eq!(Metal::buffer_address(b.buffer), b.address);
    let obj = alloc_of_buffer(b.buffer);
    assert_eq!(obj.contents().as_ptr() as *mut u8, ptr, "no copy");
    assert_eq!(obj.length(), len);
    assert!(resident(obj.as_ref()));
    let words = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u32, len / 4) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = if i < half { i as u32 * 7 + 3 } else { 0 };
    }
    let ps = kernel("#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device uint* g [[buffer(0)]], uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) { g[n + i] = g[i] * 2u + 1u; }", "k");
    let t = table(1, 0);
    unsafe { t.setAddress_atIndex(b.address, 0) };
    run(
        |_| {},
        |enc| {
            enc.setComputePipelineState(&ps);
            enc.setArgumentTable(Some(&t));
            enc.dispatchThreads_threadsPerThreadgroup(MTLSize { width: half, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
        },
    );
    for i in 0..half {
        assert_eq!(words[half + i], (i as u32 * 7 + 3) * 2 + 1, "word {i} of {ptr:?}+{len:#x}");
    }
    Metal::destroy_buffer(b);
    assert!(!resident(obj.as_ref()));
    flush_new_images();
}

#[test]
fn import_guest_round_trip() {
    let g = Guest::new(64 * 1024);
    round_trip(g.ptr, 64 * 1024);
    eprintln!("import round trip: 64 KiB at a 16 KiB boundary");
}

/// The alignment no-copy buffers need in this process. An x86_64 process under Rosetta 2 has
/// 4 KiB pages, and Metal takes 4 KiB-aligned ranges there (on 16 KiB hardware pages): the round
/// trip works at a 4 KiB offset with a 4 KiB-multiple length. `import_guest` refuses less than a page.
#[test]
fn import_alignment_is_the_process_page() {
    let page = import_align() as usize;
    eprintln!("import alignment: process page {page}");
    let g = Guest::new(16 * 16384);
    round_trip(unsafe { g.ptr.add(page) }, 5 * page);
    if page < 16384 {
        // Not on a hardware page boundary, nor a multiple of one, and still in place.
        round_trip(unsafe { g.ptr.add(16384 + 3 * page) }, 3 * page);
    }
    assert!(Metal::import_guest(g.ptr as u64 + 1024, page as u64, BufUsage::STORAGE).is_err());
    assert!(Metal::import_guest(g.ptr as u64, page as u64 + 1024, BufUsage::STORAGE).is_err());
    // Below the documented rule: macOS 26 takes (and the GPU uses correctly) even 16-byte aligned
    // ranges, API validation included (measured). The backend keeps to the documented page.
    let opts = MTLResourceOptions::StorageModeShared;
    let raw = unsafe { device().dev.newBufferWithBytesNoCopy_length_options_deallocator(NonNull::new(g.ptr.add(1024) as *mut c_void).unwrap(), page, opts, None) };
    eprintln!("import alignment: Metal takes a 1 KiB-aligned range: {}", raw.is_some());
}

fn img(format: Format, dim: ImageDim, w: u32, h: u32, n: u32, levels: u32, usage: ImageUsage, cube: bool, mutable_format: bool) -> ImageDesc {
    ImageDesc { format, dim, width: w, height: h, depth_or_layers: n, levels, usage, cube, mutable_format, block_views: false, samples: 1 }
}

fn view(format: Format, dim: ViewDim, aspects: Aspects, levels: (u32, u32), layers: (u32, u32), usage: ViewUsage, swizzle: [Swizzle; 4]) -> ViewDesc {
    ViewDesc { format, dim, swizzle, range: Subresources { aspects, base_level: levels.0, levels: levels.1, base_layer: layers.0, layers: layers.1 }, usage, min_lod: 1.5 }
}

const RGBA: [Swizzle; 4] = [Swizzle::R, Swizzle::G, Swizzle::B, Swizzle::A];
const BGR1: [Swizzle; 4] = [Swizzle::B, Swizzle::G, Swizzle::R, Swizzle::One];
const R: u32 = Subresources::REMAINING;

#[test]
fn images_and_views() {
    let s = ImageUsage::SAMPLED | ImageUsage::TRANSFER_DST;
    let st = s | ImageUsage::STORAGE;
    let ds = ImageUsage::SAMPLED | ImageUsage::DEPTH_TARGET;
    let c = Aspects::COLOR;
    let (dep, sten) = (Aspects::DEPTH, Aspects::STENCIL);
    use MTLPixelFormat as P;
    use MTLTextureType as T;
    use ViewDim as V;
    struct Case {
        image: ImageDesc,
        image_type: T,
        /// view, then expected: type, format, base level, levels, base slice, array length, swizzle
        views: Vec<(ViewDesc, T, P, usize, usize, usize, usize, [Swizzle; 4])>,
    }
    let f = Format::R8G8B8A8_UNORM;
    let cases = vec![
        Case {
            image: img(f, ImageDim::D2, 64, 32, 1, 4, st, false, false),
            image_type: T::Type2D,
            views: vec![
                (view(f, V::D2, c, (0, R), (0, R), ViewUsage::Sampled, BGR1), T::Type2D, P::RGBA8Unorm, 0, 4, 0, 1, BGR1),
                (view(f, V::D2, c, (1, R), (0, 1), ViewUsage::Sampled, RGBA), T::Type2D, P::RGBA8Unorm, 1, 3, 0, 1, RGBA),
                (view(f, V::D2Array, c, (2, 1), (0, R), ViewUsage::Storage, BGR1), T::Type2DArray, P::RGBA8Unorm, 2, 1, 0, 1, RGBA),
            ],
        },
        Case {
            image: img(f, ImageDim::D2, 32, 32, 8, 3, st, false, false),
            image_type: T::Type2DArray,
            views: vec![
                (view(f, V::D2, c, (0, 1), (3, 1), ViewUsage::Sampled, BGR1), T::Type2D, P::RGBA8Unorm, 0, 1, 3, 1, BGR1),
                (view(f, V::D2Array, c, (1, R), (2, R), ViewUsage::Sampled, RGBA), T::Type2DArray, P::RGBA8Unorm, 1, 2, 2, 6, RGBA),
                (view(f, V::D2Array, c, (0, 1), (0, R), ViewUsage::Storage, BGR1), T::Type2DArray, P::RGBA8Unorm, 0, 1, 0, 8, RGBA),
            ],
        },
        Case {
            image: img(f, ImageDim::D2, 16, 16, 6, 5, st, true, false),
            image_type: T::TypeCube,
            views: vec![
                (view(f, V::Cube, c, (0, R), (0, R), ViewUsage::Sampled, BGR1), T::TypeCube, P::RGBA8Unorm, 0, 5, 0, 1, BGR1),
                (view(f, V::D2Array, c, (2, 1), (0, R), ViewUsage::Storage, RGBA), T::Type2DArray, P::RGBA8Unorm, 2, 1, 0, 6, RGBA),
                (view(f, V::D2, c, (0, 1), (4, 1), ViewUsage::Sampled, RGBA), T::Type2D, P::RGBA8Unorm, 0, 1, 4, 1, RGBA),
            ],
        },
        Case {
            image: img(f, ImageDim::D2, 16, 16, 12, 1, s, true, false),
            image_type: T::TypeCubeArray,
            views: vec![
                (view(f, V::CubeArray, c, (0, R), (0, R), ViewUsage::Sampled, RGBA), T::TypeCubeArray, P::RGBA8Unorm, 0, 1, 0, 2, RGBA),
                (view(f, V::Cube, c, (0, R), (6, 6), ViewUsage::Sampled, BGR1), T::TypeCube, P::RGBA8Unorm, 0, 1, 6, 1, BGR1),
                (view(f, V::D2Array, c, (0, R), (0, R), ViewUsage::Any, RGBA), T::Type2DArray, P::RGBA8Unorm, 0, 1, 0, 12, RGBA),
            ],
        },
        Case {
            image: img(f, ImageDim::D3, 16, 16, 8, 2, st, false, false),
            image_type: T::Type3D,
            views: vec![
                (view(f, V::D3, c, (0, R), (0, R), ViewUsage::Sampled, BGR1), T::Type3D, P::RGBA8Unorm, 0, 2, 0, 1, BGR1),
                (view(f, V::D3, c, (1, 1), (0, R), ViewUsage::Storage, BGR1), T::Type3D, P::RGBA8Unorm, 1, 1, 0, 1, RGBA),
            ],
        },
        // Reinterpreted (mutable) colour: RGBA8 as R32_UINT storage and as sRGB.
        Case {
            image: img(f, ImageDim::D2, 16, 16, 1, 1, st, false, true),
            image_type: T::Type2D,
            views: vec![
                (view(Format::R32_UINT, V::D2, c, (0, R), (0, R), ViewUsage::Storage, BGR1), T::Type2D, P::R32Uint, 0, 1, 0, 1, RGBA),
                (view(Format::R8G8B8A8_SRGB, V::D2, c, (0, R), (0, R), ViewUsage::Sampled, BGR1), T::Type2D, P::RGBA8Unorm_sRGB, 0, 1, 0, 1, BGR1),
            ],
        },
        // An sRGB image written through a UNORM storage view.
        Case {
            image: img(Format::R8G8B8A8_SRGB, ImageDim::D2, 16, 16, 1, 1, st, false, true),
            image_type: T::Type2D,
            views: vec![(view(f, V::D2, c, (0, R), (0, R), ViewUsage::Storage, RGBA), T::Type2D, P::RGBA8Unorm, 0, 1, 0, 1, RGBA)],
        },
        // BC1 without alpha: alpha reads as one through any swizzle that selects it.
        Case {
            image: img(Format::BC1_RGB_UNORM_BLOCK, ImageDim::D2, 64, 64, 1, 3, s, false, false),
            image_type: T::Type2D,
            views: vec![
                (view(Format::BC1_RGB_UNORM_BLOCK, V::D2, c, (0, R), (0, R), ViewUsage::Sampled, RGBA), T::Type2D, P::BC1_RGBA, 0, 3, 0, 1, [Swizzle::R, Swizzle::G, Swizzle::B, Swizzle::One]),
                (
                    view(Format::BC1_RGB_UNORM_BLOCK, V::D2, c, (0, R), (0, R), ViewUsage::Sampled, [Swizzle::A, Swizzle::R, Swizzle::Zero, Swizzle::A]),
                    T::Type2D,
                    P::BC1_RGBA,
                    0,
                    3,
                    0,
                    1,
                    [Swizzle::One, Swizzle::R, Swizzle::Zero, Swizzle::One],
                ),
                (view(Format::BC1_RGBA_UNORM_BLOCK, V::D2, c, (0, R), (0, R), ViewUsage::Sampled, RGBA), T::Type2D, P::BC1_RGBA, 0, 3, 0, 1, RGBA),
            ],
        },
        // Depth and stencil planes.
        Case {
            image: img(Format::D32_SFLOAT_S8_UINT, ImageDim::D2, 32, 32, 1, 1, ds, false, false),
            image_type: T::Type2D,
            views: vec![
                (view(Format::D32_SFLOAT_S8_UINT, V::D2, dep, (0, R), (0, R), ViewUsage::Sampled, RGBA), T::Type2D, P::Depth32Float_Stencil8, 0, 1, 0, 1, RGBA),
                (view(Format::D32_SFLOAT_S8_UINT, V::D2, sten, (0, R), (0, R), ViewUsage::Sampled, RGBA), T::Type2D, P::X32_Stencil8, 0, 1, 0, 1, RGBA),
                (view(Format::D32_SFLOAT_S8_UINT, V::D2, dep | sten, (0, R), (0, R), ViewUsage::Any, RGBA), T::Type2D, P::Depth32Float_Stencil8, 0, 1, 0, 1, RGBA),
            ],
        },
        Case {
            image: img(Format::D24_UNORM_S8_UINT, ImageDim::D2, 32, 32, 4, 1, ds, false, false),
            image_type: T::Type2DArray,
            views: vec![
                (view(Format::D24_UNORM_S8_UINT, V::D2Array, dep, (0, R), (1, R), ViewUsage::Sampled, RGBA), T::Type2DArray, P::Depth32Float_Stencil8, 0, 1, 1, 3, RGBA),
                (view(Format::D24_UNORM_S8_UINT, V::D2, sten, (0, R), (2, 1), ViewUsage::Sampled, RGBA), T::Type2D, P::X32_Stencil8, 0, 1, 2, 1, RGBA),
            ],
        },
        Case {
            image: img(Format::S8_UINT, ImageDim::D2, 32, 32, 1, 1, ds, false, false),
            image_type: T::Type2D,
            views: vec![(view(Format::S8_UINT, V::D2, sten, (0, R), (0, R), ViewUsage::Sampled, RGBA), T::Type2D, P::Stencil8, 0, 1, 0, 1, RGBA)],
        },
        Case {
            image: img(Format::D32_SFLOAT, ImageDim::D2, 32, 32, 6, 1, ds, true, false),
            image_type: T::TypeCube,
            views: vec![
                (view(Format::D32_SFLOAT, V::Cube, dep, (0, R), (0, R), ViewUsage::Sampled, RGBA), T::TypeCube, P::Depth32Float, 0, 1, 0, 1, RGBA),
                (view(Format::D32_SFLOAT, V::D2, dep, (0, R), (5, 1), ViewUsage::Any, RGBA), T::Type2D, P::Depth32Float, 0, 1, 5, 1, RGBA),
            ],
        },
    ];
    let mut n_views = 0;
    for case in &cases {
        let (image, mem, bytes) = Metal::create_image(&case.image, false).unwrap_or_else(|e| panic!("{e}"));
        assert!(bytes > 0);
        let tex = alloc_of_image(image);
        assert_eq!(tex.textureType(), case.image_type, "{:?}", case.image);
        assert_eq!(tex.mipmapLevelCount(), case.image.levels as usize);
        assert_eq!(tex.storageMode(), MTLStorageMode::Private);
        assert_eq!(MTLResource::allocatedSize(&*tex) as u64, bytes);
        assert_ne!(image_resource_id(image), 0);
        assert!(resident(tex.as_ref()));
        for (vd, ty, pf, base_level, levels, base_slice, array_len, sw) in &case.views {
            let v = Metal::create_view(image, vd).unwrap_or_else(|e| panic!("{e}"));
            let vt = unsafe { view_object(v) }.unwrap();
            let what = format!("{vd:?} of {:?}", case.image);
            assert_eq!(vt.textureType(), *ty, "{what}");
            assert_eq!(vt.pixelFormat(), *pf, "{what}");
            assert_eq!(vt.parentRelativeLevel(), *base_level, "{what}");
            assert_eq!(vt.mipmapLevelCount(), *levels, "{what}");
            assert_eq!(vt.parentRelativeSlice(), *base_slice, "{what}");
            assert_eq!(vt.arrayLength(), *array_len, "{what}");
            let got = vt.swizzle();
            let want = [sw[0], sw[1], sw[2], sw[3]].map(state::swizzle);
            assert_eq!([got.red, got.green, got.blue, got.alpha], want, "{what}");
            assert_ne!(view_resource_id(v), 0);
            Metal::destroy_view(v);
            assert_eq!(view_resource_id(v), 0);
            n_views += 1;
        }
        // Out of range: refused, not wrapped.
        let bad = view(case.image.format, ViewDim::D2, Aspects::COLOR, (case.image.levels, 1), (0, 1), ViewUsage::Sampled, RGBA);
        assert!(Metal::create_view(image, &bad).is_err());
        Metal::destroy_image(image, mem);
        // (Another test's submission may have its first clear in flight: it leaves after that.)
        cleared(&tex);
        flush_new_images();
        assert!(!resident(tex.as_ref()));
        assert!(Metal::create_view(image, &case.views[0].0).is_err(), "view of a destroyed image");
    }
    assert!(Metal::create_image(&img(f, ImageDim::D2, 16, 16, 7, 1, s, true, false), false).is_err(), "cube with 7 layers");
    assert!(!Metal::caps().view_min_lod);
    flush_new_images();
    eprintln!("images and views: {} images, {n_views} views", cases.len());
}

/// For every format: an image with exactly the uses `format_caps` claims is made (and passes API
/// validation under MTL_DEBUG_LAYER=1); claimed storage is written by a kernel, claimed colour
/// and depth targets are cleared by a render pass, and the written texels are read back.
#[test]
fn format_caps_hold() {
    let d = device();
    let src = "#include <metal_stdlib>\nusing namespace metal;\n\
        kernel void wf(texture2d<float, access::write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) { t.write(float4(1.0), p); }\n\
        kernel void wu(texture2d<uint, access::write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) { t.write(uint4(1u), p); }\n\
        kernel void wi(texture2d<int, access::write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) { t.write(int4(1), p); }\n";
    let (wf, wu, wi) = (kernel(src, "wf"), kernel(src, "wu"), kernel(src, "wi"));
    const W: usize = 16;
    let (mut n, mut stored, mut rendered, mut depth, mut filtered) = (0, 0, 0, 0, 0);
    for &f in Format::ALL {
        let caps = Metal::format_caps(f);
        // (Metal has no 64-bit one-channel pixel format: the R64 views of 64-bit image atomics,
        // which translations here never ask for, `rdna::translate::image_int64_atomics`.)
        if matches!(f, Format::UNDEFINED | Format::R64_UINT | Format::R64_SINT) {
            assert!(caps.is_empty(), "{f:?}");
            continue;
        }
        assert!(caps.contains(FormatCaps::SAMPLED), "{f:?}");
        let (pf, _) = pixel_format(f).unwrap();
        assert!(!(caps.contains(FormatCaps::STORAGE) && is_depth_stencil(pf)));
        let mut usage = ImageUsage::SAMPLED | ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST;
        for (c, u) in [(FormatCaps::STORAGE, ImageUsage::STORAGE), (FormatCaps::COLOR_TARGET, ImageUsage::COLOR_TARGET), (FormatCaps::DEPTH_TARGET, ImageUsage::DEPTH_TARGET)] {
            if caps.contains(c) {
                usage |= u;
            }
        }
        let (image, mem, _) = Metal::create_image(&img(f, ImageDim::D2, W as u32, W as u32, 1, 1, usage, false, false), false).unwrap_or_else(|e| panic!("{f:?} {caps:?}: {e}"));
        let tex = alloc_of_image(image);
        n += 1;
        if caps.contains(FormatCaps::FILTER_LINEAR) {
            filtered += 1;
        }
        let name = f.name().unwrap();
        let texel = f.texel_bytes() as usize;
        let readback = Metal::create_buffer((W * W * texel.max(4)) as u64, BufUsage::TRANSFER_DST, Placement::Host).unwrap();
        let rb = alloc_of_buffer(readback.buffer);
        let check_written = |what: &str| {
            let bytes = unsafe { std::slice::from_raw_parts(readback.ptr, W * W * texel) };
            for (i, t) in bytes.chunks(texel).enumerate() {
                assert!(t.iter().any(|b| *b != 0), "{f:?}: {what} left texel {i} unwritten");
            }
        };
        let copy = |enc: &Enc| unsafe {
            enc.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &tex,
                0,
                0,
                MTLOrigin { x: 0, y: 0, z: 0 },
                MTLSize { width: W, height: W, depth: 1 },
                &rb,
                0,
                W * texel,
                W * W * texel,
            )
        };
        if caps.contains(FormatCaps::STORAGE) {
            let v = Metal::create_view(image, &view(f, ViewDim::D2, Aspects::COLOR, (0, 1), (0, 1), ViewUsage::Storage, RGBA)).unwrap();
            let t = table(0, 1);
            unsafe { t.setTexture_atIndex(objc2_metal::MTLResourceID::from_raw(view_resource_id(v)), 0) };
            let ps = if name.contains("UINT") { &wu } else if name.contains("SINT") { &wi } else { &wf };
            unsafe { readback.ptr.write_bytes(0, W * W * texel) };
            run(
                |_| {},
                |enc| {
                    enc.setComputePipelineState(ps);
                    enc.setArgumentTable(Some(&t));
                    enc.dispatchThreads_threadsPerThreadgroup(MTLSize { width: W, height: W, depth: 1 }, MTLSize { width: 8, height: 8, depth: 1 });
                    enc.barrierAfterEncoderStages_beforeEncoderStages_visibilityOptions(MTLStages::Dispatch, MTLStages::Blit, MTL4VisibilityOptions::Device);
                    copy(enc);
                },
            );
            check_written("a storage write");
            Metal::destroy_view(v);
            stored += 1;
        }
        if caps.contains(FormatCaps::COLOR_TARGET) {
            unsafe { readback.ptr.write_bytes(0, W * W * texel) };
            run(
                |cb| {
                    let rp = MTL4RenderPassDescriptor::new();
                    let a = unsafe { rp.colorAttachments().objectAtIndexedSubscript(0) };
                    a.setTexture(Some(&tex));
                    a.setLoadAction(MTLLoadAction::Clear);
                    a.setStoreAction(MTLStoreAction::Store);
                    a.setClearColor(MTLClearColor { red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0 });
                    let enc = cb.renderCommandEncoderWithDescriptor(&rp).expect("render encoder");
                    enc.endEncoding();
                },
                |enc| copy(enc),
            );
            check_written("a colour clear");
            rendered += 1;
        }
        if caps.contains(FormatCaps::DEPTH_TARGET) {
            // A clear of each plane the format has (validation checks the attachment).
            run(
                |cb| {
                    let rp = MTL4RenderPassDescriptor::new();
                    if pf != MTLPixelFormat::Stencil8 {
                        let a = rp.depthAttachment();
                        a.setTexture(Some(&tex));
                        a.setLoadAction(MTLLoadAction::Clear);
                        a.setStoreAction(MTLStoreAction::Store);
                        a.setClearDepth(0.5);
                    }
                    if matches!(pf, MTLPixelFormat::Stencil8 | MTLPixelFormat::Depth32Float_Stencil8) {
                        let a = rp.stencilAttachment();
                        a.setTexture(Some(&tex));
                        a.setLoadAction(MTLLoadAction::Clear);
                        a.setStoreAction(MTLStoreAction::Store);
                    }
                    let enc = cb.renderCommandEncoderWithDescriptor(&rp).expect("render encoder");
                    enc.endEncoding();
                },
                |_| {},
            );
            depth += 1;
        }
        Metal::destroy_buffer(readback);
        Metal::destroy_image(image, mem);
    }
    flush_new_images();
    eprintln!(
        "format caps: {n} formats made with their claimed uses; {stored} storage-written, {rendered} colour-cleared, {depth} depth/stencil-cleared, {filtered} filterable; 32-bit float filtering: {}",
        d.dev.supports32BitFloatFiltering()
    );
}

#[test]
fn samplers_keep_their_shader_bias() {
    let d = SamplerDesc {
        mag: Filter::Linear,
        min: Filter::Linear,
        mip: Filter::Linear,
        address: [AddressMode::MirrorClampToEdge, AddressMode::ClampToBorder, AddressMode::Repeat],
        lod_bias: -0.75,
        min_lod: 0.0,
        max_lod: 8.0,
        anisotropy: Some(4.0),
        compare: Some(CompareOp::Less),
        border: BorderColor::OpaqueWhite,
    };
    let s = Metal::create_sampler(&d).unwrap();
    let s0 = Metal::create_sampler(&SamplerDesc { lod_bias: 0.0, compare: None, ..d }).unwrap();
    assert_ne!(s, s0);
    let apple10 = device().caps.sampler_lod_bias;
    assert_eq!(sampler_shader_bias(s), if apple10 { 0.0 } else { -0.75 });
    assert_eq!(sampler_shader_bias(s0), 0.0);
    assert_ne!(sampler_resource_id(s), 0);
    assert!(unsafe { sampler_object(s) }.is_some());
    Metal::destroy_sampler(s);
    assert_eq!(sampler_resource_id(s), 0);
    assert_eq!(sampler_shader_bias(s), 0.0);
    Metal::destroy_sampler(s0);
    assert!(Metal::caps().mirror_clamp);
}

/// Handles: null is Default, slots are reused under a new generation, stale handles miss.
#[test]
fn handle_table_generations() {
    static T: Table<Mtl<dyn MTLBuffer>> = Table::new();
    let mk = || device().dev.newBufferWithLength_options(16, MTLResourceOptions::StorageModeShared).unwrap();
    assert_eq!(Buffer::default(), Buffer::NULL);
    assert!(T.meta(0).is_none());
    let a = T.insert(mk(), [1, 2]).ok().unwrap();
    let b = T.insert(mk(), [3, 4]).ok().unwrap();
    assert_eq!((a as u32, b as u32), (1, 2));
    assert_eq!(T.meta(a), Some([1, 2]));
    assert!(T.remove(a).is_some());
    assert!(T.remove(a).is_none());
    let c = T.insert(mk(), [5, 6]).ok().unwrap();
    assert_eq!(c as u32, a as u32, "slot reused");
    assert_ne!(c, a, "new generation");
    assert!(T.meta(a).is_none());
    assert_eq!(T.meta(c), Some([5, 6]));
    assert_eq!(T.len(), 2);
    // Lookups from many threads while another creates and destroys.
    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(|| {
                for _ in 0..10_000 {
                    assert_eq!(T.meta(b), Some([3, 4]));
                }
            });
        }
        sc.spawn(|| {
            for i in 0..2_000 {
                let x = T.insert(mk(), [i, i]).ok().unwrap();
                assert_eq!(T.meta(x), Some([i, i]));
                T.remove(x).unwrap();
            }
        });
    });
    T.remove(b);
    T.remove(c);
    assert_eq!(T.len(), 0);
}

#[test]
fn residency_batches_and_commits() {
    // Enough creations to wake the committing thread many times: with it and submissions both
    // committing, every buffer is in the set, and all leave on destroy.
    let bufs: Vec<_> = (0..266).map(|_| Metal::create_buffer(256, BufUsage::STORAGE, Placement::Device).unwrap()).collect();
    let objs: Vec<_> = bufs.iter().map(|b| alloc_of_buffer(b.buffer)).collect();
    assert!(objs.iter().all(|o| resident(o.as_ref())));
    for b in bufs {
        Metal::destroy_buffer(b);
    }
    assert!(objs.iter().all(|o| !resident(o.as_ref())));
    flush_new_images();
}


/// `DS_LANE_FAST=ballot` and `DS_FUNNEL_LOADS=1` (rdna::translate) against the forms they replace,
/// as Metal runs them: a wave64 ballot over a 64-invocation group from one simd ballot shifted
/// to the simdgroup's first local index (where `li - lane` is the same in its invocations) and
/// from the OR reductions; the low dword of a dword pair shifted right by 0-24 bits with one
/// 64-bit shift and with 32-bit shifts. Every invocation writes both; they must agree.
#[test]
fn lane_fast_forms_agree() {
    let src = r#"#include <metal_stdlib>
using namespace metal;
kernel void k(device uint* g [[buffer(0)]], uint li [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint grp [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint slot[2];
    if (li < 2u) atomic_store_explicit(&slot[li], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint seed = g[grp * 64u + li];
    bool c = (seed & 1u) != 0u;
    uint bit = c ? (1u << (li & 31u)) : 0u;
    uint lo_part = li < 32u ? bit : 0u, hi_part = li < 32u ? 0u : bit;
    uint s_lo = simd_or(lo_part), s_hi = simd_or(hi_part);
    if (simd_is_first()) { atomic_fetch_or_explicit(&slot[0], s_lo, memory_order_relaxed); atomic_fetch_or_explicit(&slot[1], s_hi, memory_order_relaxed); }
    uint base = li - lane;
    bool same = simd_all(simd_broadcast_first(base) == base);
    uint f_lo = 0u, f_hi = 0u;
    if (same) {
        ulong b = (ulong)(simd_vote::vote_t)simd_ballot(c);
        ulong m = b << (base & 63u);
        f_lo = uint(m); f_hi = uint(m >> 32);
    }
    uint out = 64u * 1024u + (grp * 64u + li) * 8u;
    g[out + 0] = s_lo; g[out + 1] = s_hi; g[out + 2] = f_lo; g[out + 3] = f_hi; g[out + 4] = same ? 1u : 0u;
    uint lo = seed * 2654435761u, hi = seed ^ 0x9e3779b9u, sh = (seed >> 3) & 24u;
    uint wide = uint((as_type<ulong>(uint2(lo, hi))) >> ulong(sh));
    uint fun = sh == 0u ? lo : ((lo >> sh) | (hi << (32u - sh)));
    g[out + 5] = wide; g[out + 6] = fun;
}"#;
    let ps = kernel(src, "k");
    let groups = 64usize;
    let words = 64 * 1024 + groups * 64 * 8;
    let b = Metal::create_buffer((words * 4) as u64, BufUsage::STORAGE | BufUsage::ADDRESS, Placement::Host).expect("buffer");
    let g = unsafe { std::slice::from_raw_parts_mut(b.ptr as *mut u32, words) };
    let mut x = 0x1234_5678u32;
    for w in g.iter_mut().take(groups * 64) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *w = x;
    }
    let t = table(1, 0);
    unsafe { t.setAddress_atIndex(b.address, 0) };
    run(
        |_| {},
        |enc| {
            enc.setComputePipelineState(&ps);
            enc.setArgumentTable(Some(&t));
            enc.dispatchThreadgroups_threadsPerThreadgroup(MTLSize { width: groups, height: 1, depth: 1 }, MTLSize { width: 64, height: 1, depth: 1 });
        },
    );
    let mut fast = 0;
    for i in 0..groups * 64 {
        let o = &g[64 * 1024 + i * 8..64 * 1024 + i * 8 + 8];
        if o[4] == 1 {
            fast += 1;
            assert_eq!((o[2], o[3]), (o[0], o[1]), "ballot of invocation {i}");
        }
        assert_eq!(o[5], o[6], "funnel shift of invocation {i}");
    }
    // (The reductions' halves per simdgroup: each simdgroup holds only its own lanes' bits.)
    assert_eq!(fast, groups * 64, "simdgroups of consecutive local indices");
    Metal::destroy_buffer(b);
    flush_new_images();
}

/// Commits the clears of new images and waits for `tex`'s.
fn cleared(tex: &ProtocolObject<dyn MTLTexture>) {
    flush_new_images();
    let t0 = std::time::Instant::now();
    while gpu::zeroing_pending(tex) {
        assert!(t0.elapsed().as_secs() < 10, "the clear did not finish");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// An image destroyed before its first clear is done: a clear not committed yet is dropped, one
/// in flight keeps the texture in the residency set until the GPU is done with it. (A clear of a
/// texture outside the set faults, and other command buffers' results went missing with it.)
#[test]
fn an_image_destroyed_young_is_not_cleared_outside_the_residency_set() {
    let new = || {
        let (image, mem, _) = Metal::create_image(&img(Format::R8G8B8A8_UNORM, ImageDim::D2, 256, 256, 1, 1, ImageUsage::SAMPLED | ImageUsage::TRANSFER_DST, false, false), false).unwrap_or_else(|e| panic!("{e}"));
        (image, mem, alloc_of_image(image))
    };
    use crate::gpu::hal::GpuBackend as _;
    // The queue held by a wait for the host (nothing asserted until it is let go): no clear committed after it runs.
    let host = Metal::create_timeline(0).unwrap();
    Metal::submit(crate::gpu::hal::Queue::Main, &[], &[(host, 1, crate::gpu::hal::Wait::All)], &[], None).unwrap();
    let (image, mem, tex) = new();
    flush_new_images();
    let in_flight = gpu::zeroing_pending(&tex);
    Metal::destroy_image(image, mem);
    let held = resident(tex.as_ref());
    // (Never committed: gone at once. Another test may commit it first: then as the one above.)
    let (image, mem, young) = new();
    Metal::destroy_image(image, mem);
    let gone = !gpu::zeroing_pending(&young) || resident(young.as_ref());
    Metal::signal_timeline(host, 1).unwrap();
    assert!(in_flight, "its clear was committed and waits");
    assert!(held, "resident while its clear is in flight");
    assert!(gone, "no clear to come outside the set");
    for t in [&tex, &young] {
        cleared(t);
        flush_new_images();
        assert!(!resident(t.as_ref()), "left the set once cleared");
    }
    Metal::destroy_timeline(host);
}

/// `set_purgeable` (DS_PURGEABLE's parked textures): volatile takes the texture out of the
/// residency set and `purged` reads its state without changing it; kept again it is back in the
/// set, and reports its memory kept (nothing pressed the OS in between).
#[test]
fn purgeable_round_trip() {
    let (image, mem, _) = Metal::create_image(&img(Format::R8G8B8A8_UNORM, ImageDim::D2, 256, 256, 4, 1, ImageUsage::SAMPLED | ImageUsage::TRANSFER_DST, false, false), false).unwrap_or_else(|e| panic!("{e}"));
    let tex = alloc_of_image(image);
    assert!(resident(tex.as_ref()), "a new image is resident");
    // (Its first clear needs it in the set: not volatile before that is done.)
    assert_eq!(Metal::set_purgeable(image, true), None, "refused while its clear is to come");
    cleared(&tex);
    assert!(Metal::set_purgeable(image, true).is_some());
    assert!(!resident(tex.as_ref()), "a volatile image leaves the residency set");
    assert_eq!(Metal::purged(image), Some(false));
    assert_eq!(Metal::purged(image), Some(false), "reading the state leaves it volatile");
    assert_eq!(Metal::set_purgeable(image, false), Some(true), "kept again with its memory");
    assert!(resident(tex.as_ref()), "kept again: back in the residency set");
    Metal::destroy_image(image, mem);
}

/// A placement-sparse texture with its top level unmapped (`TextureMemory`'s dropped mips): the
/// levels below it and the mip tail mapped from a placement heap take uploads, and a sampler whose
/// least level of detail is 1 never reads the top level, explicit levels included; size queries
/// stay the whole texture's.
#[test]
fn sparse_texture_without_its_top_level() {
    use objc2_metal::{MTL4UpdateSparseTextureMappingOperation as Op, MTLPixelFormat, MTLRegion, MTLSparsePageSize, MTLSparseTextureMappingMode as Mode, MTLStorageMode, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage};
    const W: usize = 1024;
    let levels = 11usize;
    let d = device();
    let td = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(MTLPixelFormat::RGBA8Unorm, W, W, true) };
    td.setStorageMode(MTLStorageMode::Private);
    td.setUsage(MTLTextureUsage::ShaderRead);
    td.setPlacementSparsePageSize(MTLSparsePageSize::Size64);
    let tex = d.dev.newTextureWithDescriptor(&td).expect("a placement-sparse texture");
    assert!(tex.isSparse());
    let tile = unsafe { d.dev.sparseTileSizeWithTextureType_pixelFormat_sampleCount_sparsePageSize(MTLTextureType::Type2D, MTLPixelFormat::RGBA8Unorm, 1, MTLSparsePageSize::Size64) };
    let tail = tex.firstMipmapInTail();
    let tail_tiles = (tex.tailSizeInBytes() as u64).div_ceil(SPARSE_PAGE) as usize;
    eprintln!("tile {}x{}, tail from level {tail}, {} bytes", tile.width, tile.height, tex.tailSizeInBytes());
    let mut ops = Vec::new();
    let mut at = 0usize;
    for l in 1..tail.min(levels) {
        let (w, h) = ((W >> l).max(1).div_ceil(tile.width), (W >> l).max(1).div_ceil(tile.height));
        ops.push(Op { mode: Mode::Map, textureRegion: MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: w, height: h, depth: 1 } }, textureLevel: l, textureSlice: 0, heapOffset: at });
        at += w * h;
    }
    if tail < levels {
        ops.push(Op { mode: Mode::Map, textureRegion: MTLRegion { origin: MTLOrigin { x: 0, y: 0, z: 0 }, size: MTLSize { width: tail_tiles, height: 1, depth: 1 } }, textureLevel: tail, textureSlice: 0, heapOffset: at });
        at += tail_tiles;
    }
    let whole = d.dev.heapTextureSizeAndAlignWithDescriptor(&td).size as u64;
    eprintln!("mapped {} KiB of {} KiB", at as u64 * SPARSE_PAGE >> 10, whole >> 10);
    let block = sparse_block(at as u64 * SPARSE_PAGE).unwrap_or_else(|e| panic!("{e}"));
    super::gpu::sparse_texture_map(&tex, block, &ops).unwrap_or_else(|e| panic!("{e}"));
    super::resident_add(tex.as_ref());
    // Level l holds (20 l, 0, 0, 255).
    let staging = Metal::create_buffer((W * W * 4) as u64, BufUsage::STORAGE | BufUsage::ADDRESS, Placement::Host).expect("buffer");
    let sb = alloc_of_buffer(staging.buffer);
    let out = Metal::create_buffer(256, BufUsage::STORAGE | BufUsage::ADDRESS, Placement::Host).expect("buffer");
    let src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device float4* o [[buffer(0)]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], uint i [[thread_position_in_grid]]) {\n float2 uv = float2(0.5);\n if (i == 0) o[0] = t.sample(s, uv, level(0.0));\n if (i == 1) o[1] = t.sample(s, uv, level(3.0));\n if (i == 2) o[2] = t.sample(s, uv, gradient2d(float2(0.0), float2(0.0)));\n if (i == 3) o[3] = t.sample(s, uv, level(0.4));\n if (i == 4) o[4] = float4(t.get_width(0), t.get_height(0), t.get_num_mip_levels(), t.get_width(1));\n}";
    let ps = kernel(src, "k");
    let s = Metal::create_sampler(&SamplerDesc { mag: Filter::Nearest, min: Filter::Nearest, mip: Filter::Nearest, address: [AddressMode::ClampToEdge; 3], lod_bias: 0.0, min_lod: 1.0, max_lod: 16.0, anisotropy: None, compare: None, border: BorderColor::TransparentBlack }).unwrap();
    let atd = MTL4ArgumentTableDescriptor::new();
    atd.setMaxBufferBindCount(1);
    atd.setMaxTextureBindCount(1);
    atd.setMaxSamplerStateBindCount(1);
    let t = d.dev.newArgumentTableWithDescriptor_error(&atd).expect("argument table");
    unsafe { t.setAddress_atIndex(out.address, 0) };
    unsafe { t.setTexture_atIndex(tex.gpuResourceID(), 0) };
    unsafe { t.setSamplerState_atIndex(objc2_metal::MTLResourceID::from_raw(sampler_resource_id(s)), 0) };
    let px = unsafe { std::slice::from_raw_parts_mut(staging.ptr as *mut u32, W * W) };
    for l in 1..levels {
        let w = (W >> l).max(1);
        px[..w * w].fill(0xff00_0000 | (20 * l as u32));
        run(
            |_| {},
            |enc| unsafe {
                enc.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(&sb, 0, w * 4, w * w * 4, MTLSize { width: w, height: w, depth: 1 }, &tex, 0, l, MTLOrigin { x: 0, y: 0, z: 0 });
            },
        );
    }
    run(
        |_| {},
        |enc| {
            enc.setComputePipelineState(&ps);
            enc.setArgumentTable(Some(&t));
            enc.dispatchThreads_threadsPerThreadgroup(MTLSize { width: 5, height: 1, depth: 1 }, MTLSize { width: 8, height: 1, depth: 1 });
        },
    );
    let o = unsafe { std::slice::from_raw_parts(out.ptr as *const [f32; 4], 5) };
    eprintln!("{o:?}");
    let lv = |v: [f32; 4]| (v[0] * 255.0 / 20.0).round() as u32;
    assert_eq!(lv(o[0]), 1, "level(0) clamped to 1");
    assert_eq!(lv(o[1]), 3, "level(3)");
    assert_eq!(lv(o[2]), 1, "zero gradients clamped to 1");
    assert_eq!(lv(o[3]), 1, "level(0.4) clamped to 1");
    assert_eq!(o[4], [W as f32, W as f32, levels as f32, (W / 2) as f32], "the whole texture's sizes");
    Metal::destroy_sampler(s);
    Metal::destroy_buffer(staging);
    Metal::destroy_buffer(out);
    super::resident_remove(ProtocolObject::from_retained(tex));
    sparse_free_block(block);
    flush_new_images();
}

/// `create_image_without_top` for the formats and shapes the title's large textures take: a
/// quarter of the memory without one level, a sixteenth without two, views of it made as of a
/// whole image's.
#[test]
fn images_without_their_top_levels() {
    for (format, layers) in [(Format::BC7_SRGB_BLOCK, 1), (Format::BC1_RGBA_UNORM_BLOCK, 1), (Format::BC3_UNORM_BLOCK, 4), (Format::R8G8B8A8_UNORM, 1)] {
        let d = img(format, ImageDim::D2, 2048, 2048, layers, 12, ImageUsage::SAMPLED | ImageUsage::TRANSFER_DST | ImageUsage::TRANSFER_SRC, false, false);
        let d = ImageDesc { mutable_format: true, ..d };
        let (_, _, whole) = Metal::create_image(&d, false).map(|(i, m, b)| { Metal::destroy_image(i, m); (i, m, b) }).unwrap();
        for drop in [1u32, 2] {
            let (image, mem, bytes, sparse_whole) = super::create_image_without_top(&d, drop).unwrap_or_else(|e| panic!("{e}")).unwrap_or_else(|| panic!("{format:?} x{layers} without {drop}"));
            eprintln!("{format:?} x{layers} without {drop}: {} of {} KiB (whole image {} KiB)", bytes >> 10, sparse_whole >> 10, whole >> 10);
            let share = bytes as f64 / whole as f64;
            assert!(share < if drop == 1 { 0.30 } else { 0.10 }, "{format:?} without {drop}: {share}");
            let v = Metal::create_view(image, &view(format, if layers > 1 { ViewDim::D2Array } else { ViewDim::D2 }, Aspects::COLOR, (0, 12), (0, layers), ViewUsage::Sampled, RGBA)).unwrap();
            Metal::destroy_view(v);
            Metal::destroy_image(image, mem);
        }
    }
    flush_new_images();
}

/// A large image let go is given out again for the same shape, reading as zero, and for no other
/// shape; beyond the budget, or below the least size, none is kept.
#[test]
fn large_images_are_given_out_again_as_zero() {
    let desc = |w| img(Format::R32G32B32A32_UINT, ImageDim::D2, w, 1024, 1, 1, ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED, false, false);
    let make = |w| Metal::create_image(&desc(w), false).expect("image");
    let id = |i: Image| unsafe { image_object(i) }.unwrap().gpuResourceID().to_raw();
    let tex = |i: Image| alloc_of_image(i);
    // (1,033 wide: a shape no other test makes. 16.1 MiB.)
    let (a, m, bytes) = make(1033);
    assert!(bytes >= SPARE_FROM);
    let out = Metal::create_buffer(bytes, BufUsage::TRANSFER_SRC | BufUsage::TRANSFER_DST, Placement::Host).unwrap();
    let words = 1033 * 1024 * 4usize;
    let mem = unsafe { std::slice::from_raw_parts_mut(out.ptr as *mut u32, words) };
    mem.fill(0xABCD_1234);
    let size = MTLSize { width: 1033, height: 1024, depth: 1 };
    let zero = MTLOrigin { x: 0, y: 0, z: 0 };
    let buf = alloc_of_buffer(out.buffer);
    let t = tex(a);
    run(|_| (), |e| unsafe { e.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(&buf, 0, 1033 * 16, 0, size, &t, 0, 0, zero) });
    drop(t);
    let was = id(a);
    let keep = |i: Image| { let t = IMAGES.remove(i.0).unwrap(); if let Some(t) = spare_keep_within(t, 64 << 20) { gpu::remove_after_zeroing(t) } };
    let _ = m;
    keep(a);
    let (other, om, _) = make(1032);
    assert_ne!(id(other), was, "another shape");
    let (b, bm, _) = make(1033);
    assert_eq!(id(b), was, "the same shape");
    let t = tex(b);
    run(|_| (), |e| unsafe { e.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(&t, 0, 0, zero, size, &buf, 0, 1033 * 16, 0) });
    drop(t);
    assert!(mem.iter().all(|w| *w == 0), "given out again with its old contents");
    // Nothing is kept beyond the budget.
    let t = IMAGES.remove(b.0).unwrap();
    let back = spare_keep_within(t, 8 << 20).expect("over the budget");
    gpu::remove_after_zeroing(back);
    let _ = bm;
    Metal::destroy_image(other, om);
    Metal::destroy_buffer(out);
    flush_new_images();
}
