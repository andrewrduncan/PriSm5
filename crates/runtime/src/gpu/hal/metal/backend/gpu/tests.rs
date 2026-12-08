//! `GpuBackend` on the real GPU. Run with `MTL_DEBUG_LAYER=1` as well (API validation).
//!
//! The SPIR-V stages here are compiled from the `.comp` files next to them (each names its
//! glslangValidator command). `translated_compute_stages` takes the runtime's own translated
//! stages from `METAL_SPV_IN` (default: ~/Games/regaliant-mac/spv-title) when they are there.

use super::*;
use crate::gpu::hal::{AddressMode, BorderColor, ImageDesc, ImageDim, ImageLayers, ImageUsage, Offset3D, ViewDesc, ViewDim, ViewUsage};

type M = Metal;

const MIX: &[u8] = include_bytes!("mix.spv");
const BASE: &[u8] = include_bytes!("base.spv");
const CHAIN: &[u8] = include_bytes!("chain.spv");

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

const SECOND: u64 = 1_000_000_000;

/// Records `f` into a fresh command buffer, submits it with a fence and waits.
fn one_shot(f: impl FnOnce(Cmd)) {
    let p = M::create_cmd_pool(Queue::Main, true).unwrap();
    let c = M::allocate_cmds(p, 1).unwrap()[0];
    M::begin(c, true).unwrap();
    f(c);
    M::end(c).unwrap();
    let fence = M::create_fence(false).unwrap();
    M::submit(Queue::Main, &[c], &[], &[], Some(fence)).unwrap();
    assert!(M::wait_fence(fence, 10 * SECOND).unwrap(), "GPU work did not finish");
    assert!(M::fence_status(fence).unwrap());
    M::destroy_fence(fence);
    M::destroy_cmd_pool(p);
}

fn host(size: u64) -> OwnedBuffer<Metal> {
    let b = M::create_buffer(size, BufUsage::STORAGE | BufUsage::TRANSFER_SRC | BufUsage::TRANSFER_DST, Placement::Host).unwrap();
    unsafe { b.ptr.write_bytes(0, size as usize) };
    b
}

fn bytes(b: &OwnedBuffer<Metal>) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(b.ptr, b.size as usize) }
}

fn u32s(b: &OwnedBuffer<Metal>) -> &mut [u32] {
    unsafe { std::slice::from_raw_parts_mut(b.ptr as *mut u32, b.size as usize / 4) }
}

fn image2d(format: Format, w: u32, h: u32, layers: u32, levels: u32, usage: ImageUsage) -> Image {
    let d = ImageDesc { format, dim: ImageDim::D2, width: w, height: h, depth_or_layers: layers, levels, usage: usage | ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST, cube: false, mutable_format: false };
    M::create_image(&d, false).unwrap_or_else(|e| panic!("{format:?}: {e}")).0
}

fn view(image: Image, format: Format, usage: ViewUsage) -> ImageView {
    let d = ViewDesc { format, dim: ViewDim::D2, swizzle: [Swizzle::R, Swizzle::G, Swizzle::B, Swizzle::A], range: Subresources::COLOR, usage, min_lod: 0.0 };
    M::create_view(image, &d).unwrap()
}

fn layers(aspect: Aspects, level: u32, base: u32, n: u32) -> ImageLayers {
    ImageLayers { aspect_mask: aspect, mip_level: level, base_array_layer: base, layer_count: n }
}

fn region(aspect: Aspects, w: u32, h: u32, d: u32, n: u32) -> BufferImageCopy {
    BufferImageCopy { image_subresource: layers(aspect, 0, 0, n), image_extent: Extent3D { width: w, height: h, depth: d }, ..Default::default() }
}

fn full() -> Stages {
    Stages::ALL
}

fn barrier(c: Cmd) {
    M::barrier(c, full(), full(), &[MemoryBarrier::new(crate::gpu::hal::Access::MEMORY_WRITE, crate::gpu::hal::Access::MEMORY_READ)], &[]);
}

fn mix_bindings() -> Vec<BindingDesc> {
    let c = ShaderStages::COMPUTE;
    let b = |binding, kind| BindingDesc { binding, kind, count: 1, stages: c };
    vec![b(0, DescKind::StorageBuffer), b(1, DescKind::StorageBuffer), b(2, DescKind::SampledImage), b(3, DescKind::StorageImage), b(4, DescKind::SampledImage), b(5, DescKind::Sampler), b(6, DescKind::UniformBuffer)]
}

/// The binding test's resources, uploaded.
struct Mix {
    built: Built<Pipeline, PipelineLayout, BindLayout>,
    inb: OwnedBuffer<Metal>,
    outb: OwnedBuffer<Metal>,
    uni: OwnedBuffer<Metal>,
    img: ImageView,
    simg: (Image, ImageView),
    ftex: ImageView,
    smp: Sampler,
}

fn mix_setup(push: bool) -> Mix {
    let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 8 }];
    let spirv = words(MIX);
    let built = M::build_compute(&ComputeBuild { spirv: &spirv, bindings: &mix_bindings(), push_mode: push, push_constants: &pc, cache_key: None, program_hash: None, temporary: None }).unwrap();
    assert_eq!(built.push, push);
    let inb = host(256);
    for (i, v) in u32s(&inb).iter_mut().enumerate() {
        *v = i as u32 * 3;
    }
    let outb = host(256);
    let uni = host(256);
    u32s(&uni)[0] = 7;
    let img = image2d(Format::R32_UINT, 8, 8, 1, 1, ImageUsage::SAMPLED);
    let ftex = image2d(Format::R8G8B8A8_UNORM, 8, 8, 1, 1, ImageUsage::SAMPLED);
    let simg = image2d(Format::R32_UINT, 8, 8, 1, 1, ImageUsage::STORAGE);
    let up = host(256);
    for (i, v) in u32s(&up).iter_mut().enumerate() {
        *v = i as u32 * 100;
    }
    let up2 = host(256);
    for (i, t) in bytes(&up2).chunks_mut(4).enumerate() {
        t.copy_from_slice(&[i as u8, 0, 0, 255]);
    }
    one_shot(|c| {
        M::copy_buffer_to_image(c, up.buffer, img, Layout::General, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
        M::copy_buffer_to_image(c, up2.buffer, ftex, Layout::General, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
    });
    M::destroy_buffer(up);
    M::destroy_buffer(up2);
    let smp = M::create_sampler(&nearest_sampler(AddressMode::ClampToEdge)).unwrap();
    Mix { built, inb, outb, uni, img: view(img, Format::R32_UINT, ViewUsage::Sampled), simg: (simg, view(simg, Format::R32_UINT, ViewUsage::Storage)), ftex: view(ftex, Format::R8G8B8A8_UNORM, ViewUsage::Sampled), smp }
}

impl Mix {
    fn buffers(&self) -> [(u32, DescKind, BufferRange); 3] {
        [
            (0, DescKind::StorageBuffer, M::buffer_range(self.inb.buffer, 0, 256)),
            (1, DescKind::StorageBuffer, M::buffer_range(self.outb.buffer, 0, 256)),
            (6, DescKind::UniformBuffer, M::buffer_range(self.uni.buffer, 0, 16)),
        ]
    }

    /// Dispatches (with `bind` binding) and checks the results; `img_zero`: binding 2 is null.
    fn run(&self, bind: impl FnOnce(Cmd), img_zero: bool) {
        u32s(&self.outb).fill(0);
        let rb = host(256);
        one_shot(|c| {
            M::bind_pipeline(c, BindPoint::Compute, self.built.pipeline);
            bind(c);
            let mut pc = [0u8; 8];
            pc[..4].copy_from_slice(&5u32.to_le_bytes());
            pc[4..].copy_from_slice(&2u32.to_le_bytes());
            M::push_constants(c, self.built.layout, ShaderStages::COMPUTE, 0, &pc);
            M::dispatch(c, 1, 1, 1);
            barrier(c);
            M::copy_image_to_buffer(c, self.simg.0, Layout::General, rb.buffer, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
        });
        for i in 0..64u32 {
            let t = if img_zero { 0 } else { i * 100 };
            assert_eq!(u32s(&self.outb)[i as usize], i * 3 * 2 + 5 + t + i * 1000 + 7, "out[{i}]");
            assert_eq!(u32s(&rb)[i as usize], i * 2 + 1, "storage image texel {i}");
        }
        M::destroy_buffer(rb);
    }
}

#[test]
fn bindings_pushed_and_in_sets_agree() {
    // Pushed, whole.
    let m = mix_setup(true);
    let imgs = |m: &Mix| [[M::image_binding(m.img)], [M::image_binding(m.simg.1)], [M::image_binding(m.ftex)], [M::sampler_binding(m.smp)]];
    let i = imgs(&m);
    m.run(
        |c| {
            let images: [(u32, DescKind, &[ImageBinding]); 4] = [(2, DescKind::SampledImage, &i[0]), (3, DescKind::StorageImage, &i[1]), (4, DescKind::SampledImage, &i[2]), (5, DescKind::Sampler, &i[3])];
            M::push_bindings(c, BindPoint::Compute, m.built.layout, &m.buffers(), &images);
        },
        false,
    );
    // Pushed in two parts (the core pushes what changed; the rest is kept).
    m.run(
        |c| {
            let b = m.buffers();
            M::push_bindings(c, BindPoint::Compute, m.built.layout, &b[..2], &[(2, DescKind::SampledImage, &i[0]), (3, DescKind::StorageImage, &i[1])]);
            M::push_bindings(c, BindPoint::Compute, m.built.layout, &b[2..], &[(4, DescKind::SampledImage, &i[2]), (5, DescKind::Sampler, &i[3])]);
        },
        false,
    );
    // A null sampled image reads zero.
    let null = [M::image_binding(ImageView::NULL)];
    m.run(
        |c| {
            let images: [(u32, DescKind, &[ImageBinding]); 4] = [(2, DescKind::SampledImage, &null), (3, DescKind::StorageImage, &i[1]), (4, DescKind::SampledImage, &i[2]), (5, DescKind::Sampler, &i[3])];
            M::push_bindings(c, BindPoint::Compute, m.built.layout, &m.buffers(), &images);
        },
        true,
    );
    // An allocated, written and bound set.
    let s = mix_setup(false);
    let si = imgs(&s);
    let pool = M::create_desc_pool(4, &[(DescKind::StorageBuffer, 8)]).unwrap();
    let set = M::allocate_set(pool, s.built.set_layout).unwrap();
    M::write_set(set, &s.buffers(), &[(2, DescKind::SampledImage, &si[0]), (3, DescKind::StorageImage, &si[1]), (4, DescKind::SampledImage, &si[2]), (5, DescKind::Sampler, &si[3])]);
    s.run(|c| M::bind_set(c, BindPoint::Compute, s.built.layout, set), false);
    M::reset_desc_pool(pool);
    M::destroy_desc_pool(pool);
    eprintln!("bindings: whole push, partial pushes, a null image and a set give the expected 64 results each");
}

#[test]
fn dispatch_base_offsets_workgroup_ids() {
    let spirv = words(BASE);
    let b = BindingDesc { binding: 0, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE };
    let built = M::build_compute(&ComputeBuild { spirv: &spirv, bindings: &[b], push_mode: true, push_constants: &[], cache_key: Some(1), program_hash: None, temporary: None }).unwrap();
    let out = host(4 * 64 * 6);
    one_shot(|c| {
        M::bind_pipeline(c, BindPoint::Compute, built.pipeline);
        M::push_bindings(c, BindPoint::Compute, built.layout, &[(0, DescKind::StorageBuffer, M::buffer_range(out.buffer, 0, out.size))], &[]);
        M::dispatch_base(c, [2, 0, 0], [2, 1, 1]);
        M::dispatch(c, 1, 1, 1);
    });
    let o = u32s(&out);
    for i in 0..64 * 6 {
        let want = match i / 64 {
            0 => 1000,
            2 => 1002,
            3 => 1003,
            _ => 0,
        };
        assert_eq!(o[i], want, "invocation {i}");
    }
}

/// dispatch -> copy -> dispatch over 4 MiB, ordered only by barriers (resources untracked).
#[test]
fn barriers_order_dispatch_copy_dispatch() {
    const N: u64 = 1 << 20;
    let spirv = words(CHAIN);
    let bd = |binding| BindingDesc { binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::COMPUTE };
    let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 8 }];
    let built = M::build_compute(&ComputeBuild { spirv: &spirv, bindings: &[bd(0), bd(1)], push_mode: true, push_constants: &pc, cache_key: None, program_hash: None, temporary: None }).unwrap();
    let a = host(N * 4);
    for (i, v) in u32s(&a).iter_mut().enumerate() {
        *v = i as u32;
    }
    let dev = |n| M::create_buffer(n, BufUsage::STORAGE | BufUsage::TRANSFER_SRC | BufUsage::TRANSFER_DST, Placement::Device).unwrap();
    let (b, c_) = (dev(N * 4), dev(N * 4));
    let d = host(N * 4);
    let pass = |c: Cmd, src: Buffer, dst: Buffer, mul: u32, add: u32| {
        let r = |b| M::buffer_range(b, 0, N * 4);
        M::push_bindings(c, BindPoint::Compute, built.layout, &[(0, DescKind::StorageBuffer, r(src)), (1, DescKind::StorageBuffer, r(dst))], &[]);
        let mut p = [0u8; 8];
        p[..4].copy_from_slice(&mul.to_le_bytes());
        p[4..].copy_from_slice(&add.to_le_bytes());
        M::push_constants(c, built.layout, ShaderStages::COMPUTE, 0, &p);
        M::dispatch(c, (N / 256) as u32, 1, 1);
    };
    one_shot(|c| {
        M::bind_pipeline(c, BindPoint::Compute, built.pipeline);
        pass(c, a.buffer, b.buffer, 3, 1);
        M::barrier(c, Stages::COMPUTE, Stages::TRANSFER, &[], &[]);
        M::copy_buffer(c, b.buffer, c_.buffer, &[BufferCopy { src_offset: 0, dst_offset: 0, size: N * 4 }]);
        M::barrier(c, Stages::TRANSFER, Stages::COMPUTE, &[], &[]);
        pass(c, c_.buffer, d.buffer, 2, 5);
    });
    for (i, v) in u32s(&d).iter().enumerate() {
        assert_eq!(*v, (i as u32 * 3 + 1) * 2 + 5, "element {i}");
    }
    eprintln!("barriers: {N} elements through dispatch -> copy -> dispatch");
}

#[test]
fn buffer_transfers() {
    let a = host(4096);
    let b = host(4096);
    for (i, x) in bytes(&a).iter_mut().enumerate() {
        *x = (i * 7) as u8;
    }
    let data: Vec<u8> = (0..256u32).flat_map(|i| (i ^ 0x5a5a).to_le_bytes()).collect();
    one_shot(|c| {
        M::copy_buffer(c, a.buffer, b.buffer, &[BufferCopy { src_offset: 16, dst_offset: 0, size: 1024 }, BufferCopy { src_offset: 0, dst_offset: 2048, size: 16 }]);
        M::fill_buffer(c, b.buffer, 1024, 256, 0x0101_0101);
        M::fill_buffer(c, b.buffer, 1280, 256, 0xdead_beef);
        M::update_buffer(c, b.buffer, 3072, &data[..1024]);
    });
    let bb = bytes(&b);
    for i in 0..1024 {
        assert_eq!(bb[i], ((i + 16) * 7) as u8);
    }
    assert!(bb[1024..1280].iter().all(|x| *x == 1));
    assert!(u32s(&b)[320..384].iter().all(|x| *x == 0xdead_beef));
    assert_eq!(&bb[2048..2064], &bytes(&a)[..16]);
    assert_eq!(&bb[3072..4096], &data[..1024]);
    // To the end (WHOLE_SIZE), with a pattern.
    one_shot(|c| M::fill_buffer(c, b.buffer, 4000, u64::MAX, 0x0102_0304));
    assert!(u32s(&b)[1000..].iter().all(|x| *x == 0x0102_0304));
    assert_eq!(bytes(&b)[3999], data[927]);
}

/// Bytes through buffer -> image -> buffer for several formats, layers and a 3D image.
#[test]
fn buffer_image_round_trips() {
    let cases: &[(Format, Aspects, u32)] = &[
        (Format::R8G8B8A8_UNORM, Aspects::COLOR, 4),
        (Format::R16_SFLOAT, Aspects::COLOR, 2),
        (Format::R32G32B32A32_SFLOAT, Aspects::COLOR, 16),
        (Format::A2B10G10R10_UNORM_PACK32, Aspects::COLOR, 4),
        (Format::BC1_RGBA_UNORM_BLOCK, Aspects::COLOR, 8),
        (Format::BC7_UNORM_BLOCK, Aspects::COLOR, 16),
        (Format::D32_SFLOAT, Aspects::DEPTH, 4),
        (Format::D16_UNORM, Aspects::DEPTH, 2),
        (Format::S8_UINT, Aspects::STENCIL, 1),
        (Format::D32_SFLOAT_S8_UINT, Aspects::DEPTH, 4),
        (Format::D32_SFLOAT_S8_UINT, Aspects::STENCIL, 1),
    ];
    let (w, h, n) = (16u32, 16u32, 2u32);
    for &(f, aspect, unit) in cases {
        let block = if f.is_compressed() { 4 } else { 1 };
        let size = ((w / block) * (h / block) * unit * n) as u64;
        let src = host(size);
        for (i, x) in bytes(&src).iter_mut().enumerate() {
            // Depth values stay in [0, 1] (floats with a small exponent byte).
            *x = if aspect == Aspects::DEPTH && unit == 4 && i % 4 == 3 { 0x3e } else { (i * 13 + 1) as u8 };
        }
        let dst = host(size);
        let usage = if aspect == Aspects::COLOR { ImageUsage::SAMPLED } else { ImageUsage::DEPTH_TARGET };
        let img = image2d(f, w, h, n, 1, usage);
        let r = region(aspect, w, h, 1, n);
        one_shot(|c| {
            M::copy_buffer_to_image(c, src.buffer, img, Layout::General, &[r]);
            barrier(c);
            M::copy_image_to_buffer(c, img, Layout::General, dst.buffer, &[r]);
        });
        assert_eq!(bytes(&src), bytes(&dst), "{f:?} {aspect:?}");
        M::destroy_image(img, NoMemory);
    }
    // 3D: 8x8x4 RGBA8, with a row length and an offset.
    let d = ImageDesc { format: Format::R8G8B8A8_UNORM, dim: ImageDim::D3, width: 8, height: 8, depth_or_layers: 4, levels: 1, usage: ImageUsage::SAMPLED | ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST, cube: false, mutable_format: false };
    let (img, _, _) = M::create_image(&d, false).unwrap();
    let src = host(64 + 10 * 8 * 4 * 4);
    for (i, x) in bytes(&src).iter_mut().enumerate() {
        *x = i as u8;
    }
    let dst = host(8 * 8 * 4 * 4);
    one_shot(|c| {
        let up = BufferImageCopy { buffer_offset: 64, buffer_row_length: 10, buffer_image_height: 8, image_subresource: layers(Aspects::COLOR, 0, 0, 1), image_offset: Offset3D::default(), image_extent: Extent3D { width: 8, height: 8, depth: 4 } };
        M::copy_buffer_to_image(c, src.buffer, img, Layout::General, &[up]);
        barrier(c);
        M::copy_image_to_buffer(c, img, Layout::General, dst.buffer, &[region(Aspects::COLOR, 8, 8, 4, 1)]);
    });
    for z in 0..4 {
        for y in 0..8 {
            let s = 64 + (z * 80 + y * 10) * 4;
            let o = (z * 64 + y * 8) * 4;
            assert_eq!(&bytes(&dst)[o..o + 32], &bytes(&src)[s..s + 32], "3D row {y} of slice {z}");
        }
    }
    eprintln!("buffer <-> image: {} format/aspect cases with 2 layers, and a 3D image with a row pitch", cases.len());
}

#[test]
fn image_copies_blits_and_clears() {
    let rgba = Format::R8G8B8A8_UNORM;
    // copy_image: same format (a region), and R32_UINT into RGBA8 (same texel size).
    let a = image2d(rgba, 8, 8, 1, 1, ImageUsage::SAMPLED);
    let b = image2d(rgba, 8, 8, 1, 1, ImageUsage::SAMPLED);
    let u = image2d(Format::R32_UINT, 8, 8, 1, 1, ImageUsage::SAMPLED);
    let src = host(256);
    for (i, x) in bytes(&src).iter_mut().enumerate() {
        *x = i as u8;
    }
    let out = host(256);
    let out2 = host(256);
    let whole = layers(Aspects::COLOR, 0, 0, 1);
    one_shot(|c| {
        M::clear_color_image(c, b, Layout::General, ClearColor::Float([0.0, 0.0, 0.0, 0.0]), &[Subresources::COLOR]);
        M::copy_buffer_to_image(c, src.buffer, a, Layout::General, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
        M::copy_buffer_to_image(c, src.buffer, u, Layout::General, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
        barrier(c);
        let r = ImageCopy { src_subresource: whole, src_offset: Offset3D { x: 2, y: 2, z: 0 }, dst_subresource: whole, dst_offset: Offset3D { x: 0, y: 0, z: 0 }, extent: Extent3D { width: 4, height: 4, depth: 1 } };
        M::copy_image(c, a, Layout::General, b, Layout::General, &[r]);
        let all = ImageCopy { src_subresource: whole, dst_subresource: whole, extent: Extent3D { width: 8, height: 8, depth: 1 }, ..Default::default() };
        M::copy_image(c, u, Layout::General, a, Layout::General, &[all]);
        barrier(c);
        M::copy_image_to_buffer(c, b, Layout::General, out.buffer, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
        M::copy_image_to_buffer(c, a, Layout::General, out2.buffer, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
    });
    let (s, o) = (bytes(&src), bytes(&out));
    for y in 0..8 {
        for x in 0..8 {
            let want = if x < 4 && y < 4 { &s[((y + 2) * 8 + x + 2) * 4..][..4] } else { &[0u8; 4][..] };
            assert_eq!(&o[(y * 8 + x) * 4..][..4], want, "copy_image texel {x},{y}");
        }
    }
    assert_eq!(bytes(&out2), s, "R32_UINT -> RGBA8 copy");

    // blit: 8x8 -> 4x4 nearest (dst (x, y) = src (2x+1, 2y+1)), and a mirrored same-size blit.
    let small = image2d(rgba, 4, 4, 1, 1, ImageUsage::SAMPLED);
    let flip = image2d(rgba, 8, 8, 1, 1, ImageUsage::SAMPLED);
    let o_small = host(64);
    let o_flip = host(256);
    one_shot(|c| {
        M::copy_buffer_to_image(c, src.buffer, a, Layout::General, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
        barrier(c);
        let o = |x, y| Offset3D { x, y, z: 0 };
        M::blit_image(c, a, Layout::General, small, Layout::General, &[ImageBlit { src_subresource: whole, src_offsets: [o(0, 0), o(8, 8)], dst_subresource: whole, dst_offsets: [o(0, 0), o(4, 4)] }], Filter::Nearest);
        M::blit_image(c, a, Layout::General, flip, Layout::General, &[ImageBlit { src_subresource: whole, src_offsets: [o(0, 0), o(8, 8)], dst_subresource: whole, dst_offsets: [o(8, 0), o(0, 8)] }], Filter::Nearest);
        barrier(c);
        M::copy_image_to_buffer(c, small, Layout::General, o_small.buffer, &[region(Aspects::COLOR, 4, 4, 1, 1)]);
        M::copy_image_to_buffer(c, flip, Layout::General, o_flip.buffer, &[region(Aspects::COLOR, 8, 8, 1, 1)]);
    });
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(&bytes(&o_small)[(y * 4 + x) * 4..][..4], &s[((2 * y + 1) * 8 + 2 * x + 1) * 4..][..4], "downscaled texel {x},{y}");
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            assert_eq!(&bytes(&o_flip)[(y * 8 + x) * 4..][..4], &s[(y * 8 + 7 - x) * 4..][..4], "mirrored texel {x},{y}");
        }
    }

    // Clears: a float colour, an integer colour on one layer and level only, depth, stencil.
    let arr = image2d(Format::R32_UINT, 4, 4, 3, 2, ImageUsage::SAMPLED);
    let d32 = image2d(Format::D32_SFLOAT, 4, 4, 1, 1, ImageUsage::DEPTH_TARGET);
    let ds = image2d(Format::D32_SFLOAT_S8_UINT, 4, 4, 1, 1, ImageUsage::DEPTH_TARGET);
    let (c_rgba, c_arr, c_arr1, c_d, c_dd, c_ds) = (host(64), host(48 * 4), host(16), host(64), host(64), host(16));
    one_shot(|c| {
        M::clear_color_image(c, b, Layout::General, ClearColor::Float([1.0, 0.5, 0.0, 1.0]), &[Subresources::COLOR]);
        M::clear_color_image(c, arr, Layout::General, ClearColor::Uint([9, 0, 0, 0]), &[Subresources::COLOR]);
        M::clear_depth_stencil_image(c, d32, Layout::General, 0.25, 0, &[Subresources::all(Aspects::DEPTH)]);
        M::clear_depth_stencil_image(c, ds, Layout::General, 0.75, 7, &[Subresources::all(Aspects::DEPTH | Aspects::STENCIL)]);
        barrier(c);
        let one = Subresources { aspects: Aspects::COLOR, base_level: 0, levels: 1, base_layer: 1, layers: 1 };
        M::clear_color_image(c, arr, Layout::General, ClearColor::Uint([0x1234_5678, 0, 0, 0]), &[one]);
        barrier(c);
        M::copy_image_to_buffer(c, b, Layout::General, c_rgba.buffer, &[region(Aspects::COLOR, 4, 4, 1, 1)]);
        M::copy_image_to_buffer(c, arr, Layout::General, c_arr.buffer, &[region(Aspects::COLOR, 4, 4, 1, 3)]);
        let mut l1 = region(Aspects::COLOR, 2, 2, 1, 1);
        l1.image_subresource = layers(Aspects::COLOR, 1, 1, 1);
        M::copy_image_to_buffer(c, arr, Layout::General, c_arr1.buffer, &[l1]);
        M::copy_image_to_buffer(c, d32, Layout::General, c_d.buffer, &[region(Aspects::DEPTH, 4, 4, 1, 1)]);
        M::copy_image_to_buffer(c, ds, Layout::General, c_dd.buffer, &[region(Aspects::DEPTH, 4, 4, 1, 1)]);
        M::copy_image_to_buffer(c, ds, Layout::General, c_ds.buffer, &[region(Aspects::STENCIL, 4, 4, 1, 1)]);
    });
    assert!(bytes(&c_rgba).chunks(4).all(|t| t == [255, 128, 0, 255]), "{:?}", &bytes(&c_rgba)[..4]);
    let arr_v = u32s(&c_arr);
    assert!(arr_v[..16].iter().all(|v| *v == 9) && arr_v[16..32].iter().all(|v| *v == 0x1234_5678) && arr_v[32..].iter().all(|v| *v == 9), "{arr_v:?}");
    assert!(u32s(&c_arr1)[..4].iter().all(|v| *v == 9), "level 1 of layer 1 kept");
    assert!(u32s(&c_d).iter().all(|v| f32::from_bits(*v) == 0.25));
    assert!(u32s(&c_dd).iter().all(|v| f32::from_bits(*v) == 0.75));
    assert!(bytes(&c_ds).iter().all(|v| *v == 7));
    eprintln!("copy_image (same and reinterpreted formats), blits (downscale, mirror) and clears (float, uint per layer, depth, stencil) checked");
}

#[test]
fn fences_and_timelines() {
    let host_t = M::create_timeline(0).unwrap();
    let gpu_t = M::create_timeline(0).unwrap();
    let fence = M::create_fence(false).unwrap();
    assert!(!M::fence_status(fence).unwrap());
    let p = M::create_cmd_pool(Queue::Main, false).unwrap();
    let c = M::allocate_cmds(p, 1).unwrap()[0];
    let buf = host(16);
    M::begin(c, true).unwrap();
    M::fill_buffer(c, buf.buffer, 0, 16, 0x2a2a_2a2a);
    M::end(c).unwrap();
    // The GPU waits for the host.
    M::submit(Queue::Main, &[c], &[(host_t, 1, Wait::All)], &[(gpu_t, 5)], Some(fence)).unwrap();
    assert!(!M::wait_timeline(gpu_t, 5, 50_000_000).unwrap(), "ran before the host signalled");
    assert!(!M::wait_fence(fence, 1_000_000).unwrap());
    assert_eq!(u32s(&buf)[0], 0);
    M::signal_timeline(host_t, 1).unwrap();
    assert!(M::wait_timeline(gpu_t, 5, 10 * SECOND).unwrap());
    assert!(M::wait_fence(fence, 10 * SECOND).unwrap());
    assert_eq!(M::timeline_value(gpu_t), 5);
    assert_eq!(u32s(&buf)[0], 0x2a2a_2a2a);
    // Reset, and signalled again by an empty submission.
    M::reset_fence(fence).unwrap();
    assert!(!M::fence_status(fence).unwrap());
    M::submit(Queue::Main, &[], &[], &[], Some(fence)).unwrap();
    assert!(M::wait_fence(fence, 10 * SECOND).unwrap());
    // The runtime's timelines: batches in one submission, and progress.
    let tl = M::timelines();
    assert!(tl.copied.is_none() && tl.compute.is_none());
    let before = M::progress_value();
    let next = M::timeline_value(tl.batches) + 1;
    M::reset_cmd_pool(p);
    M::begin(c, true).unwrap();
    M::fill_buffer(c, buf.buffer, 0, 16, 0x0303_0303);
    M::end(c).unwrap();
    M::submit_batches(&[(&[c], 0, next, 0), (&[], 0, next + 1, 0)], Some(fence)).unwrap();
    assert!(M::wait_timeline(tl.batches, next + 1, 10 * SECOND).unwrap());
    assert!(M::progress_value() > before);
    assert!(M::wait_timeline(tl.progress, M::progress_value(), 10 * SECOND).unwrap());
    assert_eq!(u32s(&buf)[0], 0x0303_0303);
    M::destroy_cmd_pool(p);
    M::destroy_fence(fence);
    M::destroy_timeline(host_t);
    M::destroy_timeline(gpu_t);
}

/// `calibrate`: a GPU timestamp written between two host counter readings maps (through the
/// calibration and `timestamp_period`) to a host time between them; two calibrations a while
/// apart agree on the tick rate.
#[test]
fn calibrated_timestamps() {
    let (g0, h0, err) = calibrate_with_error().expect("calibration");
    eprintln!("calibration: gpu {g0}, host {h0} ns, window {err} ns");
    assert!(err < 1_000_000, "{err} ns between the host readings");
    let period = M::timestamp_period() as f64;
    let q = M::create_query_pool(1).unwrap();
    let before = host_counter();
    one_shot(|c| {
        M::reset_queries(c, q, 0, 1);
        M::write_timestamp(c, q, 0);
    });
    let after = host_counter();
    let mut t = [0u64; 1];
    assert!(M::query_ticks(q, 0, &mut t, true).unwrap());
    let at = h0 as f64 + (t[0] as f64 - g0 as f64) * period;
    eprintln!("timestamp at host {:.0} ns: {:.0} ns after the submission began, {:.0} ns before its wait ended", at, at - before as f64, after as f64 - at);
    // (Half a millisecond either side: the calibration's window and the clocks' granularity.)
    assert!(at > before as f64 - 500_000.0 && at < after as f64 + 500_000.0, "the GPU timestamp maps outside the submission");
    std::thread::sleep(std::time::Duration::from_millis(200));
    let (g1, h1, _) = calibrate_with_error().unwrap();
    let rate = (h1 - h0) as f64 / (g1 - g0) as f64;
    eprintln!("calibration: {rate:.4} ns per tick over 200 ms, timestamp_period {period:.4}");
    assert!((rate / period - 1.0).abs() < 0.001, "the ticks' rate {rate} against timestamp_period {period}");
    M::destroy_query_pool(q);
}

#[test]
fn timestamps() {
    let q = M::create_query_pool(4).unwrap();
    let a = host(1 << 20);
    let b = host(1 << 20);
    one_shot(|c| {
        M::reset_queries(c, q, 0, 4);
        M::write_timestamp(c, q, 0);
        M::copy_buffer(c, a.buffer, b.buffer, &[BufferCopy { src_offset: 0, dst_offset: 0, size: 1 << 20 }]);
        M::write_timestamp(c, q, 1);
    });
    let mut t = [0u64; 2];
    assert!(M::query_ticks(q, 0, &mut t, true).unwrap());
    assert!(t[0] > 0 && t[1] >= t[0], "{t:?}");
    let mut av = [[9u64; 2]; 2];
    M::query_ticks_available(q, 2, &mut av).unwrap();
    assert_eq!(av, [[0, 0]; 2], "unwritten");
    let mut u = [0u64; 1];
    assert!(!M::query_ticks(q, 3, &mut u, false).unwrap());
    let period = M::timestamp_period();
    assert!(period > 0.0);
    eprintln!("timestamps: copy of 1 MiB between ticks {} and {} ({:.1} us, {period} ns/tick)", t[0], t[1], (t[1] - t[0]) as f64 * period as f64 / 1000.0);
    M::destroy_query_pool(q);
}

/// The runtime's translated compute stages: each built and dispatched once, every buffer bound
/// to a zeroed buffer of its own, images and samplers left null (stand-ins).
#[test]
fn translated_compute_stages() {
    let dir = std::env::var("METAL_SPV_IN").unwrap_or_else(|_| format!("{}/Games/regaliant-mac/spv-title", std::env::var("HOME").unwrap_or_default()));
    let Ok(rd) = std::fs::read_dir(&dir) else {
        eprintln!("translated stages: {dir} not there; skipped");
        return;
    };
    let mut paths: Vec<_> = rd.map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "spv")).collect();
    paths.sort();
    let scratch = M::create_buffer(1 << 20, BufUsage::STORAGE, Placement::Device).unwrap();
    let (mut built_n, mut failed, mut dispatched) = (0, Vec::new(), 0);
    let t0 = std::time::Instant::now();
    for path in &paths {
        let spirv = words(&std::fs::read(path).unwrap());
        let Ok((stage, layout, push)) = shader::reflect(&spirv) else { continue };
        if stage != shader::Stage::Compute {
            continue;
        }
        let bindings: Vec<BindingDesc> = layout
            .slots
            .iter()
            .map(|s| BindingDesc {
                binding: s.binding,
                kind: match s.kind {
                    SlotKind::Buffer => DescKind::StorageBuffer,
                    SlotKind::UniformBuffer => DescKind::UniformBuffer,
                    SlotKind::Texture => DescKind::SampledImage,
                    SlotKind::StorageTexture => DescKind::StorageImage,
                    SlotKind::Sampler => DescKind::Sampler,
                },
                count: s.count,
                stages: ShaderStages::COMPUTE,
            })
            .collect();
        let pc = [PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 128 }];
        let b = match M::build_compute(&ComputeBuild { spirv: &spirv, bindings: &bindings, push_mode: true, push_constants: if push { &pc } else { &[] }, cache_key: None, program_hash: None, temporary: None }) {
            Ok(b) => b,
            Err(e) => {
                failed.push(format!("{}: {e}", path.file_name().unwrap().to_string_lossy()));
                continue;
            }
        };
        built_n += 1;
        let bufs: Vec<(u32, DescKind, BufferRange)> = bindings.iter().filter(|x| x.kind.is_buffer()).map(|x| (x.binding, x.kind, M::buffer_range(scratch.buffer, 0, 1 << 20))).collect();
        one_shot(|c| {
            M::bind_pipeline(c, BindPoint::Compute, b.pipeline);
            M::push_bindings(c, BindPoint::Compute, b.layout, &bufs, &[]);
            M::push_constants(c, b.layout, ShaderStages::COMPUTE, 0, &[0u8; 128]);
            M::dispatch(c, 1, 1, 1);
        });
        dispatched += 1;
        M::destroy_pipeline(b.pipeline);
        M::destroy_pipeline_layout(b.layout);
        M::destroy_bind_layout(b.set_layout);
    }
    for f in failed.iter().take(10) {
        eprintln!("  {f}");
    }
    eprintln!("translated compute stages: {built_n} built, {dispatched} dispatched and completed, {} failed ({:.1} s)", failed.len(), t0.elapsed().as_secs_f64());
    assert!(failed.is_empty());
    assert!(built_n > 0);
}

#[test]
fn refusals_and_draws_outside_passes() {
    let spirv = words(CHAIN);
    let st = [crate::gpu::hal::GfxStage { kind: StageKind::Geometry, spirv: &spirv, name: "gs".into() }];
    let gb = GfxBuild {
        stages: &st,
        bindings: &[],
        push_mode: true,
        push_constants: &[],
        topology_class: Topology::TriangleList,
        patches: false,
        depth_clamp: false,
        colors: &[],
        blend: &[],
        depth: Format::UNDEFINED,
        cache_key: 0,
        code_fingerprint: 0,
        describe: &|| String::new(),
    };
    assert!(M::build_graphics(&gb).unwrap_err().contains("without a vertex stage"));
    assert!(!M::checkpoints_on());
    // A layout with push constants only.
    let l = M::create_pipeline_layout(None, &[PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 16 }]).unwrap();
    M::destroy_pipeline_layout(l);
    // Draw commands outside a render pass record nothing and do not disturb the command buffer.
    one_shot(|c| {
        M::set_viewport(c, Viewport::default());
        M::draw(c, 3, 1, 0, 0);
        M::end_rendering(c);
    });
    let _ = (BorderColor::OpaqueBlack, Swizzle::R);
}
