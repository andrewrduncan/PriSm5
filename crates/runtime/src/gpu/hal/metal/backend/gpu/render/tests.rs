//! Graphics on the real GPU (run with `MTL_DEBUG_LAYER=1` too). Shaders: `draw.vert`,
//! `draw.frag`, `rect.frag` here; the per-vertex fixture is tools/metal-checks/mesh-vertex
//! (`vs.vert` -> pv_vs.spv, `ref.frag` -> pv_ref.spv, `mesh.frag` -> pv_mesh.spv, compiled with
//! `glslangValidator -V --target-env vulkan1.3`); `clip.hlsl` -> clip_vs.spv (its header says how).

use super::*;
use crate::gpu::hal::{
    BlendFactor, BlendOp, ColorAttachment, DepthAttachment, GfxStage, ImageDesc, ImageDim, ImageLayers, ImageUsage, Offset3D, StageKind, Swizzle, ViewDesc, ViewDim, ViewUsage,
};

type M = Metal;

const DRAW_VS: &[u8] = include_bytes!("draw_vs.spv");
const DRAW_FS: &[u8] = include_bytes!("draw_fs.spv");
const RECT_FS: &[u8] = include_bytes!("rect_fs.spv");
const PV_VS: &[u8] = include_bytes!("pv_vs.spv");
const PV_REF: &[u8] = include_bytes!("pv_ref.spv");
const PV_MESH: &[u8] = include_bytes!("pv_mesh.spv");
/// `corners.frag` (spirv-opt --inline-entry-points-exhaustive --eliminate-dead-functions).
const PV_CORNERS: &[u8] = include_bytes!("pv_corners.spv");
const CUT_VS: &[u8] = include_bytes!("cut_vs.spv");
const CUT_FS: &[u8] = include_bytes!("cut_fs.spv");
const CUT_COLOUR_FS: &[u8] = include_bytes!("cut_colour_fs.spv");
/// `noted.frag`: gives its own depth; is tested early.
const NOTED_FS: [&[u8]; 2] = [include_bytes!("noted_depth_fs.spv"), include_bytes!("noted_early_fs.spv")];
const CLIP_VS: &[u8] = include_bytes!("clip_vs.spv");

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

const SECOND: u64 = 1_000_000_000;

fn one_shot(f: impl FnOnce(Cmd)) {
    let p = M::create_cmd_pool(Queue::Main, true).unwrap();
    let c = M::allocate_cmds(p, 1).unwrap()[0];
    M::begin(c, true).unwrap();
    f(c);
    M::end(c).unwrap();
    let fence = M::create_fence(false).unwrap();
    M::submit(Queue::Main, &[c], &[], &[], Some(fence)).unwrap();
    assert!(M::wait_fence(fence, 10 * SECOND).unwrap(), "GPU work did not finish");
    M::destroy_fence(fence);
    M::destroy_cmd_pool(p);
}

fn host(size: u64) -> OwnedBuffer<Metal> {
    let b = M::create_buffer(size, BufUsage::STORAGE | BufUsage::INDEX | BufUsage::INDIRECT | BufUsage::TRANSFER_SRC | BufUsage::TRANSFER_DST, Placement::Host).unwrap();
    unsafe { b.ptr.write_bytes(0, size as usize) };
    b
}

fn put<T: Copy>(b: &OwnedBuffer<Metal>, at: usize, v: &[T]) {
    let n = std::mem::size_of_val(v);
    assert!(at + n <= b.size as usize);
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, b.ptr.add(at), n) };
}

fn read<T: Copy>(b: &OwnedBuffer<Metal>) -> Vec<T> {
    let n = b.size as usize / std::mem::size_of::<T>();
    unsafe { std::slice::from_raw_parts(b.ptr as *const T, n) }.to_vec()
}

/// A render target and its view.
struct Target {
    image: Image,
    view: ImageView,
    format: Format,
    w: u32,
    h: u32,
}

fn target(format: Format, w: u32, h: u32) -> Target {
    let ds = format.is_depth() || format == Format::S8_UINT;
    let usage = if ds { ImageUsage::DEPTH_TARGET } else { ImageUsage::COLOR_TARGET } | ImageUsage::TRANSFER_SRC | ImageUsage::SAMPLED;
    let d = ImageDesc { format, dim: ImageDim::D2, width: w, height: h, depth_or_layers: 1, levels: 1, usage, cube: false, mutable_format: false, block_views: false, samples: 1 };
    let (image, _, _) = M::create_image(&d, false).unwrap();
    let aspects = if ds { format.aspects() } else { Aspects::COLOR };
    let vd = ViewDesc {
        format,
        dim: ViewDim::D2,
        swizzle: [Swizzle::R, Swizzle::G, Swizzle::B, Swizzle::A],
        range: Subresources::all(aspects),
        usage: if ds { ViewUsage::Any } else { ViewUsage::ColorTarget },
        min_lod: 0.0,
    };
    Target { image, view: M::create_view(image, &vd).unwrap(), format, w, h }
}

impl Target {
    /// The target's texels (one aspect), after the work recorded in `c`.
    fn read_back(&self, c: Cmd, aspect: Aspects, texel: u32) -> OwnedBuffer<Metal> {
        let b = host((self.w * self.h * texel) as u64);
        M::barrier(c, Stages::ALL, Stages::ALL, &[], &[]);
        let r = BufferImageCopy { image_subresource: ImageLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 }, image_extent: Extent3D { width: self.w, height: self.h, depth: 1 }, image_offset: Offset3D::default(), ..Default::default() };
        M::copy_image_to_buffer(c, self.image, Layout::General, b.buffer, &[r]);
        b
    }
}

fn no_blend() -> BlendState {
    BlendState { enable: false, src_color: BlendFactor::One, dst_color: BlendFactor::Zero, color_op: BlendOp::Add, src_alpha: BlendFactor::One, dst_alpha: BlendFactor::Zero, alpha_op: BlendOp::Add, write_mask: 0xf }
}

fn gfx(stages: &[(StageKind, &[u32])], colors: &[Format], blend: &[BlendState], depth: Format, bindings: &[BindingDesc], push: u32) -> Built<Pipeline, PipelineLayout, BindLayout> {
    gfx_that(None, stages, colors, blend, depth, bindings, push)
}

/// `gfx`, told whether the title's own programs write memory (`GfxBuild::writes`).
fn gfx_that(writes: Option<[bool; 2]>, stages: &[(StageKind, &[u32])], colors: &[Format], blend: &[BlendState], depth: Format, bindings: &[BindingDesc], push: u32) -> Built<Pipeline, PipelineLayout, BindLayout> {
    let st: Vec<GfxStage> = stages.iter().map(|(k, w)| GfxStage { kind: *k, spirv: w, name: format!("{k:?}") }).collect();
    let pc = [PushRange { stages: ShaderStages::VERTEX | ShaderStages::FRAGMENT, offset: 0, size: push }];
    M::build_graphics(&GfxBuild {
        stages: &st,
        bindings,
        push_mode: true,
        push_constants: if push > 0 { &pc } else { &[] },
        topology_class: Topology::TriangleList,
        patches: false,
        depth_clamp: false, viewport_clamp: false, fill: 0,
        colors,
        blend,
        depth,
        cache_key: 0,
        code_fingerprint: 0, writes,
        describe: &|| "test pipeline".into(),
    })
    .unwrap_or_else(|e| panic!("{e}"))
}

/// The draw tests' pipeline (vertices from binding 0, an offset per instance in push constants).
fn draw_pipeline(colors: &[Format], blend: &[BlendState], depth: Format) -> Built<Pipeline, PipelineLayout, BindLayout> {
    let (vs, fs) = (words(DRAW_VS), words(DRAW_FS));
    let b = [BindingDesc { binding: 0, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::VERTEX }];
    gfx(&[(StageKind::Vertex, &vs), (StageKind::Fragment, &fs)], colors, blend, depth, &b, 16)
}

/// Vertices (x, y, z, colour) as the draw tests' vertex buffer.
fn vertices(v: &[([f32; 3], [f32; 4])]) -> OwnedBuffer<Metal> {
    let b = host((v.len() * 32).max(64) as u64);
    let mut f = Vec::new();
    for (p, c) in v {
        f.extend_from_slice(&[p[0], p[1], p[2], 1.0]);
        f.extend_from_slice(c);
    }
    put(&b, 0, &f);
    b
}

/// Binds the draw pipeline with `verts` and an instance offset, the viewport (y up, as the core
/// sets it) and a full scissor.
fn bind_draw(c: Cmd, p: &Built<Pipeline, PipelineLayout, BindLayout>, verts: &OwnedBuffer<Metal>, w: u32, h: u32) {
    M::bind_pipeline(c, BindPoint::Graphics, p.pipeline);
    M::push_bindings(c, BindPoint::Graphics, p.layout, &[(0, DescKind::StorageBuffer, M::buffer_range(verts.buffer, 0, verts.size))], &[]);
    let off: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
    let bytes: Vec<u8> = off.iter().flat_map(|x| x.to_le_bytes()).collect();
    M::push_constants(c, p.layout, ShaderStages::VERTEX, 0, &bytes);
    M::set_viewport(c, Viewport { x: 0.0, y: h as f32, width: w as f32, height: -(h as f32), min_depth: 0.0, max_depth: 1.0 });
    M::set_scissor(c, Rect { x: 0, y: 0, width: w, height: h });
}

fn color_pass(c: Cmd, t: &Target, clear: [f32; 4], depth: Option<(&Target, f32, u32)>) {
    let colors = [Some(ColorAttachment { view: t.view, load: LoadOp::Clear, clear: ClearColor::Float(clear) })];
    let depth = depth.map(|(d, z, s)| DepthAttachment { view: d.view, load: LoadOp::Clear, clear_depth: z, clear_stencil: s, depth: d.format != Format::S8_UINT, stencil: d.format.has_stencil() });
    M::begin_rendering(c, &RenderingDesc { colors: &colors, depth, area: Rect { x: 0, y: 0, width: t.w, height: t.h }, layers: 1 });
}

fn px(b: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * w + x) * 4) as usize;
    [b[i], b[i + 1], b[i + 2], b[i + 3]]
}

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

/// A full-screen triangle at depth `z`.
fn full(z: f32, c: [f32; 4]) -> [([f32; 3], [f32; 4]); 3] {
    [([-1.0, -1.0, z], c), ([3.0, -1.0, z], c), ([-1.0, 3.0, z], c)]
}

#[test]
fn clear_and_draw_a_triangle() {
    let (w, h) = (64, 64);
    let color = target(Format::R8G8B8A8_UNORM, w, h);
    let depth = target(Format::D32_SFLOAT, w, h);
    let p = draw_pipeline(&[Format::R8G8B8A8_UNORM], &[no_blend()], Format::D32_SFLOAT);
    // The top-left half (NDC y up), at depth 0.5.
    let v = vertices(&[([-1.0, 1.0, 0.5], RED), ([-1.0, -1.0, 0.5], RED), ([1.0, 1.0, 0.5], RED)]);
    let (mut cb, mut db, mut flipped) = (None, None, None);
    one_shot(|c| {
        color_pass(c, &color, BLUE, Some((&depth, 1.0, 0)));
        bind_draw(c, &p, &v, w, h);
        M::set_depth_test(c, true);
        M::set_depth_write(c, true);
        M::set_depth_compare(c, CompareOp::Less);
        M::draw(c, 3, 1, 0, 0);
        M::end_rendering(c);
        cb = Some(color.read_back(c, Aspects::COLOR, 4));
        db = Some(depth.read_back(c, Aspects::DEPTH, 4));
        // A positive height (Vulkan's y down): the same triangle at the bottom left.
        color_pass(c, &color, BLUE, Some((&depth, 1.0, 0)));
        bind_draw(c, &p, &v, w, h);
        M::set_viewport(c, Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 });
        M::draw(c, 3, 1, 0, 0);
        M::end_rendering(c);
        flipped = Some(color.read_back(c, Aspects::COLOR, 4));
    });
    let (cb, db, flipped) = (read::<u8>(&cb.unwrap()), read::<f32>(&db.unwrap()), read::<u8>(&flipped.unwrap()));
    assert_eq!(px(&cb, w, 4, 4), [255, 0, 0, 255], "top left drawn");
    assert_eq!(px(&cb, w, 60, 60), [0, 0, 255, 255], "bottom right cleared");
    assert_eq!(db[(4 * w + 4) as usize], 0.5);
    assert_eq!(db[(60 * w + 60) as usize], 1.0);
    let drawn = cb.chunks(4).filter(|p| p[0] == 255).count();
    assert!((drawn as i64 - (w * h / 2) as i64).abs() < 80, "{drawn} pixels");
    assert_eq!(px(&flipped, w, 4, 59), [255, 0, 0, 255], "positive height: bottom left");
    assert_eq!(px(&flipped, w, 4, 4)[2], 255, "positive height: top left cleared");
}

#[test]
fn blend_depth_stencil_cull_scissor() {
    let (w, h) = (32, 32);
    let f = Format::R8G8B8A8_UNORM;
    let color = target(f, w, h);
    let ds = target(Format::D32_SFLOAT_S8_UINT, w, h);
    let half_alpha = BlendState { enable: true, src_color: BlendFactor::SrcAlpha, dst_color: BlendFactor::OneMinusSrcAlpha, color_op: BlendOp::Add, src_alpha: BlendFactor::One, dst_alpha: BlendFactor::Zero, alpha_op: BlendOp::Add, write_mask: 0xf };
    let constant = BlendState { enable: true, src_color: BlendFactor::ConstantColor, dst_color: BlendFactor::Zero, color_op: BlendOp::Add, src_alpha: BlendFactor::One, dst_alpha: BlendFactor::Zero, alpha_op: BlendOp::Add, write_mask: 0b0111 };
    let opaque = draw_pipeline(&[f], &[no_blend()], ds.format);
    let alpha = draw_pipeline(&[f], &[half_alpha], ds.format);
    let konst = draw_pipeline(&[f], &[constant], ds.format);
    let near = vertices(&full(0.25, GREEN));
    let far = vertices(&full(0.75, RED));
    let translucent = vertices(&full(0.5, [1.0, 0.0, 0.0, 0.5]));
    let white = vertices(&full(0.5, WHITE));
    // Counter-clockwise on screen (y up): bottom left, bottom right, top left; and clockwise.
    let ccw = vertices(&[([-1.0, -1.0, 0.5], GREEN), ([1.0, -1.0, 0.5], GREEN), ([-1.0, 1.0, 0.5], GREEN)]);
    let cw = vertices(&[([-1.0, -1.0, 0.5], RED), ([-1.0, 1.0, 0.5], RED), ([1.0, -1.0, 0.5], RED)]);
    let left = vertices(&[([-1.0, -1.0, 0.5], RED), ([0.0, -1.0, 0.5], RED), ([-1.0, 3.0, 0.5], RED)]);
    let run = |body: &dyn Fn(Cmd)| -> Vec<u8> {
        let mut out = None;
        one_shot(|c| {
            color_pass(c, &color, BLUE, Some((&ds, 1.0, 0)));
            body(c);
            M::end_rendering(c);
            out = Some(color.read_back(c, Aspects::COLOR, 4));
        });
        read::<u8>(&out.unwrap())
    };
    let depth_test = |c: Cmd, op: CompareOp| {
        M::set_depth_test(c, true);
        M::set_depth_write(c, true);
        M::set_depth_compare(c, op);
    };
    // Depth: near then far with Less keeps near; Greater (after clearing to 0) keeps far.
    let b = run(&|c| {
        bind_draw(c, &opaque, &near, w, h);
        depth_test(c, CompareOp::Less);
        M::draw(c, 3, 1, 0, 0);
        bind_draw(c, &opaque, &far, w, h);
        M::draw(c, 3, 1, 0, 0);
    });
    assert_eq!(px(&b, w, 16, 16), [0, 255, 0, 255], "depth less");
    let b = run(&|c| {
        bind_draw(c, &opaque, &far, w, h);
        depth_test(c, CompareOp::Less);
        M::draw(c, 3, 1, 0, 0);
        bind_draw(c, &opaque, &near, w, h);
        depth_test(c, CompareOp::Greater);
        M::draw(c, 3, 1, 0, 0);
    });
    assert_eq!(px(&b, w, 16, 16), [255, 0, 0, 255], "depth greater");
    // Blending: half red over blue; a constant colour with a write mask.
    let b = run(&|c| {
        bind_draw(c, &alpha, &translucent, w, h);
        M::draw(c, 3, 1, 0, 0);
    });
    let p = px(&b, w, 16, 16);
    assert!(p[0].abs_diff(128) <= 1 && p[1] == 0 && p[2].abs_diff(128) <= 1 && p[3].abs_diff(128) <= 1, "alpha blend {p:?}");
    let b = run(&|c| {
        bind_draw(c, &konst, &white, w, h);
        M::set_blend_constants(c, [0.25, 0.5, 0.75, 0.0]);
        M::draw(c, 3, 1, 0, 0);
    });
    let p = px(&b, w, 16, 16);
    assert!(p[0].abs_diff(64) <= 1 && p[1].abs_diff(128) <= 1 && p[2].abs_diff(191) <= 1 && p[3] == 255, "constant blend, alpha masked {p:?}");
    // Stencil: the left part writes 7; a full-screen white draw passes only where it equals 7.
    let b = run(&|c| {
        bind_draw(c, &opaque, &left, w, h);
        M::set_stencil_test(c, true);
        for face in [StencilFace::Front, StencilFace::Back] {
            M::set_stencil_op(c, face, StencilOp::Keep, StencilOp::Replace, StencilOp::Keep, CompareOp::Always);
            M::set_stencil_reference(c, face, 7);
            M::set_stencil_write_mask(c, face, 0xff);
            M::set_stencil_compare_mask(c, face, 0xff);
        }
        M::draw(c, 3, 1, 0, 0);
        bind_draw(c, &opaque, &white, w, h);
        for face in [StencilFace::Front, StencilFace::Back] {
            M::set_stencil_op(c, face, StencilOp::Keep, StencilOp::Keep, StencilOp::Keep, CompareOp::Equal);
        }
        M::draw(c, 3, 1, 0, 0);
    });
    assert_eq!(px(&b, w, 2, 16), [255, 255, 255, 255], "stencil pass");
    assert_eq!(px(&b, w, 28, 16), [0, 0, 255, 255], "stencil fail");
    // Culling: front faces counter-clockwise, back faces culled.
    let b = run(&|c| {
        M::set_front_face(c, FrontFace::CounterClockwise);
        M::set_cull_mode(c, CullMode::Back);
        bind_draw(c, &opaque, &ccw, w, h);
        M::draw(c, 3, 1, 0, 0);
        bind_draw(c, &opaque, &cw, w, h);
        M::draw(c, 3, 1, 0, 0);
    });
    assert_eq!(px(&b, w, 4, 28), [0, 255, 0, 255], "front face drawn, back face culled");
    let b = run(&|c| {
        M::set_front_face(c, FrontFace::CounterClockwise);
        M::set_cull_mode(c, CullMode::Front);
        bind_draw(c, &opaque, &ccw, w, h);
        M::draw(c, 3, 1, 0, 0);
    });
    assert_eq!(px(&b, w, 4, 28), [0, 0, 255, 255], "front face culled");
    // Scissor.
    let b = run(&|c| {
        bind_draw(c, &opaque, &white, w, h);
        M::set_scissor(c, Rect { x: 8, y: 8, width: 8, height: 8 });
        M::draw(c, 3, 1, 0, 0);
    });
    assert_eq!(px(&b, w, 10, 10), [255, 255, 255, 255]);
    assert_eq!(px(&b, w, 20, 10), [0, 0, 255, 255]);
    assert_eq!(b.chunks(4).filter(|p| p[0] == 255).count(), 64, "8x8 scissor");
    // Depth bias moves the far triangle in front of the near one.
    let b = run(&|c| {
        bind_draw(c, &opaque, &near, w, h);
        depth_test(c, CompareOp::Less);
        M::draw(c, 3, 1, 0, 0);
        bind_draw(c, &opaque, &far, w, h);
        M::set_depth_bias_enable(c, true);
        M::set_depth_bias(c, -10_000_000.0, 0.0, 0.0);
        M::draw(c, 3, 1, 0, 0);
    });
    assert_eq!(px(&b, w, 16, 16), [255, 0, 0, 255], "depth bias");
}

/// A constant depth bias counts in steps of the depth format, about as Vulkan's does (for D16,
/// 1/65535): a flat triangle at 0.5 drawn with -5 lands 5 to 8 steps nearer (Apple GPUs: 7). (Madden 27's sun shadow map: D16
/// with a constant of -5 and a slope of -2.5, PA_SU_POLY_OFFSET_DB_FMT_CNTL 0xf0.)
#[test]
fn constant_depth_bias_counts_in_depth_format_steps() {
    let (w, h) = (8, 8);
    let f = Format::R8G8B8A8_UNORM;
    let color = target(f, w, h);
    let d16 = target(Format::D16_UNORM, w, h);
    let p = draw_pipeline(&[f], &[no_blend()], d16.format);
    let tri = vertices(&full(0.5, WHITE));
    let depth_at = |bias: f32| -> u16 {
        let mut out = None;
        one_shot(|c| {
            color_pass(c, &color, BLUE, Some((&d16, 1.0, 0)));
            bind_draw(c, &p, &tri, w, h);
            M::set_depth_test(c, true);
            M::set_depth_write(c, true);
            M::set_depth_compare(c, CompareOp::Always);
            M::set_depth_bias_enable(c, bias != 0.0);
            M::set_depth_bias(c, bias, 0.0, 0.0);
            M::draw(c, 3, 1, 0, 0);
            M::end_rendering(c);
            out = Some(d16.read_back(c, Aspects::DEPTH, 2));
        });
        read::<u16>(&out.unwrap())[(4 * w + 4) as usize]
    };
    let (flat, biased) = (depth_at(0.0), depth_at(-5.0));
    assert!((flat as i32 - 32768).abs() <= 1, "flat {flat}");
    assert!((5..=8).contains(&(flat as i32 - biased as i32)), "bias -5 on D16: {flat} -> {biased}");
}

#[test]
fn indexed_indirect_fan_and_instanced_draws() {
    let (w, h) = (32, 32);
    let f = Format::R8G8B8A8_UNORM;
    let color = target(f, w, h);
    let p = draw_pipeline(&[f], &[no_blend()], Format::UNDEFINED);
    // Vertices 0-3: junk; 4-7: the left half's quad corners; 8-11: the right half's.
    let mut v = vec![([9.0, 9.0, 0.5], RED); 4];
    for (x0, x1) in [(-1.0, 0.0), (0.0, 1.0)] {
        v.extend_from_slice(&[([x0, -1.0, 0.5], WHITE), ([x1, -1.0, 0.5], WHITE), ([x1, 1.0, 0.5], WHITE), ([x0, 1.0, 0.5], WHITE)]);
    }
    let verts = vertices(&v);
    let idx = host(256);
    put(&idx, 0, &[0u16, 1, 2, 0, 2, 3, 0, 0]);
    put(&idx, 64, &[0u32, 1, 2, 3]);
    let ind = host(256);
    put(&ind, 0, &[6u32, 1, 0, 4, 0]); // indexed: 6 indices, 1 instance, first 0, vertex offset 4
    put(&ind, 32, &[6u32, 1, 0, 8, 0]);
    put(&ind, 128, &[3u32, 1, 8, 0]); // a triangle from vertex 8
    let cnt = host(16);
    put(&cnt, 0, &[1u32]);
    let run = |body: &dyn Fn(Cmd)| -> Vec<u8> {
        let mut out = None;
        one_shot(|c| {
            color_pass(c, &color, BLUE, None);
            bind_draw(c, &p, &verts, w, h);
            body(c);
            M::end_rendering(c);
            out = Some(color.read_back(c, Aspects::COLOR, 4));
        });
        read::<u8>(&out.unwrap())
    };
    let left = |b: &[u8]| px(b, w, 4, 16) == [255; 4];
    let right = |b: &[u8]| px(b, w, 28, 16) == [255; 4];
    // 16-bit indices with a vertex offset.
    let b = run(&|c| {
        M::bind_index_buffer(c, idx.buffer, 0, IndexType::U16);
        M::draw_indexed(c, 6, 1, 0, 4, 0);
    });
    assert!(left(&b) && !right(&b), "indexed");
    // Indirect, two draws (both halves); with a count of 1 (left only).
    let b = run(&|c| {
        M::bind_index_buffer(c, idx.buffer, 0, IndexType::U16);
        M::draw_indexed_indirect(c, ind.buffer, 0, 2, 32);
    });
    assert!(left(&b) && right(&b), "indexed indirect");
    let b = run(&|c| {
        M::bind_index_buffer(c, idx.buffer, 0, IndexType::U16);
        M::draw_indexed_indirect_count(c, ind.buffer, 0, cnt.buffer, 0, 2, 32);
    });
    assert!(left(&b) && !right(&b), "indexed indirect count");
    let b = run(&|c| M::draw_indirect(c, ind.buffer, 128, 1, 16));
    assert!(right(&b), "indirect");
    // Fans: without indices (vertices 4-7), and with 32-bit indices (8-11 by vertex offset).
    let b = run(&|c| {
        M::set_topology(c, Topology::TriangleFan);
        M::draw(c, 4, 1, 4, 0);
    });
    assert!(left(&b) && !right(&b), "fan");
    let b = run(&|c| {
        M::set_topology(c, Topology::TriangleFan);
        M::bind_index_buffer(c, idx.buffer, 64, IndexType::U32);
        M::draw_indexed(c, 4, 1, 0, 8, 0);
    });
    assert!(right(&b) && !left(&b), "indexed fan");
    // Indirect fans (arguments a kernel rewrites): without indices, with them, and two indexed
    // draws (left by vertex offset 4, right by 8) with a count of 1.
    let fans = host(256);
    put(&fans, 0, &[4u32, 1, 4, 0]);
    put(&fans, 64, &[4u32, 1, 0, 8, 0]);
    put(&fans, 128, &[4u32, 1, 0, 4, 0, 0, 0, 0, 4, 1, 0, 8, 0]);
    let b = run(&|c| {
        M::set_topology(c, Topology::TriangleFan);
        M::draw_indirect(c, fans.buffer, 0, 1, 16);
    });
    assert!(left(&b) && !right(&b), "indirect fan");
    let b = run(&|c| {
        M::set_topology(c, Topology::TriangleFan);
        M::bind_index_buffer(c, idx.buffer, 64, IndexType::U32);
        M::draw_indexed_indirect(c, fans.buffer, 64, 1, 20);
    });
    assert!(right(&b) && !left(&b), "indexed indirect fan");
    let b = run(&|c| {
        M::set_topology(c, Topology::TriangleFan);
        M::bind_index_buffer(c, idx.buffer, 64, IndexType::U32);
        M::draw_indexed_indirect(c, fans.buffer, 128, 2, 32);
    });
    assert!(right(&b) && left(&b), "two indexed indirect fans");
    let b = run(&|c| {
        M::set_topology(c, Topology::TriangleFan);
        M::bind_index_buffer(c, idx.buffer, 64, IndexType::U32);
        M::draw_indexed_indirect_count(c, fans.buffer, 128, cnt.buffer, 0, 2, 32);
    });
    assert!(left(&b) && !right(&b), "indexed indirect fans with a count");
    // Two instances: the second moved right by the push constant's offset.
    let b = run(&|c| {
        M::bind_index_buffer(c, idx.buffer, 0, IndexType::U16);
        M::draw_indexed(c, 6, 2, 0, 4, 0);
    });
    assert!(left(&b) && right(&b), "instanced");
}

#[test]
fn clears_inside_a_pass() {
    let (w, h) = (32, 32);
    let f = Format::R8G8B8A8_UNORM;
    let color = target(f, w, h);
    let depth = target(Format::D32_SFLOAT, w, h);
    let (mut cb, mut db, mut area) = (None, None, None);
    one_shot(|c| {
        color_pass(c, &color, BLUE, Some((&depth, 1.0, 0)));
        M::clear_attachments(c, &[ClearAttachment::Color { index: 0, value: ClearColor::Float(RED) }, ClearAttachment::Depth(0.25)], &[Rect { x: 8, y: 4, width: 4, height: 6 }]);
        M::end_rendering(c);
        cb = Some(color.read_back(c, Aspects::COLOR, 4));
        db = Some(depth.read_back(c, Aspects::DEPTH, 4));
        // A clear of a render area smaller than the target.
        let colors = [Some(ColorAttachment { view: color.view, load: LoadOp::Clear, clear: ClearColor::Float(GREEN) })];
        M::begin_rendering(c, &RenderingDesc { colors: &colors, depth: None, area: Rect { x: 16, y: 16, width: 16, height: 16 }, layers: 1 });
        M::end_rendering(c);
        area = Some(color.read_back(c, Aspects::COLOR, 4));
    });
    let (cb, db, area) = (read::<u8>(&cb.unwrap()), read::<f32>(&db.unwrap()), read::<u8>(&area.unwrap()));
    assert_eq!(cb.chunks(4).filter(|p| *p == [255, 0, 0, 255]).count(), 24);
    assert_eq!(px(&cb, w, 9, 5), [255, 0, 0, 255]);
    assert_eq!(px(&cb, w, 7, 5), [0, 0, 255, 255]);
    assert_eq!(db[(5 * w + 9) as usize], 0.25);
    assert_eq!(db[0], 1.0);
    assert_eq!(px(&area, w, 20, 20), [0, 255, 0, 255], "inside the render area");
    assert_eq!(px(&area, w, 9, 5), [255, 0, 0, 255], "outside it, kept");
}

/// A clear inside `begin_conditional` runs where its dword is not 0 and draws nothing where it
/// is (`Exec::clear_on_gpu`'s fast clears decided on the GPU, no drain).
#[test]
fn conditional_clears_follow_their_dword() {
    assert!(M::conditional());
    let (w, h) = (16, 16);
    let f = Format::R8G8B8A8_UNORM;
    let (off, on) = (target(f, w, h), target(f, w, h));
    let words = host(16);
    put(&words, 0, &[0u32, 1u32]);
    // (A buffer with a GPU address can carry the condition: `Exec::clear_on_gpu` asks first.)
    assert_eq!(M::conditional_on(words.buffer), words.address != 0);
    assert!(M::conditional_on(words.buffer));
    let (mut a, mut b) = (None, None);
    one_shot(|c| {
        for (t, at) in [(&off, 0u64), (&on, 4u64)] {
            color_pass(c, t, BLUE, None);
            M::end_rendering(c);
            M::begin_conditional(c, words.buffer, at);
            let colors = [Some(ColorAttachment { view: t.view, load: LoadOp::Load, clear: ClearColor::Float([0.0; 4]) })];
            M::begin_rendering(c, &RenderingDesc { colors: &colors, depth: None, layers: 1, area: Rect { x: 0, y: 0, width: w, height: h } });
            M::clear_attachments(c, &[ClearAttachment::Color { index: 0, value: ClearColor::Float(RED) }], &[Rect { x: 0, y: 0, width: w, height: h }]);
            M::end_rendering(c);
            M::end_conditional(c);
        }
        a = Some(off.read_back(c, Aspects::COLOR, 4));
        b = Some(on.read_back(c, Aspects::COLOR, 4));
    });
    let (a, b) = (read::<u8>(&a.unwrap()), read::<u8>(&b.unwrap()));
    assert!(a.chunks(4).all(|p| p == [0, 0, 255, 255]), "dword 0: not cleared");
    assert!(b.chunks(4).all(|p| p == [255, 0, 0, 255]), "dword 1: cleared");
}

#[test]
fn rect_lists() {
    let (w, h) = (32, 32);
    let f = Format::R8G8B8A8_UNORM;
    let color = target(f, w, h);
    let (vs, fs) = (words(DRAW_VS), words(RECT_FS));
    // The vertex stage writes location 0; the pixel stage also reads 1 (zeros).
    let gs = rdna::translate::gs::rect_list_gs(0b1, 0b11);
    let b = [BindingDesc { binding: 0, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::VERTEX }];
    let p = gfx(&[(StageKind::Vertex, &vs), (StageKind::Geometry, &gs), (StageKind::Fragment, &fs)], &[f], &[no_blend()], Format::UNDEFINED, &b, 16);
    // A rect's three corners: (-1, 1) top left, (0, 1) top right, (-1, 0) bottom left; the fourth
    // (0, 0) derived. Colours: the fourth corner's is v1 + v2 - v0.
    let v = vertices(&[([-1.0, 1.0, 0.5], [0.5, 0.0, 0.0, 1.0]), ([0.0, 1.0, 0.5], [0.5, 0.5, 0.0, 1.0]), ([-1.0, 0.0, 0.5], [0.5, 0.0, 0.5, 1.0])]);
    let idx = host(64);
    put(&idx, 0, &[0u16, 1, 2, 0]);
    // Indirect arguments: one rect without indices, one with; a count of 0.
    let ind = host(128);
    put(&ind, 0, &[3u32, 1, 0, 0]);
    put(&ind, 64, &[3u32, 1, 0, 0, 0]);
    let zero = host(16);
    put(&zero, 0, &[0u32]);
    let mut outs = Vec::new();
    for (indexed, indirect, counted) in [(false, false, false), (true, false, false), (false, true, false), (true, true, false), (true, true, true)] {
        let mut out = None;
        one_shot(|c| {
            color_pass(c, &color, [0.0, 0.0, 0.0, 0.0], None);
            bind_draw(c, &p, &v, w, h);
            if indexed {
                M::bind_index_buffer(c, idx.buffer, 0, IndexType::U16);
            }
            match (indexed, indirect, counted) {
                (_, _, true) => M::draw_indexed_indirect_count(c, ind.buffer, 64, zero.buffer, 0, 1, 20),
                (true, true, _) => M::draw_indexed_indirect(c, ind.buffer, 64, 1, 20),
                (false, true, _) => M::draw_indirect(c, ind.buffer, 0, 1, 16),
                (true, false, _) => M::draw_indexed(c, 3, 1, 0, 0, 0),
                (false, false, _) => M::draw(c, 3, 1, 0, 0),
            }
            M::end_rendering(c);
            out = Some(color.read_back(c, Aspects::COLOR, 4));
        });
        outs.push(read::<u8>(&out.unwrap()));
    }
    assert_eq!(outs.pop().unwrap().chunks(4).filter(|p| p[3] != 0).count(), 0, "indirect with a count of 0");
    for b in &outs {
        let covered = b.chunks(4).filter(|p| p[3] != 0).count();
        assert_eq!(covered, 16 * 16, "the top-left quarter, all four corners");
        // Near the derived corner (bottom right of the rect): v1 + v2 - v0 = (0.5, 0.5, 0.5).
        let p = px(b, w, 15, 15);
        assert!(p[0].abs_diff(128) <= 4 && p[1].abs_diff(120) <= 12 && p[2].abs_diff(120) <= 12, "{p:?}");
    }
    assert_eq!(outs[0], outs[1], "indexed and not");
    assert_eq!((&outs[0], &outs[1]), (&outs[2], &outs[3]), "indirect as direct");
    // The same rect with its right angle at the second corner (top left, top right, bottom
    // right) and at the third: the same texels covered.
    for c in [[[-1.0f32, 1.0], [0.0, 1.0], [0.0, 0.0]], [[-1.0, 0.0], [0.0, 1.0], [-1.0, 1.0]]] {
        let v = vertices(&c.map(|p| ([p[0], p[1], 0.5], [0.5, 0.0, 0.0, 1.0])));
        let mut out = None;
        one_shot(|cmd| {
            color_pass(cmd, &color, [0.0, 0.0, 0.0, 0.0], None);
            bind_draw(cmd, &p, &v, w, h);
            M::draw(cmd, 3, 1, 0, 0);
            M::end_rendering(cmd);
            out = Some(color.read_back(cmd, Aspects::COLOR, 4));
        });
        let b = read::<u8>(&out.unwrap());
        for (i, t) in b.chunks(4).enumerate() {
            let inside = i % 32 < 16 && i / 32 < 16;
            assert_eq!(t[3] != 0, inside, "texel {i} of {c:?}");
        }
    }
}

#[test]
fn per_vertex_values_read_back_from_the_geometry_stage() {
    for (per_vertex, batch) in [(vec![(1, [20, 21])], false), (vec![(3, [4, 5]), (6, [7, 8]), (0, [9, 10])], true)] {
        let io = BaryIo { per_vertex, bary: [24, 25] };
        let ps_in = 0b1111_1111_111 | (1 << 24) | (1 << 25) | if batch { 1 << rdna::translate::BATCH_VARYING } else { 0 };
        let gs = rdna::translate::gs::bary_gs(0xff, ps_in, &io, batch);
        assert_eq!(bary_io(&gs).unwrap(), (io, batch));
    }
    assert!(!is_rect_list(&rdna::translate::gs::bary_gs(1, 1, &BaryIo { per_vertex: vec![], bary: [2, 3] }, false)).unwrap());
    assert!(is_rect_list(&rdna::translate::gs::rect_list_gs(1, 1)).unwrap());
}

/// A pass that tests depth EQUAL finds every pixel of a depth pass whose pixel program cuts holes and
/// has notes for the emulator, and the notes still come (`notes`): with them in the program itself
/// some 2% of the pixels are lost on an M4 Max, their depth one last bit off.
#[test]
fn a_depth_pass_with_notes_leaves_the_depth_an_equal_test_finds() {
    let (w, h) = (640, 360);
    let (vs, cut, colour) = (words(CUT_VS), words(CUT_FS), words(CUT_COLOUR_FS));
    let bindings = [BindingDesc { binding: 0, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::FRAGMENT }];
    let (cf, df) = ([Format::R8G8B8A8_UNORM], Format::D32_SFLOAT);
    let first = [BlendState { write_mask: 0, ..no_blend() }];
    let run = |writes| {
        let depth_only = gfx_that(writes, &[(StageKind::Vertex, &vs), (StageKind::Fragment, &cut)], &cf, &first, df, &bindings, 0);
        let equal = gfx_that(Some([false; 2]), &[(StageKind::Vertex, &vs), (StageKind::Fragment, &colour)], &cf, &[no_blend()], df, &bindings, 0);
        let (color, depth) = (target(cf[0], w, h), target(df, w, h));
        let notes = host(16);
        put(&notes, 0, &[0u32; 4]);
        let (mut cb, mut db) = (None, None);
        one_shot(|c| {
            color_pass(c, &color, [0.0; 4], Some((&depth, 0.0, 0)));
            M::set_viewport(c, Viewport { x: 0.0, y: h as f32, width: w as f32, height: -(h as f32), min_depth: 0.0, max_depth: 1.0 });
            M::set_scissor(c, Rect { x: 0, y: 0, width: w, height: h });
            M::set_topology(c, Topology::TriangleList);
            M::set_depth_test(c, true);
            for (p, write, op) in [(&depth_only, true, CompareOp::GreaterOrEqual), (&equal, false, CompareOp::Equal)] {
                M::bind_pipeline(c, BindPoint::Graphics, p.pipeline);
                M::push_bindings(c, BindPoint::Graphics, p.layout, &[(0, DescKind::StorageBuffer, M::buffer_range(notes.buffer, 0, notes.size))], &[]);
                M::set_depth_write(c, write);
                M::set_depth_compare(c, op);
                M::draw(c, 64 * 64 * 6, 1, 0, 0);
            }
            M::end_rendering(c);
            cb = Some(color.read_back(c, Aspects::COLOR, 4));
            db = Some(depth.read_back(c, Aspects::DEPTH, 4));
        });
        let (c, d) = (read::<u8>(&cb.unwrap()), read::<f32>(&db.unwrap()));
        let covered = d.iter().filter(|d| **d != 0.0).count();
        let lost = d.iter().zip(c.chunks(4)).filter(|(d, c)| **d != 0.0 && c[0] == 0).count();
        (covered, lost, read::<u32>(&notes)[0])
    };
    // (Whose writes they are is not known: they stay.)
    let (covered, lost, _) = run(None);
    println!("notes in the depth pass's program: {lost} of {covered} pixels lost");
    let (apart, lost, notes) = run(Some([false; 2]));
    println!("notes apart: {lost} of {apart} pixels lost, {notes} notes");
    assert_eq!(apart, covered, "the same holes");
    assert!(covered > 100_000, "{covered} pixels drawn");
    assert_eq!(lost, 0, "of {covered} pixels");
    assert!(notes > 50_000, "{notes} notes");
}

/// Programs that give their own depth or are tested early draw the same colours and depths with their
/// notes taken out (`notes`), and the notes still come.
#[test]
fn notes_taken_from_a_program_with_its_own_depth_or_early_tests_change_nothing_drawn() {
    let (w, h) = (640, 360);
    let vs = words(CUT_VS);
    let bindings = [BindingDesc { binding: 0, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::FRAGMENT }];
    let (cf, df) = ([Format::R8G8B8A8_UNORM], Format::D32_SFLOAT);
    for (fs, what) in NOTED_FS.iter().zip(["its own depth", "early tests"]) {
        let fs = words(fs);
        let run = |writes| {
            let p = gfx_that(writes, &[(StageKind::Vertex, &vs), (StageKind::Fragment, &fs)], &cf, &[no_blend()], df, &bindings, 0);
            let (color, depth) = (target(cf[0], w, h), target(df, w, h));
            let notes = host(16);
            let (mut cb, mut db) = (None, None);
            one_shot(|c| {
                color_pass(c, &color, [0.0; 4], Some((&depth, 0.0, 0)));
                M::set_viewport(c, Viewport { x: 0.0, y: h as f32, width: w as f32, height: -(h as f32), min_depth: 0.0, max_depth: 1.0 });
                M::set_scissor(c, Rect { x: 0, y: 0, width: w, height: h });
                M::set_topology(c, Topology::TriangleList);
                M::set_depth_test(c, true);
                M::bind_pipeline(c, BindPoint::Graphics, p.pipeline);
                M::push_bindings(c, BindPoint::Graphics, p.layout, &[(0, DescKind::StorageBuffer, M::buffer_range(notes.buffer, 0, notes.size))], &[]);
                M::set_depth_write(c, true);
                M::set_depth_compare(c, CompareOp::GreaterOrEqual);
                M::draw(c, 64 * 64 * 6, 1, 0, 0);
                M::end_rendering(c);
                cb = Some(color.read_back(c, Aspects::COLOR, 4));
                db = Some(depth.read_back(c, Aspects::DEPTH, 4));
            });
            (read::<u32>(&cb.unwrap()), read::<u32>(&db.unwrap()), read::<u32>(&notes)[0])
        };
        // (Whose writes they are is not known: they stay.)
        let (inside, apart) = (run(None), run(Some([false; 2])));
        println!("{what}: {} notes in the program, {} apart", inside.2, apart.2);
        assert!(inside.0.iter().filter(|c| **c != 0).count() > 100_000, "{what}: little drawn");
        assert!(inside.0 == apart.0, "{what}: other colours");
        assert!(inside.1 == apart.1, "{what}: other depths");
        assert!(inside.2 > 50_000 && apart.2 > 50_000, "{what}: {} and {} notes", inside.2, apart.2);
    }
}

/// A mesh stage made from a vertex stage keeps the mark that has Metal compute its positions as the
/// vertex stage's: a pass that tests depth EQUAL draws with one over a depth pass drawn with the
/// other.
#[test]
fn a_mesh_stage_marks_its_positions_invariant() {
    let (vs, meshfs) = (words(PV_VS), words(PV_MESH));
    let io = BaryIo { per_vertex: vec![(1, [20, 21])], bary: [24, 25] };
    let ps_in_mask = super::locations(&meshfs, StorageClass::Input).unwrap();
    let gs = rdna::translate::gs::bary_gs(0b111, ps_in_mask, &io, false);
    let (io, batch) = super::bary_io(&gs).unwrap();
    let (_, vl, _) = super::shader::reflect(&vs).unwrap();
    let spec = rdna::translate::mesh::MeshSpec { io: &io, ps_in_mask, batch, draw_binding: vl.slots.last().map_or(0, |s| s.binding + 1) };
    let mesh = rdna::translate::mesh::vertex_to_mesh(&vs, &spec).unwrap();
    let source = super::msl(&mesh).unwrap().source;
    let marks: Vec<&str> = source.lines().filter(|l| l.contains("[[position")).collect();
    assert!(source.contains(super::super::POSITION_INVARIANT), "positions: {marks:?}");
}

/// The per-vertex route (mesh pipeline from the vertex stage and the generated geometry stage)
/// against the vertex pipeline drawing the reference: the same coverage, and the pixel stage's
/// per-vertex values (rebuilt from the three corners and the barycentrics) equal to the hardware's
/// interpolation, for lists, strips, fans, 16/32-bit indices with offsets, instancing, more than
/// one threadgroup, and indirect draws (tools/metal-checks/mesh-vertex draws the same cases).
#[test]
fn per_vertex_mesh_route() {
    let (w, h) = (320, 320);
    let f32x4 = Format::R32G32B32A32_SFLOAT;
    let (vs, refs, meshfs) = (words(PV_VS), words(PV_REF), words(PV_MESH));
    let io = BaryIo { per_vertex: vec![(1, [20, 21])], bary: [24, 25] };
    let ps_in = super::locations(&meshfs, StorageClass::Input).unwrap();
    let gs = rdna::translate::gs::bary_gs(0b111, ps_in, &io, false);
    let blends = [no_blend(), no_blend()];
    let reference = gfx(&[(StageKind::Vertex, &vs), (StageKind::Fragment, &refs)], &[f32x4, f32x4], &blends, Format::UNDEFINED, &[], 0);
    let mesh = gfx(&[(StageKind::Vertex, &vs), (StageKind::Geometry, &gs), (StageKind::Fragment, &meshfs)], &[f32x4, f32x4], &blends, Format::UNDEFINED, &[], 0);
    let dec = words(PV_CORNERS);
    let decoding = gfx(&[(StageKind::Vertex, &vs), (StageKind::Geometry, &gs), (StageKind::Fragment, &dec)], &[f32x4, f32x4], &blends, Format::UNDEFINED, &[], 0);
    let t = [target(f32x4, w, h), target(f32x4, w, h)];
    let idx_data: Vec<u32> = (0..200u32).map(|i| (i * 7 + 3) % 61).collect();
    let idx32 = host(1024);
    put(&idx32, 0, &idx_data);
    let idx16 = host(1024);
    put(&idx16, 0, &idx_data.iter().map(|x| *x as u16).collect::<Vec<_>>());
    // Strips with primitive restart: every 9th index the all-ones value.
    let idx16r = host(1024);
    put(&idx16r, 0, &idx_data.iter().enumerate().map(|(i, x)| if i % 9 == 8 { 0xffff } else { *x as u16 }).collect::<Vec<_>>());
    let ind = host(256);
    put(&ind, 0, &[30u32, 1, 3, 0]); // 10 triangles from vertex 3
    put(&ind, 64, &[60u32, 2, 4, 5, 1]); // indexed: 60 indices from 4, vertex offset 5, 2 instances from 1
    let cnt = host(16);
    put(&cnt, 0, &[1u32]);
    #[derive(Clone, Copy)]
    enum D {
        Draw(Topology, u32, u32, u32, u32),
        Indexed(Topology, IndexType, u32, u32, i32, u32),
        Indirect,
        IndexedIndirectCount,
        StripRestart(u32),
    }
    let cases = [
        ("list", D::Draw(Topology::TriangleList, 27, 1, 0, 0)),
        ("list first 6", D::Draw(Topology::TriangleList, 15, 1, 6, 0)),
        ("list u32 idx", D::Indexed(Topology::TriangleList, IndexType::U32, 120, 1, 5, 2)),
        ("list u16 idx odd first", D::Indexed(Topology::TriangleList, IndexType::U16, 120, 1, 7, 3)),
        ("strip", D::Draw(Topology::TriangleStrip, 22, 1, 0, 0)),
        ("strip u16 idx", D::Indexed(Topology::TriangleStrip, IndexType::U16, 35, 1, 2, 1)),
        ("fan", D::Draw(Topology::TriangleFan, 14, 1, 0, 0)),
        ("list x3 instances", D::Draw(Topology::TriangleList, 30, 3, 0, 2)),
        ("list 70 tris", D::Indexed(Topology::TriangleList, IndexType::U32, 210 - 15, 1, 0, 0)),
        ("indirect", D::Indirect),
        ("indexed indirect count", D::IndexedIndirectCount),
        ("strip u16 restart", D::StripRestart(60)),
    ];
    let draw = |c: Cmd, d: D| match d {
        D::Draw(t, n, inst, first, finst) => {
            M::set_topology(c, t);
            M::draw(c, n, inst, first, finst);
        }
        D::Indexed(t, ty, n, inst, voff, first) => {
            M::set_topology(c, t);
            let b = if ty == IndexType::U16 { &idx16 } else { &idx32 };
            M::bind_index_buffer(c, b.buffer, 0, ty);
            M::draw_indexed(c, n, inst, first, voff, 0);
        }
        D::Indirect => {
            M::set_topology(c, Topology::TriangleList);
            M::draw_indirect(c, ind.buffer, 0, 1, 16);
        }
        D::StripRestart(n) => {
            M::set_topology(c, Topology::TriangleStrip);
            M::set_primitive_restart(c, true);
            M::bind_index_buffer(c, idx16r.buffer, 0, IndexType::U16);
            M::draw_indexed(c, n, 1, 1, 3, 0);
        }
        D::IndexedIndirectCount => {
            M::set_topology(c, Topology::TriangleList);
            M::bind_index_buffer(c, idx32.buffer, 0, IndexType::U32);
            M::draw_indexed_indirect_count(c, ind.buffer, 64, cnt.buffer, 0, 2, 32);
        }
    };
    // (Culling, the front's winding, a small picture off the middle behind a scissor.)
    type How = (CullMode, FrontFace, bool);
    let hows: Vec<How> = [CullMode::None, CullMode::Back, CullMode::Front].into_iter().flat_map(|c| [FrontFace::Clockwise, FrontFace::CounterClockwise].into_iter().flat_map(move |f| [false, true].map(|s| (c, f, s)))).collect();
    let mut drawn = 0;
    let render = |p: &Built<Pipeline, PipelineLayout, BindLayout>, d: D, how: How| -> [Vec<f32>; 2] {
        let mut out = (None, None);
        one_shot(|c| {
            let clear = ClearColor::Float([-7.0; 4]);
            let colors = [Some(ColorAttachment { view: t[0].view, load: LoadOp::Clear, clear }), Some(ColorAttachment { view: t[1].view, load: LoadOp::Clear, clear })];
            M::begin_rendering(c, &RenderingDesc { colors: &colors, depth: None, area: Rect { x: 0, y: 0, width: w, height: h }, layers: 1 });
            M::bind_pipeline(c, BindPoint::Graphics, p.pipeline);
            let (cull, front, small) = how;
            let v = if small { [30.3, 90.6, 47.0, -61.0] } else { [0.0, h as f32, w as f32, -(h as f32)] };
            M::set_viewport(c, Viewport { x: v[0], y: v[1], width: v[2], height: v[3], min_depth: 0.0, max_depth: 1.0 });
            M::set_scissor(c, if small { Rect { x: 35, y: 41, width: 33, height: 40 } } else { Rect { x: 0, y: 0, width: w, height: h } });
            M::set_cull_mode(c, cull);
            M::set_front_face(c, front);
            draw(c, d);
            M::end_rendering(c);
            out = (Some(t[0].read_back(c, Aspects::COLOR, 16)), Some(t[1].read_back(c, Aspects::COLOR, 16)));
        });
        [read::<f32>(&out.0.unwrap()), read::<f32>(&out.1.unwrap())]
    };
    let mut failures = Vec::new();
    // (`second`: a pixel stage that decodes the vertices' values, with the mesh stage and with the
    // vertex pipeline that takes its place for lists, `rdna::translate::corners`.)
    for (((name, d), &how), second) in cases.iter().flat_map(|c| hows.iter().map(move |h| (*c, h))).flat_map(|x| [(x, false), (x, true)]) {
        let [rp, ra] = render(if second { &decoding } else { &reference }, d, how);
        quiet::ALWAYS.set(second);
        let [mp, ma] = render(if second { &decoding } else { &mesh }, d, how);
        quiet::ALWAYS.set(false);
        let (mut cov_ref, mut cov_mesh, mut differ, mut worst_pv, mut worst_a) = (0, 0, 0, 0f32, 0f32);
        for i in (0..rp.len()).step_by(4) {
            let (r, m) = (rp[i + 3] != -7.0, mp[i + 3] != -7.0);
            cov_ref += r as u32;
            cov_mesh += m as u32;
            if r != m {
                differ += 1;
                continue;
            }
            if !r {
                continue;
            }
            for k in 0..4 {
                worst_pv = worst_pv.max((rp[i + k] - mp[i + k]).abs() / rp[i + k].abs().max(1.0));
                worst_a = worst_a.max((ra[i + k] - ma[i + k]).abs() / ra[i + k].abs().max(1.0));
            }
        }
        drawn += (cov_ref > 0) as u32;
        let ok = (cov_ref > 0 || how.0 != CullMode::None) && differ <= cov_ref / 1000 && worst_pv < 1e-3 && worst_a < 1e-3;
        eprintln!("{name:24} second {second} {how:?} {} coverage ref {cov_ref:6} mesh {cov_mesh:6} differ {differ:4} | pv rel {worst_pv:.2e} | a rel {worst_a:.2e}", if ok { "OK  " } else { "FAIL" });
        if !ok {
            failures.push((name, second, how));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
    assert!(drawn > 200 && quiet::PICKED.get() == 144 && quiet::VERTEX.get() == 96, "{drawn} drawn, {} by the second state, {} of them without a mesh stage", quiet::PICKED.get(), quiet::VERTEX.get());
}

/// A clip distance (the vertex's x) cuts the left half of a full-screen triangle, in a vertex
/// pipeline and through the per-vertex mesh route (`vertex_to_mesh`), with the vertices read from
/// a storage buffer in both.
#[test]
fn clip_distances_in_both_routes() {
    let (w, h) = (64, 64);
    let f32x4 = Format::R32G32B32A32_SFLOAT;
    let (vs, refs, meshfs) = (words(CLIP_VS), words(PV_REF), words(PV_MESH));
    let io = BaryIo { per_vertex: vec![(1, [20, 21])], bary: [24, 25] };
    let ps_in = super::locations(&meshfs, StorageClass::Input).unwrap();
    let gs = rdna::translate::gs::bary_gs(0b11, ps_in, &io, false);
    let blends = [no_blend(), no_blend()];
    let b = [BindingDesc { binding: 0, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::VERTEX }];
    let vertex = gfx(&[(StageKind::Vertex, &vs), (StageKind::Fragment, &refs)], &[f32x4, f32x4], &blends, Format::UNDEFINED, &b, 0);
    let mesh = gfx(&[(StageKind::Vertex, &vs), (StageKind::Geometry, &gs), (StageKind::Fragment, &meshfs)], &[f32x4, f32x4], &blends, Format::UNDEFINED, &b, 0);
    let v = vertices(&full(0.5, GREEN));
    let t = [target(f32x4, w, h), target(f32x4, w, h)];
    for (name, p) in [("vertex", &vertex), ("mesh", &mesh)] {
        let mut out = None;
        one_shot(|c| {
            let clear = ClearColor::Float([-7.0; 4]);
            let colors = [Some(ColorAttachment { view: t[0].view, load: LoadOp::Clear, clear }), Some(ColorAttachment { view: t[1].view, load: LoadOp::Clear, clear })];
            M::begin_rendering(c, &RenderingDesc { colors: &colors, depth: None, area: Rect { x: 0, y: 0, width: w, height: h }, layers: 1 });
            M::bind_pipeline(c, BindPoint::Graphics, p.pipeline);
            M::push_bindings(c, BindPoint::Graphics, p.layout, &[(0, DescKind::StorageBuffer, M::buffer_range(v.buffer, 0, v.size))], &[]);
            M::set_viewport(c, Viewport { x: 0.0, y: h as f32, width: w as f32, height: -(h as f32), min_depth: 0.0, max_depth: 1.0 });
            M::set_scissor(c, Rect { x: 0, y: 0, width: w, height: h });
            M::set_topology(c, Topology::TriangleList);
            M::draw(c, 3, 1, 0, 0);
            M::end_rendering(c);
            out = Some(t[0].read_back(c, Aspects::COLOR, 16));
        });
        let px = read::<f32>(&out.unwrap());
        let drawn = |x: u32, y: u32| px[((y * w + x) * 4 + 3) as usize] != -7.0;
        let (left, right) = ((0..h).filter(|&y| (0..w / 2 - 1).any(|x| drawn(x, y))).count(), (0..h).filter(|&y| (w / 2 + 1..w).all(|x| drawn(x, y))).count());
        assert_eq!((left, right), (0, h as usize), "{name}: rows drawn left of x = 0, rows drawn whole right of it");
    }
}

/// The same clip distance through the rect-list route: a full-screen rect (three corners and the
/// derived fourth, whose distance is derived as its other outputs are) has its left half cut.
#[test]
fn clip_distances_in_rect_lists() {
    let (w, h) = (32, 32);
    let f = Format::R8G8B8A8_UNORM;
    let color = target(f, w, h);
    let (vs, fs) = (words(CLIP_VS), words(RECT_FS));
    let gs = rdna::translate::gs::rect_list_gs(0b11, 0b11);
    let b = [BindingDesc { binding: 0, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::VERTEX }];
    let p = gfx(&[(StageKind::Vertex, &vs), (StageKind::Geometry, &gs), (StageKind::Fragment, &fs)], &[f], &[no_blend()], Format::UNDEFINED, &b, 0);
    let v = vertices(&[([-1.0, 1.0, 0.5], WHITE), ([1.0, 1.0, 0.5], WHITE), ([-1.0, -1.0, 0.5], WHITE)]);
    let mut out = None;
    one_shot(|c| {
        color_pass(c, &color, [0.0, 0.0, 0.0, 0.0], None);
        M::bind_pipeline(c, BindPoint::Graphics, p.pipeline);
        M::push_bindings(c, BindPoint::Graphics, p.layout, &[(0, DescKind::StorageBuffer, M::buffer_range(v.buffer, 0, v.size))], &[]);
        M::set_viewport(c, Viewport { x: 0.0, y: h as f32, width: w as f32, height: -(h as f32), min_depth: 0.0, max_depth: 1.0 });
        M::set_scissor(c, Rect { x: 0, y: 0, width: w, height: h });
        M::draw(c, 3, 1, 0, 0);
        M::end_rendering(c);
        out = Some(color.read_back(c, Aspects::COLOR, 4));
    });
    let b = read::<u8>(&out.unwrap());
    for y in 0..h {
        for x in 0..w {
            let drawn = px(&b, w, x, y)[3] != 0;
            if x < w / 2 - 1 || x > w / 2 {
                assert_eq!(drawn, x > w / 2, "texel ({x}, {y})");
            }
        }
    }
}

/// Every graphics stage of the title-screen capture (`METAL_SPV_IN`, default
/// ~/Games/prism5-mac/spv-title) through `to_msl` and Metal: vertex stages as vertex-only
/// pipelines and as mesh stages (`vertex_to_mesh`), pixel stages as functions.
#[test]
fn title_graphics_stages() {
    let dir = std::env::var("METAL_SPV_IN").unwrap_or_else(|_| format!("{}/Games/prism5-mac/spv-title", std::env::var("HOME").unwrap_or_default()));
    let Ok(rd) = std::fs::read_dir(&dir) else {
        eprintln!("title stages: {dir} not there; skipped");
        return;
    };
    let mut paths: Vec<_> = rd.map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "spv")).collect();
    paths.sort();
    let (mut vs_ok, mut mesh_ok, mut fs_ok, mut other, mut vulkan_only) = (0, 0, 0, 0, 0);
    let mut failed = Vec::new();
    let io = BaryIo { per_vertex: vec![(0, [20, 21])], bary: [24, 25] };
    for path in &paths {
        let w = words(&std::fs::read(path).unwrap());
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        let Ok((stage, _, _)) = shader::reflect(&w) else {
            other += 1;
            continue;
        };
        let r = match stage {
            shader::Stage::Vertex => (|| {
                let st = [GfxStage { kind: StageKind::Vertex, spirv: &w, name: name.clone() }];
                let b = GfxBuild { stages: &st, bindings: &[], push_mode: true, push_constants: &[], topology_class: Topology::TriangleList, patches: false, depth_clamp: false, viewport_clamp: false, fill: 0, colors: &[], blend: &[], depth: Format::UNDEFINED, cache_key: 0, code_fingerprint: 0, writes: None, describe: &|| String::new() };
                compile(&b)?;
                vs_ok += 1;
                let spec = rdna::translate::mesh::MeshSpec { io: &io, ps_in_mask: 1 | (1 << 20) | (1 << 21) | (1 << 24) | (1 << 25), batch: false, draw_binding: 60 };
                let mesh = rdna::translate::mesh::vertex_to_mesh(&w, &spec)?;
                let m = shader::to_msl(&mesh)?;
                function(&*lib(&m.source, &m.entry, "mesh stage")?, &m.entry)?;
                mesh_ok += 1;
                Ok::<(), String>(())
            })(),
            // (Pixel stages translated for hardware barycentrics read PerVertexKHR inputs: the
            // Vulkan route, never Metal's; counted apart.)
            shader::Stage::Fragment if rspirv::dr::load_words(&w).is_ok_and(|m| m.annotations.iter().any(|a| a.operands.get(1) == Some(&Operand::Decoration(Decoration::PerVertexKHR)))) => {
                vulkan_only += 1;
                Ok(())
            }
            shader::Stage::Fragment => (|| {
                let m = shader::to_msl(&w)?;
                function(&*lib(&m.source, &m.entry, "pixel stage")?, &m.entry)?;
                fs_ok += 1;
                Ok(())
            })(),
            _ => {
                other += 1;
                Ok(())
            }
        };
        if let Err(e) = r {
            failed.push(format!("{name}: {}", e.lines().next().unwrap_or("")));
        }
    }
    for f in failed.iter().take(10) {
        eprintln!("  {f}");
    }
    eprintln!("graphics stages in {dir}: {vs_ok} vertex pipelines, {mesh_ok} mesh stages, {fs_ok} pixel stages, {} failed; {vulkan_only} PerVertexKHR pixel stages (Vulkan only), {other} others", failed.len());
    assert!(failed.is_empty());
}

/// An NGG primitive shader that makes its own triangle (lanes 0-2 export a vertex at (lane,
/// lane >> 1) and a red parameter, lane 0 the primitive 0, 1, 2), translated as the core does
/// (`Spec::ngg_mesh`), draws through the NGG mesh route: the triangle's pixels and no others.
#[test]
fn ngg_primitive_shader_draws_its_triangle() {
    // And with a distance 0.5 - x that culls, written as one that clips (Metal), the part right of
    // NDC x = 0.5 cut.
    for distance in [false, true] {
        ngg_triangle(distance);
    }
}

fn ngg_triangle(distance: bool) {
    use rdna::asm::{Asm, Mods, Src::*};
    use rdna::translate::mesh::{NGG_PUSH_BYTES, NGG_PUSH_OFFSET, NGG_THREADS};
    let mut a = Asm::new();
    // s_mov_b32 m0, 3 vertices | 1 primitive << 12; s_sendmsg GS_ALLOC_REQ.
    a.sop1("s_mov_b32", 124, L(0x1003));
    a.sopp("s_sendmsg", 9);
    a.vop3("v_mbcnt_lo_u32_b32", 5, &[I(-1), I(0)], Mods::default());
    a.vop1("v_cvt_f32_u32", 1, V(5));
    a.vop2("v_lshrrev_b32", 6, I(1), 5);
    a.vop1("v_cvt_f32_u32", 2, V(6));
    a.vop1("v_mov_b32", 3, I(0));
    // (1.0: inline constant 242.)
    a.vop1("v_mov_b32", 4, Code(242));
    a.vop1("v_mov_b32", 7, L(0x0020_0400));
    a.vop1("v_mov_b32", 8, Code(242));
    a.vop1("v_mov_b32", 9, I(0));
    a.vop1("v_mov_b32", 10, I(0));
    a.vop1("v_mov_b32", 11, Code(242));
    // (0.5: inline constant 240.)
    a.vop2("v_sub_f32", 12, Code(240), 1);
    // exp prim v7 done; exp param0 v8-v11; exp pos0 v1-v4 done (or: exp pos0 v1-v4; exp pos1 v12,
    // off, off, off done).
    a.raw(&[0xF800_0941, 0x0000_0007, 0xF800_020F, 0x0B0A_0908]);
    if distance {
        a.raw(&[0xF800_00CF, 0x0403_0201, 0xF800_08D1, 0x0000_000C]);
    } else {
        a.raw(&[0xF800_08CF, 0x0403_0201]);
    }
    a.end();
    let code = rdna::decode_program(&a.words()).unwrap();
    assert!(rdna::translate::mesh::makes_primitives(&code));
    let plan = rdna::analysis::analyze(&code, 8, 0);
    let mut spec = rdna::translate::Spec::compute([NGG_THREADS, 1, 1]);
    spec.stage = rdna::translate::Stage::Vertex;
    spec.user_sgprs = 8;
    spec.ngg_mesh = true;
    if distance {
        // (PA_CL_VS_OUT_CNTL: distance 0 culls, the first distance vector exported.)
        spec.pos_xform = rdna::translate::cull_as_clip(rdna::translate::clip_bits(0x40_0100));
    }
    let out = rdna::translate::translate(&code, &plan, &spec).unwrap_or_else(|e| panic!("{e:?}"));
    // (Its user data and the like: storage buffers of zeros.)
    let (_, layout, _) = shader::reflect(&out.spirv).unwrap();
    let bindings: Vec<BindingDesc> = layout.slots.iter().map(|s| BindingDesc { binding: s.binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::MESH }).collect();
    let zeros = host(4096);
    let fs = words(DRAW_FS);
    let st = [GfxStage { kind: StageKind::Mesh, spirv: &out.spirv, name: "ngg".into() }, GfxStage { kind: StageKind::Fragment, spirv: &fs, name: "fs".into() }];
    let pc = [PushRange { stages: ShaderStages::MESH, offset: NGG_PUSH_OFFSET, size: NGG_PUSH_BYTES }];
    let colors = [Format::R8G8B8A8_UNORM];
    let p = M::build_graphics(&GfxBuild {
        stages: &st,
        bindings: &bindings,
        push_mode: true,
        push_constants: &pc,
        topology_class: Topology::TriangleList,
        patches: false,
        depth_clamp: false,
        viewport_clamp: false,
        fill: 0,
        colors: &colors,
        blend: &[no_blend()],
        depth: Format::UNDEFINED,
        cache_key: 0,
        code_fingerprint: 0, writes: None,
        describe: &|| "ngg mesh test".into(),
    })
    .unwrap_or_else(|e| panic!("{e}"));
    let (w, h) = (32, 32);
    let color = target(Format::R8G8B8A8_UNORM, w, h);
    // (Indirect: the same draw from a buffer's (x, y, z).)
    let args = host(64);
    put(&args, 16, &[1u32, 1, 1]);
    for indirect in [false, true] {
        let mut out = None;
        one_shot(|c| {
            color_pass(c, &color, [0.0, 0.0, 0.0, 0.0], None);
            M::bind_pipeline(c, BindPoint::Graphics, p.pipeline);
            let bound: Vec<_> = bindings.iter().map(|b| (b.binding, DescKind::StorageBuffer, M::buffer_range(zeros.buffer, 0, zeros.size))).collect();
            M::push_bindings(c, BindPoint::Graphics, p.layout, &bound, &[]);
            // (No index address, first vertex 0, 3 input points, first instance 0, 3 points a subgroup.)
            let words: Vec<u8> = [0u32, 0, 0, 3, 0, 3].iter().flat_map(|x| x.to_le_bytes()).collect();
            M::push_constants(c, p.layout, ShaderStages::MESH, NGG_PUSH_OFFSET, &words);
            M::set_viewport(c, Viewport { x: 0.0, y: h as f32, width: w as f32, height: -(h as f32), min_depth: 0.0, max_depth: 1.0 });
            M::set_scissor(c, Rect { x: 0, y: 0, width: w, height: h });
            if indirect {
                M::draw_mesh_tasks_indirect(c, args.buffer, 16, 1, 12);
            } else {
                M::draw_mesh_tasks(c, 1, 1, 1);
            }
            M::end_rendering(c);
            out = Some(color.read_back(c, Aspects::COLOR, 4));
        });
        let b = read::<u8>(&out.unwrap());
        // (NDC (0, 0), (1, 0), (2, 1): x in [0, 1], 0 <= y <= x / 2, 1/16 of the target.)
        let drawn: Vec<(u32, u32)> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).filter(|&(x, y)| px(&b, w, x, y)[3] != 0).collect();
        if distance {
            // (Half the triangle: x in [0, 0.5].)
            assert!((10..=30).contains(&drawn.len()), "distance, indirect {indirect}: {} pixels drawn", drawn.len());
            assert!(drawn.iter().all(|&(x, _)| x <= w * 3 / 4), "distance, indirect {indirect}: pixels right of x = 0.5");
            continue;
        }
        assert!((40..=90).contains(&drawn.len()), "indirect {indirect}: {} pixels drawn", drawn.len());
        assert!(drawn.iter().all(|&(x, _)| x >= w / 2), "indirect {indirect}: pixels left of the centre");
        assert!(drawn.iter().all(|&(x, y)| px(&b, w, x, y) == [255, 0, 0, 255]), "indirect {indirect}: not the exported red");
    }
}

/// A triangle draw of a program that exports the primitives it is given (`mesh::NGG_TRI_THREADS`):
/// two indexed triangles, 16-bit and 32-bit indices, one or two a subgroup, vertices 4-7 by the
/// vertex offset, over the target's right upper quarter.
#[test]
fn ngg_indexed_triangles() {
    use rdna::asm::{Asm, Mods, Src::*};
    use rdna::translate::mesh::{NGG_PUSH_BYTES, NGG_PUSH_OFFSET, NGG_TRI_THREADS};
    let mut a = Asm::new();
    // m0 = vertices (s3[7:0]) | primitives (s3[15:8]) << 12.
    a.sop2("s_and_b32", 20, S(3), L(0xFF));
    a.sop2("s_lshl_b32", 21, S(3), I(4));
    a.sop2("s_and_b32", 21, S(21), L(0xF_F000));
    a.sop2("s_or_b32", 124, S(20), S(21));
    a.sopp("s_sendmsg", 9);
    // The primitive from its vertices' offsets, of 4 a vertex.
    a.vop3("v_bfe_u32", 7, &[V(0), I(2), I(14)], Mods::default());
    a.vop2("v_lshrrev_b32", 9, I(18), 0);
    a.vop2("v_lshlrev_b32", 9, I(10), 9);
    a.vop3("v_bfe_u32", 10, &[V(1), I(2), I(14)], Mods::default());
    a.vop2("v_lshlrev_b32", 10, I(20), 10);
    a.vop2("v_or_b32", 7, V(9), 7);
    a.vop2("v_or_b32", 7, V(10), 7);
    // Vertex v5: x = bit 0, y = bit 1, w = bit 2.
    a.vop2("v_and_b32", 1, I(1), 5);
    a.vop1("v_cvt_f32_u32", 1, V(1));
    a.vop3("v_bfe_u32", 2, &[V(5), I(1), I(1)], Mods::default());
    a.vop1("v_cvt_f32_u32", 2, V(2));
    a.vop2("v_lshrrev_b32", 4, I(2), 5);
    a.vop1("v_cvt_f32_u32", 4, V(4));
    a.vop1("v_mov_b32", 3, I(0));
    a.vop1("v_mov_b32", 8, Code(242));
    a.vop1("v_mov_b32", 9, I(0));
    a.vop1("v_mov_b32", 10, I(0));
    a.vop1("v_mov_b32", 11, Code(242));
    a.raw(&[0xF800_0941, 0x0000_0007, 0xF800_020F, 0x0B0A_0908, 0xF800_08CF, 0x0403_0201]);
    a.end();
    let code = rdna::decode_program(&a.words()).unwrap();
    let plan = rdna::analysis::analyze(&code, 8, 8);
    let mut spec = rdna::translate::Spec::compute([NGG_TRI_THREADS, 1, 1]);
    spec.stage = rdna::translate::Stage::Vertex;
    spec.user_sgprs = 8;
    spec.user_base = 8;
    spec.wave64 = true;
    spec.ngg_mesh = true;
    let out = rdna::translate::translate(&code, &plan, &spec).unwrap_or_else(|e| panic!("{e:?}"));
    let mesh = rdna::translate::mesh::ngg_link(&out.spirv, None, 0b11, Some([6, 2])).unwrap();
    let msl = shader::to_msl(&mesh).unwrap();
    assert!(msl.source.contains("spvOwn<float4>") && !msl.source.contains("threadgroup spvUnsafeArray<float4"), "{}", msl.source);
    let (_, layout, _) = shader::reflect(&mesh).unwrap();
    let bindings: Vec<BindingDesc> = layout.slots.iter().map(|s| BindingDesc { binding: s.binding, kind: DescKind::StorageBuffer, count: 1, stages: ShaderStages::MESH }).collect();
    let zeros = host(4096);
    let fs = words(DRAW_FS);
    let st = [GfxStage { kind: StageKind::Mesh, spirv: &mesh, name: "ngg".into() }, GfxStage { kind: StageKind::Fragment, spirv: &fs, name: "fs".into() }];
    let pc = [PushRange { stages: ShaderStages::MESH, offset: NGG_PUSH_OFFSET, size: NGG_PUSH_BYTES }];
    let colors = [Format::R8G8B8A8_UNORM];
    let p = M::build_graphics(&GfxBuild {
        stages: &st,
        bindings: &bindings,
        push_mode: true,
        push_constants: &pc,
        topology_class: Topology::TriangleList,
        patches: false,
        depth_clamp: false,
        viewport_clamp: false,
        fill: 0,
        colors: &colors,
        blend: &[no_blend()],
        depth: Format::UNDEFINED,
        cache_key: 0,
        code_fingerprint: 0, writes: None,
        describe: &|| "ngg triangles test".into(),
    })
    .unwrap_or_else(|e| panic!("{e}"));
    let (w, h) = (32, 32);
    let color = target(Format::R8G8B8A8_UNORM, w, h);
    let mem = host(256);
    // (The first index skipped by the record's `first`; the 16-bit ones at an odd half word.)
    put(&mem, 64, &[9u32, 0, 1, 2, 2, 1, 3]);
    put(&mem, 130, &[9u16, 0, 1, 2, 2, 1, 3]);
    let at = M::buffer_address(mem.buffer);
    for (size, ix, group) in [(2u32, at + 64, 1u32), (2, at + 64, 21), (1, at + 130, 1), (1, at + 130, 21)] {
        put(&mem, 0, &[ix as u32, (ix >> 32) as u32, size, group | 4 << 16, 6, 1, 4, 0]);
        let mut out = None;
        one_shot(|c| {
            color_pass(c, &color, [0.0, 0.0, 0.0, 0.0], None);
            M::bind_pipeline(c, BindPoint::Graphics, p.pipeline);
            let bound: Vec<_> = bindings.iter().map(|b| (b.binding, DescKind::StorageBuffer, M::buffer_range(zeros.buffer, 0, zeros.size))).collect();
            M::push_bindings(c, BindPoint::Graphics, p.layout, &bound, &[]);
            let words: Vec<u8> = [at as u32, (at >> 32) as u32, 0, 0].iter().flat_map(|x| x.to_le_bytes()).collect();
            M::push_constants(c, p.layout, ShaderStages::MESH, NGG_PUSH_OFFSET, &words);
            M::set_viewport(c, Viewport { x: 0.0, y: h as f32, width: w as f32, height: -(h as f32), min_depth: 0.0, max_depth: 1.0 });
            M::set_scissor(c, Rect { x: 0, y: 0, width: w, height: h });
            M::draw_mesh_tasks(c, 2u32.div_ceil(group), 1, 1);
            M::end_rendering(c);
            out = Some(color.read_back(c, Aspects::COLOR, 4));
        });
        let b = read::<u8>(&out.unwrap());
        for y in 0..h {
            for x in 0..w {
                assert_eq!(px(&b, w, x, y)[3] != 0, x >= w / 2 && y < h / 2, "index size {size}, {group} a group: texel ({x}, {y})");
            }
        }
    }
}

/// `kernels::draw_args` for triangles: the workgroups and the record of a draw whose arguments the
/// GPU reads are those the core works out from the same arguments (`draw_triangle_subgroups`), and
/// arguments no draw has make none.
#[test]
fn triangle_arguments_on_the_gpu() {
    use rdna::kernels::{ARGS_PC_WORDS, ARGS_RECORD, ARGS_TRIS, ARGS_TRIS_INDEXED};
    let layout = M::create_pipeline_layout(None, &[PushRange { stages: ShaderStages::COMPUTE, offset: 0, size: 4 * ARGS_PC_WORDS }]).unwrap();
    let code = rdna::kernels::draw_args();
    let pipe = M::create_compute_pipeline(&crate::gpu::hal::ComputeDesc { spirv: &code, layout, subgroup32: false, dispatch_base: false, store: None }).unwrap();
    let mem = host(256);
    let at = M::buffer_address(mem.buffer);
    let ix = 0x1_FFFF_FFF0u64;
    // (arguments, index size, list, triangles a group, indices in the buffer, drawn)
    for (args, size, list, group, indices, drawn) in [
        ([100u32, 3, 7, 11, 5], 2u32, true, 21u32, 1000u32, true),
        ([100, 1, 0, 0, 0], 4, false, 21, 1000, true),
        ([63, 2, 8, 9, 0], 0, true, 21, 0, true),
        ([2, 1, 0, 0, 0], 0, false, 21, 0, true),
        ([0, 1, 0, 0, 0], 2, true, 7, 1000, true),
        ([100, 1, 901, 0, 0], 2, true, 21, 1000, false),
        ([3 << 30, 1, 0, 0, 0], 0, true, 21, 0, false),
    ] {
        put(&mem, 0, &args);
        put(&mem, 128, &[ix as u32, (ix >> 32) as u32, 77, 78, 0, 0, 0, 0]);
        let (dst, rec) = (at + 64, at + 128);
        let kind = if size == 0 { ARGS_TRIS } else { ARGS_TRIS_INDEXED };
        let pc: [u32; ARGS_PC_WORDS as usize] = [at as u32, (at >> 32) as u32, dst as u32, (dst >> 32) as u32, kind, group, indices, size | (list as u32) << 8, rec as u32, (rec >> 32) as u32];
        one_shot(|c| {
            M::bind_pipeline(c, BindPoint::Compute, pipe);
            M::push_constants(c, layout, ShaderStages::COMPUTE, 0, &pc.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
            M::dispatch(c, 1, 1, 1);
        });
        let got = read::<u32>(&mem);
        let count = if drawn { args[0] } else { 0 };
        let tris = if list { count / 3 } else { count.saturating_sub(2) };
        assert_eq!(got[16..19], [tris.div_ceil(group), if drawn { args[1] } else { 0 }, 1], "{args:?}: workgroups");
        let from = ix + if size == 0 { 0 } else { args[2] as u64 * size as u64 };
        let (first, offset, instance) = if size == 0 { (args[2], 0, args[3]) } else { (0, args[3], args[4]) };
        assert_eq!(got[32..40], [from as u32, (from >> 32) as u32, 77, 78, count, first, offset, instance], "{args:?}: record");
        const _: () = assert!(ARGS_RECORD * 4 <= 64);
    }
}

/// A pass over one depth slice of a 3D texture (a 2D-array view of it, as the core asks): that
/// slice is cleared, the others are not; a sampled view of that kind is refused, not fatal.
#[test]
fn slice_of_a_3d_target() {
    let d = ImageDesc { format: Format::R8G8B8A8_UNORM, dim: ImageDim::D3, width: 4, height: 4, depth_or_layers: 4, levels: 1, usage: ImageUsage::COLOR_TARGET | ImageUsage::TRANSFER_SRC | ImageUsage::SAMPLED, cube: false, mutable_format: false, block_views: false, samples: 1 };
    let (image, _, _) = M::create_image(&d, false).unwrap();
    let vd = |layer, usage| ViewDesc { format: d.format, dim: ViewDim::D2Array, swizzle: [Swizzle::R, Swizzle::G, Swizzle::B, Swizzle::A], range: Subresources { aspects: Aspects::COLOR, base_level: 0, levels: 1, base_layer: layer, layers: 1 }, usage, min_lod: 0.0 };
    assert!(M::create_view(image, &vd(0, ViewUsage::Sampled)).is_err());
    assert!(M::create_view(image, &vd(4, ViewUsage::ColorTarget)).is_err());
    let b = host(4 * 4 * 4 * 4);
    one_shot(|c| {
        for (z, clear) in [(0, GREEN), (1, GREEN), (2, RED), (3, GREEN)] {
            let t = Target { image, view: M::create_view(image, &vd(z, ViewUsage::ColorTarget)).unwrap(), format: d.format, w: 4, h: 4 };
            color_pass(c, &t, clear, None);
            M::end_rendering(c);
        }
        M::barrier(c, Stages::ALL, Stages::ALL, &[], &[]);
        let r = BufferImageCopy { image_subresource: ImageLayers { aspect_mask: Aspects::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 }, image_extent: Extent3D { width: 4, height: 4, depth: 4 }, image_offset: Offset3D::default(), ..Default::default() };
        M::copy_image_to_buffer(c, image, Layout::General, b.buffer, &[r]);
    });
    let v = read::<u8>(&b);
    for z in 0..4 {
        let want = if z == 2 { [255, 0, 0, 255] } else { [0, 255, 0, 255] };
        assert!((0..16).all(|i| v[(z * 16 + i) * 4..][..4] == want), "slice {z}");
    }
}

#[test]
fn refusals() {
    let vs = words(DRAW_VS);
    // (A mesh stage with a vertex stage: the per-vertex route sends the geometry stage instead.)
    for kind in [StageKind::TessControl, StageKind::Mesh] {
        let st = [GfxStage { kind: StageKind::Vertex, spirv: &vs, name: "vs".into() }, GfxStage { kind, spirv: &vs, name: "x".into() }];
        let b = GfxBuild { stages: &st, bindings: &[], push_mode: true, push_constants: &[], topology_class: Topology::TriangleList, patches: false, depth_clamp: false, viewport_clamp: false, fill: 0, colors: &[], blend: &[], depth: Format::UNDEFINED, cache_key: 0, code_fingerprint: 0, writes: None, describe: &|| "refused".into() };
        assert!(M::build_graphics(&b).is_err(), "{kind:?}");
    }
    assert!(lost().is_ok());
}

/// The pipelines a run could not make (`METAL_SPV_IN=<METAL_SPV_DUMP's folder>`: its
/// `failures.txt` and stages) made again.
#[test]
fn captured_failures_build() {
    let Ok(dir) = std::env::var("METAL_SPV_IN") else { return };
    let Ok(list) = std::fs::read_to_string(format!("{dir}/failures.txt")) else { return };
    let mut sets: Vec<&str> = list.lines().filter_map(|l| l.strip_prefix("g ")?.split_once(':').map(|x| x.0)).collect();
    sets.sort_unstable();
    sets.dedup();
    let (mut made, mut failed) = (0, Vec::new());
    for set in sets {
        let Ok(stages) = set.split(',').map(|n| std::fs::read(format!("{dir}/{n}.spv")).map(|b| (n, words(&b)))).collect::<Result<Vec<_>, _>>() else { continue };
        let kind = |w: &[u32]| match rspirv::dr::load_words(w).unwrap().entry_points[0].operands[0] {
            Operand::ExecutionModel(rspirv::spirv::ExecutionModel::Vertex) => StageKind::Vertex,
            Operand::ExecutionModel(rspirv::spirv::ExecutionModel::Geometry) => StageKind::Geometry,
            Operand::ExecutionModel(rspirv::spirv::ExecutionModel::MeshEXT) => StageKind::Mesh,
            _ => StageKind::Fragment,
        };
        let st: Vec<GfxStage> = stages.iter().map(|(n, w)| GfxStage { kind: kind(w), spirv: w, name: n.to_string() }).collect();
        let b = GfxBuild { stages: &st, bindings: &[], push_mode: true, push_constants: &[], topology_class: Topology::TriangleList, patches: false, depth_clamp: false, viewport_clamp: false, fill: 0, colors: &[], blend: &[], depth: Format::UNDEFINED, cache_key: 0, code_fingerprint: 0, writes: None, describe: &|| String::new() };
        match compile(&b) {
            Ok(_) => made += 1,
            Err(e) => failed.push(format!("{set}: {}", e.lines().take(3).collect::<Vec<_>>().join(" | "))),
        }
    }
    eprintln!("captured failures: {made} made, {} failed", failed.len());
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The same for compute programs; `METAL_MSL_OUT=<folder>` keeps their MSL.
#[test]
fn captured_compute_failures_build() {
    let Ok(dir) = std::env::var("METAL_SPV_IN") else { return };
    let Ok(list) = std::fs::read_to_string(format!("{dir}/failures.txt")) else { return };
    let names: std::collections::BTreeSet<&str> = list.lines().filter_map(|l| l.strip_prefix("c ")?.split_once(':').map(|x| x.0)).collect();
    let mut failed = Vec::new();
    for n in names {
        let Ok(b) = std::fs::read(format!("{dir}/{n}.spv")) else { continue };
        let w = words(&b);
        if let (Ok(out), Ok(m)) = (std::env::var("METAL_MSL_OUT"), super::super::super::super::store::global().to_msl(&w, true)) {
            std::fs::write(format!("{out}/{n}.metal"), &m.source).unwrap();
        }
        let t = std::time::Instant::now();
        let r = super::super::compile_compute(&w, true).map(|_| ());
        eprintln!("{n}: {r:?} after {} ms", t.elapsed().as_millis());
        if let Err(e) = r {
            failed.push(format!("{n}: {}", e.lines().next().unwrap_or("")));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn integer_targets_do_not_blend() {
    use objc2_metal::MTLPixelFormat as P;
    for pf in [P::R8Uint, P::RG16Uint, P::R32Sint, P::RGBA32Uint, P::RGB10A2Uint] {
        assert!(!super::blendable(pf), "{pf:?}");
    }
    for pf in [P::RGBA8Unorm, P::R8Unorm, P::RG11B10Float, P::RGBA16Float, P::RGB10A2Unorm] {
        assert!(super::blendable(pf), "{pf:?}");
    }
}
