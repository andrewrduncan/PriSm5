//! Image sampling and gathers, and the levels they read.

use super::*;

/// How a sampling instruction selects its level of detail (LOD statistics).
pub(super) enum LodHow {
    /// From the implicit derivatives (fragment), plus the bias operand.
    Implicit(Option<Word>),
    /// The LOD operand.
    Explicit(Word),
    /// From the gradient operands (x and y per dimension).
    Grad(Vec<Word>, Vec<Word>),
    /// The view's first mip (LOD zero).
    Base,
}

/// The coordinate of a level-of-detail query: without the array layer.
pub(super) fn lod_coord(tr: &mut T, coord: Word, rdim: ImageDim) -> R<Word> {
    let f = tr.t.f32;
    let n = match rdim {
        ImageDim::D1Array | ImageDim::D2Array => 2,
        ImageDim::CubeArray => 3,
        _ => return Ok(coord),
    };
    let mut c = Vec::new();
    for k in 0..n {
        c.push(e(tr.b.composite_extract(f, None, coord, [k]))?);
    }
    e(tr.b.composite_construct(if n == 2 { tr.t.v2f } else { tr.t.v3f }, None, c))
}

/// Level of detail from explicit gradients, relative to the view's first
/// mip: log2 of the longer footprint axis in texels.
pub(super) fn grad_lod(tr: &mut T, image: Word, rdim: ImageDim, dx: &[Word], dy: &[Word]) -> R<Word> {
    let f = tr.t.f32;
    let sty = match rdim {
        ImageDim::D1Array | ImageDim::D2Array | ImageDim::D2MsaaArray | ImageDim::D3 | ImageDim::CubeArray => tr.t.v3i,
        _ => tr.t.v2i,
    };
    let z = tr.i(0);
    let size = e(tr.b.image_query_size_lod(sty, None, image, z))?;
    let mut sx = tr.f(0.0);
    let mut sy = tr.f(0.0);
    // (A 3D instruction's third gradient names no axis of a 2D image.)
    let axes = if matches!(rdim, ImageDim::D3 | ImageDim::D3OrD2) { 3 } else { 2 };
    for (j, (&gx, &gy)) in dx.iter().zip(dy.iter()).take(axes).enumerate() {
        let s = e(tr.b.composite_extract(tr.t.i32, None, size, [j as u32]))?;
        let s = e(tr.b.convert_s_to_f(f, None, s))?;
        let a = e(tr.b.f_mul(f, None, gx, s))?;
        let a2 = e(tr.b.f_mul(f, None, a, a))?;
        sx = e(tr.b.f_add(f, None, sx, a2))?;
        let b = e(tr.b.f_mul(f, None, gy, s))?;
        let b2 = e(tr.b.f_mul(f, None, b, b))?;
        sy = e(tr.b.f_add(f, None, sy, b2))?;
    }
    let m = tr.glsl2(f, GLOp::FMax, sx, sy)?;
    let l = tr.glsl1(f, GLOp::Log2, m)?;
    let half = tr.f(0.5);
    e(tr.b.f_mul(f, None, l, half))
}

/// Hardware LOD statistics (`Spec::lod_stats`): when the sampled T# enables
/// counting ([`crate::translate::LOD_INFO_ENABLED`]), adds the active, non-helper lanes
/// to its counter bank: the finest mip they sample (the level of detail
/// relative to the texture's mip 0, floored, 0..14) and their number. The
/// lanes of a subgroup sampling one bank add one atomic pair.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_lod(tr: &mut T, ins: &Inst, image: Word, simg: Word, coord: Word, rdim: ImageDim, how: LodHow) -> R<()> {
    let Some(stats) = tr.lod_stats_var else { return Ok(()) };
    let Some(&(r, _)) = tr.plan.inst_res.get(&ins.pc) else { return Ok(()) };
    let u = tr.t.u32;
    let f = tr.t.f32;
    let bt = tr.t.bool_;
    let info = match tr.image_tables.get(&r).copied() {
        Some(pc) => {
            let idx = table_index(tr, ins, r, pc)?;
            let base = tr.u(crate::translate::table_lod_offset(&tr.plan, r, tr.spec.learn));
            let i = e(tr.b.i_add(u, None, base, idx))?;
            let i = tr.sgpr_index(i)?;
            tr.sgpr_raw(i)?
        }
        None => tr.res_info(r, 0)?,
    };
    // In uniform control flow (implicit derivatives).
    let rel = match how {
        LodHow::Implicit(bias) => {
            let c = lod_coord(tr, coord, rdim)?;
            let q = e(tr.b.image_query_lod(tr.t.v2f, None, simg, c))?;
            let y = e(tr.b.composite_extract(f, None, q, [1]))?;
            match bias {
                Some(b) => {
                    let bf = tr.to_f(b)?;
                    e(tr.b.f_add(f, None, y, bf))?
                }
                None => y,
            }
        }
        LodHow::Explicit(l) => tr.to_f(l)?,
        LodHow::Grad(dx, dy) => grad_lod(tr, image, rdim, &dx, &dy)?,
        LodHow::Base => tr.f(0.0),
    };
    let k8 = tr.u(8);
    let k15 = tr.u(15);
    let sh = e(tr.b.shift_right_logical(u, None, info, k8))?;
    let base = e(tr.b.bitwise_and(u, None, sh, k15))?;
    let basef = e(tr.b.convert_u_to_f(f, None, base))?;
    let abs = e(tr.b.f_add(f, None, rel, basef))?;
    let z = tr.f(0.0);
    let hi = tr.f(14.0);
    let lo = tr.glsl2(f, GLOp::NMax, abs, z)?;
    let cl = tr.glsl2(f, GLOp::NMin, lo, hi)?;
    let fl = tr.glsl1(f, GLOp::Floor, cl)?;
    let mip = e(tr.b.convert_f_to_u(u, None, fl))?;
    let kff = tr.u(0xFF);
    let bank = e(tr.b.bitwise_and(u, None, info, kff))?;
    let ken = tr.u(crate::translate::LOD_INFO_ENABLED);
    let enabled = e(tr.b.u_greater_than_equal(bt, None, info, ken))?;
    let act = tr.active()?;
    let mut cond = e(tr.b.logical_and(bt, None, enabled, act))?;
    if tr.spec.stage == Stage::Fragment {
        let hv = match tr.helper_var {
            Some(v) => v,
            None => {
                let v = tr.input(bt, Some(BuiltIn::HelperInvocation), None);
                tr.helper_var = Some(v);
                v
            }
        };
        let h = e(tr.b.load(bt, None, hv, None, []))?;
        let nh = e(tr.b.logical_not(bt, None, h))?;
        cond = e(tr.b.logical_and(bt, None, cond, nh))?;
    }
    // `Spec::lod_lean`: this invocation's count slot, by its position.
    let slot = if tr.spec.lod_lean { Some(lod_count_slot(tr)?) } else { None };
    tr.guarded(cond, &mut |tr| {
        tr.b.capability(spirv::Capability::GroupNonUniform);
        tr.b.capability(spirv::Capability::GroupNonUniformBallot);
        tr.b.capability(spirv::Capability::GroupNonUniformArithmetic);
        let sg = tr.u(spirv::Scope::Subgroup as u32);
        let scope = tr.u(spirv::Scope::Device as u32);
        let sem = tr.u(0);
        let zero = tr.u(0);
        let k256 = tr.u(256);
        let first = e(tr.b.group_non_uniform_broadcast_first(u, None, sg, bank))?;
        let same = e(tr.b.i_equal(bt, None, bank, first))?;
        let count_at = e(tr.b.i_add(u, None, bank, k256))?;
        let count_at = match slot {
            Some(s) => {
                let off = e(tr.b.i_mul(u, None, s, k256))?;
                e(tr.b.i_add(u, None, count_at, off))?
            }
            None => count_at,
        };
        // The bank's finest mip; under `lod_lean` only when finer than the
        // one it holds.
        let store_min = |tr: &mut T, p: Word, m: Word| -> R<()> {
            if slot.is_none() {
                e(tr.b.atomic_u_min(u, None, p, scope, sem, m))?;
                return Ok(());
            }
            let held = e(tr.b.load(u, None, p, None, []))?;
            let finer = e(tr.b.u_greater_than(bt, None, held, m))?;
            tr.guarded(finer, &mut |tr| {
                e(tr.b.atomic_u_min(u, None, p, scope, sem, m))?;
                Ok(())
            })
        };
        // Lanes sampling the subgroup's first bank (usually all): one lane
        // adds for them.
        tr.guarded(same, &mut |tr| {
            let one = tr.u(1);
            let mm = e(tr.b.group_non_uniform_u_min(u, None, sg, spirv::GroupOperation::Reduce, mip, None))?;
            let n = e(tr.b.group_non_uniform_i_add(u, None, sg, spirv::GroupOperation::Reduce, one, None))?;
            let el = e(tr.b.group_non_uniform_elect(bt, None, sg))?;
            tr.guarded(el, &mut |tr| {
                let p = e(tr.b.access_chain(tr.t.sb_u32, None, stats, [zero, bank]))?;
                store_min(tr, p, mm)?;
                let p = e(tr.b.access_chain(tr.t.sb_u32, None, stats, [zero, count_at]))?;
                e(tr.b.atomic_i_add(u, None, p, scope, sem, n))?;
                Ok(())
            })
        })?;
        let other = e(tr.b.logical_not(bt, None, same))?;
        tr.guarded(other, &mut |tr| {
            let one = tr.u(1);
            let p = e(tr.b.access_chain(tr.t.sb_u32, None, stats, [zero, bank]))?;
            store_min(tr, p, mip)?;
            let p = e(tr.b.access_chain(tr.t.sb_u32, None, stats, [zero, count_at]))?;
            e(tr.b.atomic_i_add(u, None, p, scope, sem, one))?;
            Ok(())
        })
    })
}

/// The LOD-statistics count slot of this invocation (`Spec::lod_lean`):
/// from its position, 8-pixel tiles (pixel stage), its workgroup and wave
/// (compute), its vertex (vertex stage), so that neighbouring subgroups add
/// to different slots.
pub(super) fn lod_count_slot(tr: &mut T) -> R<Word> {
    let u = tr.t.u32;
    let k3 = tr.u(3);
    let k5 = tr.u(5);
    let km = tr.u(crate::translate::LOD_COUNT_SLOTS - 1);
    let h = match tr.spec.stage {
        Stage::Fragment if tr.frag_coord.is_some() => {
            let fc = e(tr.b.load(tr.t.v4f, None, tr.frag_coord.unwrap(), None, []))?;
            let x = e(tr.b.composite_extract(tr.t.f32, None, fc, [0]))?;
            let y = e(tr.b.composite_extract(tr.t.f32, None, fc, [1]))?;
            let x = e(tr.b.convert_f_to_u(u, None, x))?;
            let y = e(tr.b.convert_f_to_u(u, None, y))?;
            let x = e(tr.b.shift_right_logical(u, None, x, k3))?;
            let y = e(tr.b.shift_right_logical(u, None, y, k3))?;
            let y = e(tr.b.shift_left_logical(u, None, y, k3))?;
            e(tr.b.bitwise_xor(u, None, x, y))?
        }
        Stage::Compute if tr.wg_id.is_some() => {
            let w = tr.wg_id.unwrap();
            let x = e(tr.b.composite_extract(u, None, w, [0]))?;
            let y = e(tr.b.composite_extract(u, None, w, [1]))?;
            let y = e(tr.b.shift_left_logical(u, None, y, k3))?;
            let h = e(tr.b.bitwise_xor(u, None, x, y))?;
            match tr.local_index {
                Some(li) => {
                    let wave = e(tr.b.shift_right_logical(u, None, li, k5))?;
                    e(tr.b.i_add(u, None, h, wave))?
                }
                None => h,
            }
        }
        _ => match tr.vertex_ids {
            Some((v, _)) => e(tr.b.shift_right_logical(u, None, v, k5))?,
            None => tr.u(0),
        },
    };
    e(tr.b.bitwise_and(u, None, h, km))
}

/// The components of `v` (along x, y, z) divided by the size of `image`'s largest level: texels to
/// the 0..1 Vulkan's samplers take.
fn texels_to_unit(tr: &mut T, image: Word, rdim: ImageDim, v: &mut [Word]) -> R<()> {
    let (f, i32t) = (tr.t.f32, tr.t.i32);
    let (sty, axes) = match rdim {
        ImageDim::D3 => (tr.t.v3i, 3),
        ImageDim::D1Array | ImageDim::D2Array | ImageDim::D2MsaaArray => (tr.t.v3i, 2),
        _ => (tr.t.v2i, 2),
    };
    // (Multisampled resources are single-sampled host images: their level 0.)
    let z = tr.i(0);
    let size = e(tr.b.image_query_size_lod(sty, None, image, z))?;
    for (j, c) in v.iter_mut().take(axes).enumerate() {
        let s = e(tr.b.composite_extract(i32t, None, size, [j as u32]))?;
        let s = e(tr.b.convert_s_to_f(f, None, s))?;
        *c = e(tr.b.f_div(f, None, *c, s))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sample(tr: &mut T, ins: &Inst, name: &str, image: Word, img_ty: Word, si: Option<usize>, idim: ImageDim, rdim: ImageDim, depth: bool, res_ty: Word, write_result: &dyn Fn(&mut T, Word) -> R<()>) -> R<()> {
    let f = tr.t.f32;
    let gather = name.starts_with("image_gather4");
    let get_lod = name == "image_get_lod";
    let mods: Vec<&str> = name.trim_start_matches("image_sample").trim_start_matches("image_gather4").split('_').filter(|s| !s.is_empty()).collect();
    let has = |m: &str| mods.contains(&m);
    let has_o = has("o");
    let has_c = has("c");
    let has_d = has("d") || has("cd");
    let has_l = has("l");
    let has_b = has("b");
    let has_cl = has("cl");
    let Some(sidx) = si else { return Err(format!("{:#x}: sample without sampler", ins.pc)) };
    // Coordinates in texels (the S#'s FORCE_UNNORMALIZED, the instruction's UNRM): of the view's
    // largest level, which is the one sampled unless the instruction names another.
    let texels = !matches!(rdim, ImageDim::Cube | ImageDim::CubeArray) && (ins.mimg_unorm() || matches!(tr.spec.resources.get(sidx), Some(ResSpec::TexelSampler)));
    let has_lz = has("lz") || texels;
    // A multisampled host image (`Spec::ms_real`): sampling instructions fetch its sample 0
    // (`ms_fetch`); it takes no level, so no size of a level is asked for on the way.
    let ms_host = tr.spec.ms_real
        && matches!(rdim, ImageDim::D2Msaa | ImageDim::D2MsaaArray)
        && tr.plan.inst_res.get(&ins.pc).is_some_and(|&(r, _)| !tr.runtime_images.contains_key(&r) && !tr.image_tables.contains_key(&r));
    // Vulkan compares only on depth formats (on the RTX 4090 not R16_UNORM,
    // R16/R32_SFLOAT): comparisons on color views are emulated with a plain
    // sampler (`compare_texels`).
    let manual_cmp = has_c && !depth && !get_lod && matches!(rdim, ImageDim::D1 | ImageDim::D1Array | ImageDim::D2 | ImageDim::D2Array);
    if has_c && !depth && !manual_cmp && !get_lod {
        tr.warn(format!("{:#x}: depth comparison on a color {rdim:?} image (not emulated)", ins.pc));
    }
    let compare = has_c && !manual_cmp && !get_lod;
    // An S# only known as the program runs: the heap's sampler its words name (comparing ones
    // keep the default S#: the heap holds plain samplers).
    let runtime_sampler = !compare && tr.plan.runtime_samplers.contains(&sidx);
    let sampler = if runtime_sampler {
        let arr = tr.runtime_sampler_heap();
        let idx = super::image::runtime_slot(tr, ins, ins.mimg_ssamp() as u32, true, crate::translate::RUNTIME_SAMPLER_CLASS)?;
        let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, tr.sampler_ty);
        let p = e(tr.b.access_chain(pt, None, arr, [idx]))?;
        tr.b.decorate(p, Decoration::NonUniform, []);
        let s = e(tr.b.load(tr.sampler_ty, None, p, None, []))?;
        tr.b.decorate(s, Decoration::NonUniform, []);
        s
    } else {
        let svar = tr.sampler_var(sidx, compare)?;
        e(tr.b.load(tr.sampler_ty, None, svar, None, []))?
    };
    // (A multisampled host image is only fetched from, `ms_fetch`: no sampled image of it.)
    let simg = if ms_host {
        image
    } else {
        let si_ty = tr.b.type_sampled_image(img_ty);
        e(tr.b.sampled_image(si_ty, None, image, sampler))?
    };
    let runtime_image = tr.plan.inst_res.get(&ins.pc).is_some_and(|&(r, _)| tr.runtime_images.contains_key(&r));
    if runtime_sampler || runtime_image || tr.plan.inst_res.get(&ins.pc).is_some_and(|&(r, _)| tr.image_tables.contains_key(&r)) {
        tr.b.decorate(simg, Decoration::NonUniform, []);
    }
    let mut ad = Addr { ins, next: 0 };
    // Offset, bias and depth comparison value: whole dwords, A16 or not.
    let offset = if has_o { Some(ad.take(tr)?) } else { None };
    let bias = if has_b { Some(ad.take(tr)?) } else { None };
    let zcmp = if has_c { Some(ad.take(tr)?) } else { None };
    // A16: derivatives, coordinates and lod / clamp are f16 values packed two per
    // address VGPR (low half first); the x and y derivative groups and the coordinate
    // group each start at a VGPR. Read as the f32 bits they stand for.
    let a16 = ins.mimg_a16();
    let mut half = ad.next * 2;
    let take_c = |tr: &mut T, ad: &mut Addr, half: &mut u32| -> R<Word> {
        if !a16 {
            return ad.take(tr);
        }
        let r = addr_vgpr(ins, *half / 2);
        let hi = *half % 2 == 1;
        *half += 1;
        let raw = tr.vreg(r)?;
        let x = crate::translate::alu::half_to_f(tr, raw, hi)?;
        tr.to_u(x)
    };
    let gdims = match idim {
        ImageDim::D1 | ImageDim::D1Array => 1,
        ImageDim::D3 => 3,
        _ => 2,
    };
    let derivs = if has_d {
        let mut dx = Vec::new();
        let mut dy = Vec::new();
        for _ in 0..gdims {
            let v = take_c(tr, &mut ad, &mut half)?;
            dx.push(tr.to_f(v)?);
        }
        if a16 {
            half = half.next_multiple_of(2);
        }
        for _ in 0..gdims {
            let v = take_c(tr, &mut ad, &mut half)?;
            dy.push(tr.to_f(v)?);
        }
        if a16 {
            half = half.next_multiple_of(2);
        }
        Some((dx, dy))
    } else {
        None
    };
    let mut cs = Vec::new();
    for _ in 0..coord_count(idim) {
        let v = take_c(tr, &mut ad, &mut half)?;
        cs.push(tr.to_f(v)?);
    }
    let lod_or_clamp = if has_l || has_cl { Some(take_c(tr, &mut ad, &mut half)?) } else { None };
    let cube = matches!(rdim, ImageDim::Cube | ImageDim::CubeArray);
    // Vulkan's own samplers for texels take no level of detail from the pixels around, no offset and
    // no array: divided here instead. (A title's glyphs were sampled 23 images to the right.)
    if texels && !ms_host {
        let space = match idim {
            ImageDim::D1 | ImageDim::D1Array => 1,
            ImageDim::D3 | ImageDim::Cube => 3,
            _ => 2,
        };
        let n = space.min(cs.len());
        texels_to_unit(tr, image, rdim, &mut cs[..n])?;
    }
    // (Gradients choose no level then.)
    let mut derivs = derivs.filter(|_| !texels && !ms_host);
    let coord = if cube {
        // A cube instruction gives face coordinates from 1 to 2 and slice * 8 + face. Any other reads
        // the faces as an array's layers: coordinates from 0 to 1, slice * 6 + face.
        // (Clamped to the face, as a clamping sampler does. One that wraps or mirrors would stay in the
        // face too, at another place; its S# is not known here. Filters cross to the next face at an
        // edge, where a layer ends. Gathers and image_get_lod take the same coordinates.)
        let layers = idim != ImageDim::Cube;
        let (one, half_way) = (tr.f(1.0), tr.f(0.5));
        let at = |k: usize| cs.get(k).copied();
        // (A 1D instruction names no y, one without an array no face.)
        let (y, face) = match idim {
            ImageDim::Cube | ImageDim::D2Array => (at(1), at(2)),
            ImageDim::D1Array => (None, at(1)),
            ImageDim::D1 => (None, None),
            _ => (at(1), None),
        };
        if face.is_none() {
            tr.warn(format!("{:#x}: cube image sampled with dim {:?}", ins.pc, idim));
        }
        let (mut x, mut y) = (cs[0], y.unwrap_or(half_way));
        let mut face = face.unwrap_or_else(|| tr.f(0.0));
        if layers {
            let zero = tr.f(0.0);
            for c in [&mut x, &mut y] {
                let v = tr.glsl3(f, GLOp::FClamp, *c, zero, one)?;
                *c = e(tr.b.f_add(f, None, v, one))?;
            }
            let last = tr.f(if rdim == ImageDim::CubeArray { 8191.0 } else { 5.0 });
            let l = tr.glsl1(f, GLOp::RoundEven, face)?;
            face = tr.glsl3(f, GLOp::FClamp, l, zero, last)?;
        }
        if rdim == ImageDim::CubeArray {
            let per = tr.f(if layers { 6.0 } else { 8.0 });
            let q = e(tr.b.f_div(f, None, face, per))?;
            let slice = tr.glsl1(f, GLOp::Floor, q)?;
            let first = e(tr.b.f_mul(f, None, slice, per))?;
            let fc = e(tr.b.f_sub(f, None, face, first))?;
            let d = cube_dir(tr, x, y, fc)?;
            let x = e(tr.b.composite_extract(f, None, d, [0]))?;
            let y = e(tr.b.composite_extract(f, None, d, [1]))?;
            let z = e(tr.b.composite_extract(f, None, d, [2]))?;
            e(tr.b.composite_construct(tr.t.v4f, None, [x, y, z, slice]))?
        } else {
            cube_dir(tr, x, y, face)?
        }
    } else {
        let n_space = match idim {
            ImageDim::D1 | ImageDim::D1Array => 1,
            ImageDim::D3 | ImageDim::Cube => 3,
            _ => 2,
        };
        let mut v: Vec<Word> = cs.iter().take(n_space).copied().collect();
        let layer = if is_array(idim) { cs.get(n_space).copied() } else { None };
        if matches!(rdim, ImageDim::D1 | ImageDim::D1Array | ImageDim::D2 | ImageDim::D2Array | ImageDim::D2Msaa | ImageDim::D2MsaaArray) {
            if v.len() == 1 {
                // Row centre of the height-1 host image.
                v.push(tr.f(0.5));
            }
            v.truncate(2);
        }
        // A 3D resource sampled by a 1D or 2D instruction (ps 0x1008895d00):
        // the address register after them is its r coordinate, else 0.
        if rdim == ImageDim::D3 && v.len() < 3 {
            if let Some(l) = layer.filter(|_| v.len() == 2) {
                v.push(l);
            }
            while v.len() < 3 {
                v.push(tr.f(0.0));
            }
        }
        if is_array(rdim) {
            let l = match layer {
                Some(l) => l,
                None => tr.f(0.0),
            };
            v.push(l);
        }
        match v.len() {
            1 => v[0],
            2 => e(tr.b.composite_construct(tr.t.v2f, None, v))?,
            3 => e(tr.b.composite_construct(tr.t.v3f, None, v))?,
            _ => e(tr.b.composite_construct(tr.t.v4f, None, v))?,
        }
    };
    if get_lod {
        if tr.spec.stage != Stage::Fragment || ms_host {
            tr.warn(format!("{:#x}: image_get_lod outside fragment shaders returns 0", ins.pc));
            let z = tr.f(0.0);
            let r = e(tr.b.composite_construct(tr.t.v4f, None, [z, z, z, z]))?;
            let r = if res_ty == tr.t.v4f { r } else { e(tr.b.bitcast(res_ty, None, r))? };
            return write_result(tr, r);
        }
        let l = e(tr.b.image_query_lod(tr.t.v2f, None, simg, coord))?;
        let x = e(tr.b.composite_extract(f, None, l, [0]))?;
        let y = e(tr.b.composite_extract(f, None, l, [1]))?;
        let z = tr.f(0.0);
        let r = e(tr.b.composite_construct(tr.t.v4f, None, [x, y, z, z]))?;
        // (Floats whatever the image holds: their bits in an integer image's result type.)
        let r = if res_ty == tr.t.v4f { r } else { e(tr.b.bitcast(res_ty, None, r))? };
        return write_result(tr, r);
    }
    // A sample with gradients and a finest level (the clamp: the mips loaded so far): both
    // gradients grow by what takes their level up to it, which keeps the ratio of the two.
    if let (Some((dx, dy)), Some(c), true, false) = (&mut derivs, lod_or_clamp, has_cl, cube) {
        let c = tr.to_f(c)?;
        let lod = grad_lod(tr, image, rdim, dx, dy)?;
        // (No gradient at all: a level below every clamp, not minus infinity.)
        let low = tr.f(-32.0);
        let lod = tr.glsl2(f, GLOp::NMax, lod, low)?;
        let up = e(tr.b.f_sub(f, None, c, lod))?;
        let z = tr.f(0.0);
        let up = tr.glsl2(f, GLOp::NMax, up, z)?;
        let k = tr.glsl1(f, GLOp::Exp2, up)?;
        for g in dx.iter_mut().chain(dy.iter_mut()) {
            *g = e(tr.b.f_mul(f, None, *g, k))?;
        }
    }
    let implicit_ok = tr.spec.stage == Stage::Fragment;
    let mut operands: Vec<Operand> = Vec::new();
    let mut mask = ImageOperands::NONE;
    let explicit;
    if let (Some((dx, dy)), false) = (&derivs, cube) {
        let (vty, dx, dy) = if rdim == ImageDim::D3 && gdims < 3 {
            // A 3D resource sampled by a 1D or 2D instruction (as its coordinates): the
            // gradients the image's three axes take, zero along the ones the instruction lacks.
            let z = tr.f(0.0);
            let pad = |g: &Vec<Word>| g.iter().copied().chain(std::iter::repeat(z)).take(3).collect::<Vec<_>>();
            (tr.t.v3f, pad(dx), pad(dy))
        } else if gdims == 1 {
            // 1D images are 2D on the host: zero y gradient.
            let z = tr.f(0.0);
            (tr.t.v2f, vec![dx[0], z], vec![dy[0], z])
        } else if gdims == 3 && !matches!(rdim, ImageDim::D3 | ImageDim::D3OrD2) {
            // A 2D image under a 3D instruction: the gradients of the axes it has.
            (tr.t.v2f, dx[..2].to_vec(), dy[..2].to_vec())
        } else {
            (if gdims == 2 { tr.t.v2f } else { tr.t.v3f }, dx.clone(), dy.clone())
        };
        let gx = e(tr.b.composite_construct(vty, None, dx))?;
        let gy = e(tr.b.composite_construct(vty, None, dy))?;
        mask |= ImageOperands::GRAD;
        operands.push(Operand::IdRef(gx));
        operands.push(Operand::IdRef(gy));
        explicit = true;
    } else if has_l || has_lz || !implicit_ok || (derivs.is_some() && cube) {
        let lod = if let Some((dx, dy)) = &derivs {
            // A cube's gradients are those of the place on its face, where SPIR-V's are of the
            // direction: the level they name, without their anisotropy.
            let lod = grad_lod(tr, image, rdim, dx, dy)?;
            match lod_or_clamp {
                Some(c) => {
                    let c = tr.to_f(c)?;
                    tr.glsl2(f, GLOp::NMax, lod, c)?
                }
                None => lod,
            }
        } else if has_l {
            let v = lod_or_clamp.unwrap();
            tr.to_f(v)?
        } else {
            tr.f(0.0)
        };
        mask |= ImageOperands::LOD;
        operands.push(Operand::IdRef(lod));
        explicit = true;
    } else {
        if let Some(bv) = bias {
            let bf = tr.to_f(bv)?;
            mask |= ImageOperands::BIAS;
            operands.insert(0, Operand::IdRef(bf));
        }
        explicit = false;
    }
    let mut coord = coord;
    if let (Some(ov), false) = (offset, gather) {
        if matches!(rdim, ImageDim::D2 | ImageDim::D2Array) {
            // Vulkan permits the Offset operand only on gathers: shift the
            // coordinates by offset / level size instead.
            let u = tr.t.u32;
            let z = tr.u(0);
            let six = tr.u(6);
            let k8 = tr.u(8);
            let x = e(tr.b.bit_field_s_extract(u, None, ov, z, six))?;
            let y = e(tr.b.bit_field_s_extract(u, None, ov, k8, six))?;
            let xi = tr.to_i(x)?;
            let yi = tr.to_i(y)?;
            let xf = e(tr.b.convert_s_to_f(f, None, xi))?;
            let yf = e(tr.b.convert_s_to_f(f, None, yi))?;
            let level = if has_l {
                let lv = tr.to_f(lod_or_clamp.unwrap())?;
                let r = tr.glsl1(f, GLOp::RoundEven, lv)?;
                e(tr.b.convert_f_to_s(tr.t.i32, None, r))?
            } else if !has_lz && implicit_ok && derivs.is_none() {
                let q = e(tr.b.image_query_lod(tr.t.v2f, None, simg, coord))?;
                let lv = e(tr.b.composite_extract(f, None, q, [0]))?;
                let r = tr.glsl1(f, GLOp::RoundEven, lv)?;
                e(tr.b.convert_f_to_s(tr.t.i32, None, r))?
            } else {
                tr.i(0)
            };
            let sty = if rdim == ImageDim::D2Array { tr.t.v3i } else { tr.t.v2i };
            let size = e(tr.b.image_query_size_lod(sty, None, image, level))?;
            let w = e(tr.b.composite_extract(tr.t.i32, None, size, [0]))?;
            let h = e(tr.b.composite_extract(tr.t.i32, None, size, [1]))?;
            let wf = e(tr.b.convert_s_to_f(f, None, w))?;
            let hf = e(tr.b.convert_s_to_f(f, None, h))?;
            let dx = e(tr.b.f_div(f, None, xf, wf))?;
            let dy = e(tr.b.f_div(f, None, yf, hf))?;
            let cx = e(tr.b.composite_extract(f, None, coord, [0]))?;
            let cy = e(tr.b.composite_extract(f, None, coord, [1]))?;
            let nx = e(tr.b.f_add(f, None, cx, dx))?;
            let ny = e(tr.b.f_add(f, None, cy, dy))?;
            let cty = if rdim == ImageDim::D2Array { tr.t.v3f } else { tr.t.v2f };
            coord = e(tr.b.composite_insert(cty, None, nx, coord, [0]))?;
            coord = e(tr.b.composite_insert(cty, None, ny, coord, [1]))?;
        } else {
            tr.warn(format!("{:#x}: sample offset on non-2D image ignored", ins.pc));
        }
    }
    if let (Some(ov), true) = (offset, gather) {
        if matches!(rdim, ImageDim::D2 | ImageDim::D2Array) {
            let u = tr.t.u32;
            let z = tr.u(0);
            let six = tr.u(6);
            let k8 = tr.u(8);
            let x = e(tr.b.bit_field_s_extract(u, None, ov, z, six))?;
            let y = e(tr.b.bit_field_s_extract(u, None, ov, k8, six))?;
            let xi = tr.to_i(x)?;
            let yi = tr.to_i(y)?;
            let off = e(tr.b.composite_construct(tr.t.v2i, None, [xi, yi]))?;
            mask |= ImageOperands::OFFSET;
            operands.push(Operand::IdRef(off));
        } else {
            tr.warn(format!("{:#x}: sample offset on non-2D image ignored", ins.pc));
        }
    }
    if has_cl && !has_l && derivs.is_none() {
        tr.warn(format!("{:#x}: min-lod clamp ignored", ins.pc));
    }
    let m = if mask == ImageOperands::NONE { None } else { Some(mask) };
    let d3 = matches!(rdim, ImageDim::D3 | ImageDim::D3OrD2);
    let res = if (gather || has_c) && (d3 || ms_host) || has_c && res_ty != tr.t.v4f {
        // (SPIR-V gathers from 2D and cube images only, and compares on neither 3D nor integer
        // ones; GTA VI's cs 4ee0a5ddfd2fdbe2 gathers 2D where some dispatches bind a 3D texture.
        // The module was refused, and RADV crashed.)
        tr.warn(format!("{:#x}: {name} on a 3D or integer image ({rdim:?}) reads 0", ins.pc));
        tr.b.constant_null(res_ty)
    } else if let (true, Some(zc)) = (manual_cmp, zcmp) {
        let zf = tr.to_f(zc)?;
        // A gather's offset operand (samples had theirs folded into coord).
        let goff = if gather && mask.contains(ImageOperands::OFFSET) { operands.last().cloned() } else { None };
        let arrayed = matches!(rdim, ImageDim::D1Array | ImageDim::D2Array);
        let level = if gather && has_l { gather_level(tr, ins, image, simg, coord, arrayed, operands[0].unwrap_id_ref(), offset, res_ty, GatherOf::Texel(0))? } else { None };
        compare_texels(tr, ins, image, simg, coord, zf, arrayed, gather, goff, level)?
    } else if let Some(g) = level_gather(tr, ins, gather && has_l, rdim, image, simg, coord, &operands, offset, zcmp, res_ty)? {
        g
    } else if gather {
        let comp = tr.u(match ins.mimg_dmask() {
            2 => 1,
            4 => 2,
            8 => 3,
            _ => 0,
        });
        // (Vulkan's gather has no level operand: it reads level 0, as `_lz` does; `_l` above.)
        if has_l {
            tr.warn(format!("{:#x}: gather level on a {rdim:?} image ignored", ins.pc));
        }
        let (m, operands) = if explicit {
            let keep: Vec<Operand> = if mask.contains(ImageOperands::OFFSET) { vec![operands.last().unwrap().clone()] } else { vec![] };
            (if keep.is_empty() { None } else { Some(ImageOperands::OFFSET) }, keep)
        } else {
            (m, operands)
        };
        if let Some(zc) = zcmp {
            let zf = tr.to_f(zc)?;
            e(tr.b.image_dref_gather(res_ty, None, simg, coord, zf, m, operands))?
        } else {
            e(tr.b.image_gather(res_ty, None, simg, coord, comp, m, operands))?
        }
    } else if let Some(zc) = zcmp {
        let zf = tr.to_f(zc)?;
        let r = if explicit { e(tr.b.image_sample_dref_explicit_lod(f, None, simg, coord, zf, mask, operands))? } else { e(tr.b.image_sample_dref_implicit_lod(f, None, simg, coord, zf, m, operands))? };
        let z = tr.f(0.0);
        let one = tr.f(1.0);
        e(tr.b.composite_construct(tr.t.v4f, None, [r, z, z, one]))?
    } else if matches!(rdim, ImageDim::D2Msaa | ImageDim::D2MsaaArray) {
        // A sample of a multisampled resource (learned specs of four programs,
        // e.g. cs 0xffafd65f8762677f): SPIR-V samples none, so sample 0 of
        // the texel the coordinates fall in is fetched.
        ms_fetch(tr, image, coord, rdim == ImageDim::D2MsaaArray, res_ty, ms_host, texels)?
    } else if explicit {
        e(tr.b.image_sample_explicit_lod(res_ty, None, simg, coord, mask, operands))?
    } else {
        e(tr.b.image_sample_implicit_lod(res_ty, None, simg, coord, m, operands))?
    };
    // After the sample (its sampled image is consumed in this block; the
    // statistics open blocks of their own).
    if tr.lod_stats_var.is_some() && !gather && !has_c && !ms_host {
        let how = match (&derivs, cube) {
            (Some((dx, dy)), _) => LodHow::Grad(dx.clone(), dy.clone()),
            _ if has_l => LodHow::Explicit(lod_or_clamp.unwrap()),
            _ if explicit => LodHow::Base,
            _ => LodHow::Implicit(bias),
        };
        record_lod(tr, ins, image, simg, coord, rdim, how)?;
    }
    write_result(tr, res)
}

/// What [`gather_level`] returns of each texel: a component, or its comparison with a reference
/// by the (comparison) sampler.
pub(super) enum GatherOf {
    Texel(u32),
    Compare(Word),
}

/// [`gather_level`] for the gathers of `sample` that name a level and whose image is 2D.
#[allow(clippy::too_many_arguments)]
pub(super) fn level_gather(tr: &mut T, ins: &Inst, wanted: bool, rdim: ImageDim, image: Word, simg: Word, coord: Word, operands: &[Operand], offset: Option<Word>, zcmp: Option<Word>, res_ty: Word) -> R<Option<Word>> {
    if !wanted || !matches!(rdim, ImageDim::D1 | ImageDim::D1Array | ImageDim::D2 | ImageDim::D2Array) {
        return Ok(None);
    }
    let of = match zcmp {
        Some(z) => GatherOf::Compare(tr.to_f(z)?),
        None => GatherOf::Texel(match ins.mimg_dmask() {
            2 => 1,
            4 => 2,
            8 => 3,
            _ => 0,
        }),
    };
    let arrayed = matches!(rdim, ImageDim::D1Array | ImageDim::D2Array);
    gather_level(tr, ins, image, simg, coord, arrayed, operands[0].unwrap_id_ref(), offset, res_ty, of)
}

/// `image_gather4_l`: the 2x2 footprint at a level the program computes. Neither Vulkan's gather
/// nor Metal's takes a level (they read level 0; VK_AMD_texture_gather_bias_lod does, where a
/// driver has it), so the four texels are sampled one by one at their centres, where every filter
/// returns the texel itself and the sampler's wrap modes and border apply as in a gather. Occlusion
/// tests against a depth pyramid read it so: from level 0 they would see a few scattered texels of
/// an object's rectangle and cull what is visible.
#[allow(clippy::too_many_arguments)]
pub(super) fn gather_level(tr: &mut T, ins: &Inst, image: Word, simg: Word, coord: Word, arrayed: bool, lod: Word, offset: Option<Word>, res_ty: Word, of: GatherOf) -> R<Option<Word>> {
    let (f, u, i) = (tr.t.f32, tr.t.u32, tr.t.i32);
    // The nearest level, within the sampler's MIN_LOD / MAX_LOD (word1, 4.8 fixed point) and the
    // view's levels.
    let w1 = tr.sreg(ins.mimg_ssamp() as u32 + 1)?;
    let (k0, k12) = (tr.u(0), tr.u(12));
    let scale = tr.f(1.0 / 256.0);
    let mut lim = [0; 2];
    for (l, at) in lim.iter_mut().zip([k0, k12]) {
        let v = e(tr.b.bit_field_u_extract(u, None, w1, at, k12))?;
        let v = e(tr.b.convert_u_to_f(f, None, v))?;
        *l = e(tr.b.f_mul(f, None, v, scale))?;
    }
    let lv = tr.glsl2(f, GLOp::NMax, lod, lim[0])?;
    let lv = tr.glsl2(f, GLOp::NMin, lv, lim[1])?;
    let half = tr.f(0.5);
    let lv = e(tr.b.f_add(f, None, lv, half))?;
    let lv = tr.glsl1(f, GLOp::Floor, lv)?;
    let n = e(tr.b.image_query_levels(i, None, image))?;
    let one_i = tr.i(1);
    let last = e(tr.b.i_sub(i, None, n, one_i))?;
    let last = e(tr.b.convert_s_to_f(f, None, last))?;
    let lv = tr.glsl2(f, GLOp::NMin, lv, last)?;
    let li = e(tr.b.convert_f_to_s(i, None, lv))?;
    let size = e(tr.b.image_query_size_lod(if arrayed { tr.t.v3i } else { tr.t.v2i }, None, image, li))?;
    // The first texel: coordinates have 8 fraction bits, rounded to nearest.
    let round = tr.f(-0.5 + 1.0 / 512.0);
    let mut at = [[0; 2]; 2];
    for (k, a) in at.iter_mut().enumerate() {
        let s = e(tr.b.composite_extract(i, None, size, [k as u32]))?;
        let s = e(tr.b.convert_s_to_f(f, None, s))?;
        let x = e(tr.b.composite_extract(f, None, coord, [k as u32]))?;
        let x = e(tr.b.f_mul(f, None, x, s))?;
        let x = e(tr.b.f_add(f, None, x, round))?;
        let mut x = tr.glsl1(f, GLOp::Floor, x)?;
        if let Some(o) = offset {
            let (p, six) = (tr.u(8 * k as u32), tr.u(6));
            let d = e(tr.b.bit_field_s_extract(u, None, o, p, six))?;
            let d = tr.to_i(d)?;
            let d = e(tr.b.convert_s_to_f(f, None, d))?;
            x = e(tr.b.f_add(f, None, x, d))?;
        }
        for (j, c) in a.iter_mut().enumerate() {
            let mid = tr.f(0.5 + j as f32);
            let v = e(tr.b.f_add(f, None, x, mid))?;
            *c = e(tr.b.f_div(f, None, v, s))?;
        }
    }
    let layer = if arrayed { Some(e(tr.b.composite_extract(f, None, coord, [2]))?) } else { None };
    let mut out = [0; 4];
    // (A gather's order: (i0, j1), (i1, j1), (i1, j0), (i0, j0).)
    for (o, (x, y)) in out.iter_mut().zip([(0, 1), (1, 1), (1, 0), (0, 0)]) {
        let c = match layer {
            Some(l) => e(tr.b.composite_construct(tr.t.v3f, None, [at[0][x], at[1][y], l]))?,
            None => e(tr.b.composite_construct(tr.t.v2f, None, [at[0][x], at[1][y]]))?,
        };
        *o = match of {
            GatherOf::Texel(comp) => {
                let t = e(tr.b.image_sample_explicit_lod(res_ty, None, simg, c, ImageOperands::LOD, [Operand::IdRef(lv)]))?;
                let ty = if res_ty == tr.t.v4f { f } else if res_ty == tr.t.v4u { u } else { i };
                e(tr.b.composite_extract(ty, None, t, [comp]))?
            }
            GatherOf::Compare(z) => e(tr.b.image_sample_dref_explicit_lod(f, None, simg, c, z, ImageOperands::LOD, [Operand::IdRef(lv)]))?,
        };
    }
    Ok(Some(e(tr.b.composite_construct(res_ty, None, out))?))
}

/// Depth-comparison sampling of a color image (emulated: Vulkan defines
/// comparison only for depth formats): gathers the 2x2 footprint with a plain
/// sampler, compares each texel with the reference by the S# DEPTH_COMPARE_FUNC
/// (word0[14:12], `ref func texel` as the hardware and Vulkan define it) and,
/// for samples, filters the four results bilinearly (LINEAR mag filter,
/// word2[20]; PCF as the hardware does) or takes the nearest one. Gathers
/// return the four comparisons. The result is (r, 0, 0, 1) for samples. A fixed-point image
/// (T# FORMAT 1 = 8_UNORM, 7 = 16_UNORM, word1[28:20]) has its reference clamped to 0..1 first,
/// NaN to 0, as the hardware does for fixed-point depth (and Vulkan for UNORM depth): an empty
/// shadow texel holds 1.0, which a reference past 1 would otherwise pass as GREATER.
#[allow(clippy::too_many_arguments)]
pub(super) fn compare_texels(tr: &mut T, ins: &Inst, image: Word, simg: Word, coord: Word, zref: Word, arrayed: bool, gather: bool, goff: Option<Operand>, texels: Option<Word>) -> R<Word> {
    let f = tr.t.f32;
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let comp0 = tr.u(0);
    let (gm, gops) = match goff {
        Some(o) => (Some(ImageOperands::OFFSET), vec![o]),
        None => (None, vec![]),
    };
    // (`texels`: those of a gather at a level, `gather_level`.)
    let g = match texels {
        Some(g) => g,
        None => e(tr.b.image_gather(tr.t.v4f, None, simg, coord, comp0, gm, gops))?,
    };
    let sb = ins.mimg_ssamp() as u32;
    let w0 = tr.sreg(sb)?;
    let w2 = tr.sreg(sb + 2)?;
    let zref = {
        let t1 = tr.sreg(ins.mimg_srsrc() as u32 + 1)?;
        let (k20, kmask) = (tr.u(20), tr.u(0x1ff));
        let fmt = e(tr.b.shift_right_logical(u, None, t1, k20))?;
        let fmt = e(tr.b.bitwise_and(u, None, fmt, kmask))?;
        let (k1, k7) = (tr.u(1), tr.u(7));
        let is8 = e(tr.b.i_equal(bt, None, fmt, k1))?;
        let is16 = e(tr.b.i_equal(bt, None, fmt, k7))?;
        let fixed = e(tr.b.logical_or(bt, None, is8, is16))?;
        let (lo, hi) = (tr.f(0.0), tr.f(1.0));
        let clamped = tr.glsl3(f, GLOp::NClamp, zref, lo, hi)?;
        e(tr.b.select(f, None, fixed, clamped, zref))?
    };
    let k12 = tr.u(12);
    let k7 = tr.u(7);
    let func = e(tr.b.shift_right_logical(u, None, w0, k12))?;
    let func = e(tr.b.bitwise_and(u, None, func, k7))?;
    let one = tr.f(1.0);
    let zero = tr.f(0.0);
    let t_true = tr.b.constant_true(bt);
    let t_false = tr.b.constant_false(bt);
    let mut c = [0; 4];
    for (k, ck) in c.iter_mut().enumerate() {
        let t = e(tr.b.composite_extract(f, None, g, [k as u32]))?;
        let lt = e(tr.b.f_ord_less_than(bt, None, zref, t))?;
        let eq = e(tr.b.f_ord_equal(bt, None, zref, t))?;
        let gt = e(tr.b.f_ord_greater_than(bt, None, zref, t))?;
        let le = e(tr.b.logical_or(bt, None, lt, eq))?;
        let ge = e(tr.b.logical_or(bt, None, gt, eq))?;
        let ne = e(tr.b.f_unord_not_equal(bt, None, zref, t))?;
        let mut r = t_false;
        for (v, cond) in [(1u32, lt), (2, eq), (3, le), (4, gt), (5, ne), (6, ge), (7, t_true)] {
            let kv = tr.u(v);
            let is = e(tr.b.i_equal(bt, None, func, kv))?;
            r = e(tr.b.select(bt, None, is, cond, r))?;
        }
        *ck = e(tr.b.select(f, None, r, one, zero))?;
    }
    if gather {
        return Ok(e(tr.b.composite_construct(tr.t.v4f, None, c))?);
    }
    // Weights of the footprint: gather order x = (i0,j1), y = (i1,j1),
    // z = (i1,j0), w = (i0,j0).
    let lod0 = tr.i(0);
    let szty = if arrayed { tr.t.v3i } else { tr.t.v2i };
    let size = e(tr.b.image_query_size_lod(szty, None, image, lod0))?;
    let half = tr.f(0.5);
    let mut fr = [0; 2];
    for (k, fk) in fr.iter_mut().enumerate() {
        let n = e(tr.b.composite_extract(tr.t.i32, None, size, [k as u32]))?;
        let nf = e(tr.b.convert_s_to_f(f, None, n))?;
        let x = e(tr.b.composite_extract(f, None, coord, [k as u32]))?;
        let tx = e(tr.b.f_mul(f, None, x, nf))?;
        let tx = e(tr.b.f_sub(f, None, tx, half))?;
        *fk = tr.glsl1(f, GLOp::Fract, tx)?;
    }
    let bottom = tr.glsl3(f, GLOp::FMix, c[3], c[2], fr[0])?;
    let top = tr.glsl3(f, GLOp::FMix, c[0], c[1], fr[0])?;
    let bil = tr.glsl3(f, GLOp::FMix, bottom, top, fr[1])?;
    let ihi = e(tr.b.f_ord_greater_than_equal(bt, None, fr[0], half))?;
    let jhi = e(tr.b.f_ord_greater_than_equal(bt, None, fr[1], half))?;
    let nb = e(tr.b.select(f, None, ihi, c[2], c[3]))?;
    let nt = e(tr.b.select(f, None, ihi, c[1], c[0]))?;
    let near = e(tr.b.select(f, None, jhi, nt, nb))?;
    let k20 = tr.u(20);
    let k1 = tr.u(1);
    let mag = e(tr.b.shift_right_logical(u, None, w2, k20))?;
    let mag = e(tr.b.bitwise_and(u, None, mag, k1))?;
    let k0 = tr.u(0);
    let lin = e(tr.b.i_not_equal(bt, None, mag, k0))?;
    let r = e(tr.b.select(f, None, lin, bil, near))?;
    let z = tr.f(0.0);
    let one = tr.f(1.0);
    Ok(e(tr.b.composite_construct(tr.t.v4f, None, [r, z, z, one]))?)
}

// ---------------------------------------------------------------------------
// Exports
