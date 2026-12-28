//! Image instructions (MIMG) other than sampling.

use super::*;

/// Coordinate count of an instruction DIM (MIMG dim field).
pub(crate) fn inst_dim(d: u32) -> ImageDim {
    match d {
        0 => ImageDim::D1,
        1 => ImageDim::D2,
        2 => ImageDim::D3,
        3 => ImageDim::Cube,
        4 => ImageDim::D1Array,
        5 => ImageDim::D2Array,
        6 => ImageDim::D2Msaa,
        _ => ImageDim::D2MsaaArray,
    }
}

pub(super) fn coord_count(dim: ImageDim) -> u32 {
    match dim {
        ImageDim::D1 => 1,
        ImageDim::D2 | ImageDim::D1Array => 2,
        ImageDim::D3 | ImageDim::D3OrD2 | ImageDim::Cube | ImageDim::D2Array | ImageDim::D2Msaa | ImageDim::CubeArray => 3,
        ImageDim::D2MsaaArray => 4,
    }
}

pub(super) fn is_array(dim: ImageDim) -> bool {
    matches!(dim, ImageDim::D1Array | ImageDim::D2Array | ImageDim::D2MsaaArray | ImageDim::CubeArray)
}

/// Address VGPR `k` of an image instruction (NSA or contiguous).
pub(in crate::translate) fn addr_vgpr(ins: &Inst, k: u32) -> u32 {
    let nsa = bits(ins.w0, 1, 2);
    if nsa == 0 || k == 0 { bits(ins.w1, 0, 8) + if nsa == 0 { k } else { 0 } } else { ins.nsa[(k - 1) as usize] as u32 }
}

pub(super) struct Addr<'i> {
    pub(super) ins: &'i Inst,
    pub(super) next: u32,
}

impl Addr<'_> {
    pub(super) fn take(&mut self, tr: &mut T) -> R<Word> {
        let r = addr_vgpr(self.ins, self.next);
        self.next += 1;
        tr.vreg(r)
    }

    /// The next integer address component of an A16 instruction: 16-bit
    /// values packed two per address VGPR (low half first), zero-extended.
    pub(super) fn take_u16(&mut self, tr: &mut T) -> R<Word> {
        let u = tr.t.u32;
        let r = addr_vgpr(self.ins, self.next / 2);
        let hi = self.next % 2 == 1;
        self.next += 1;
        let v = tr.vreg(r)?;
        if hi {
            let k16 = tr.u(16);
            e(tr.b.shift_right_logical(u, None, v, k16))
        } else {
            let m = tr.u(0xFFFF);
            e(tr.b.bitwise_and(u, None, v, m))
        }
    }

    /// The next integer address component (A16 or 32-bit).
    pub(super) fn take_int(&mut self, tr: &mut T, a16: bool) -> R<Word> {
        if a16 { self.take_u16(tr) } else { self.take(tr) }
    }
}

/// D16 store data: component `k` (of the enabled ones) is the 16-bit half
/// `k % 2` of data VGPR `vd + k / 2`, converted for the image class (f16 to
/// f32, zero- or sign-extended integers).
pub(super) fn d16_component(tr: &mut T, vd: u32, k: u32, class: NumClass) -> R<Word> {
    let u = tr.t.u32;
    let raw = tr.store_vreg(vd + k / 2)?;
    let hi = k % 2 == 1;
    Ok(match class {
        NumClass::Float => crate::translate::alu::half_to_f(tr, raw, hi)?,
        NumClass::Uint => {
            if hi {
                let k16 = tr.u(16);
                e(tr.b.shift_right_logical(u, None, raw, k16))?
            } else {
                let m = tr.u(0xFFFF);
                e(tr.b.bitwise_and(u, None, raw, m))?
            }
        }
        NumClass::Sint => {
            let i = tr.to_i(raw)?;
            let off = tr.u(if hi { 16 } else { 0 });
            let w16 = tr.u(16);
            e(tr.b.bit_field_s_extract(tr.t.i32, None, i, off, w16))?
        }
    })
}

/// Integer coordinates (instruction layout) adapted to the host image type:
/// 1D images are 2D on the host (y = 0); array layers are dropped or added.
pub(super) fn int_coord(tr: &mut T, idim: ImageDim, rdim: ImageDim, cs: Vec<Word>) -> R<Word> {
    let mut xy: Vec<Word> = Vec::new();
    let n_space = match idim {
        ImageDim::D1 | ImageDim::D1Array => 1,
        ImageDim::D3 | ImageDim::Cube => 3,
        _ => 2,
    };
    for c in cs.iter().take(n_space) {
        xy.push(*c);
    }
    let layer = if idim == ImageDim::Cube && rdim == ImageDim::D2Array {
        // gfx10 integer cube addressing already supplies face_id = slice * 6 + face.
        cs.get(2).copied()
    } else if is_array(idim) { cs.get(n_space).copied() } else { None };
    if matches!(rdim, ImageDim::D1 | ImageDim::D1Array | ImageDim::D2 | ImageDim::D2Array | ImageDim::D2Msaa | ImageDim::D2MsaaArray) {
        while xy.len() < 2 {
            xy.push(tr.i(0));
        }
        xy.truncate(2);
    }
    // A 3D resource addressed by a 1D or 2D instruction (a 2D-array one in a
    // learned spec of cs 0xe890e8e2b31bf06f): its slice is the depth, else 0.
    if rdim == ImageDim::D3 && xy.len() < 3 {
        if let Some(l) = layer.filter(|_| xy.len() == 2) {
            xy.push(l);
        }
        while xy.len() < 3 {
            xy.push(tr.i(0));
        }
    }
    if matches!(rdim, ImageDim::Cube | ImageDim::CubeArray) {
        // A cube written (or read as storage) takes (x, y, face) whatever addresses it, a cube
        // array's face counting through its cubes: the instruction's face or layer, else the
        // first. (GTA VI stores with 2D coordinates to a cube: with two of them the module was
        // invalid and RADV's compiler crashed.)
        let face = if idim == ImageDim::Cube { xy.get(2).copied() } else { layer };
        xy.truncate(2);
        while xy.len() < 2 {
            xy.push(tr.i(0));
        }
        let face = match face {
            Some(l) => l,
            None => tr.i(0),
        };
        xy.push(face);
    } else if is_array(rdim) {
        let l = match layer {
            Some(l) => l,
            None => tr.i(0),
        };
        xy.push(l);
    }
    let cty = match xy.len() {
        1 => tr.t.i32,
        2 => tr.t.v2i,
        3 => tr.t.v3i,
        _ => tr.t.v4i,
    };
    if xy.len() == 1 { Ok(xy[0]) } else { e(tr.b.composite_construct(cty, None, xy)) }
}

/// The sample an access to a multisampled host image names (`Spec::ms_real`): the fragment
/// coordinate of a multisampled instruction (dims 6 and 7: after x, y and the layer), sample 0
/// for any other instruction on such a resource. None: the host image is single-sampled
/// (no `ms_real`, a non-multisampled resource, or an image from the run-time heap, which stays
/// a single-sampled declaration).
pub(super) fn ms_sample(tr: &mut T, idim: ImageDim, ms_host: bool, cs: &[Word]) -> Option<Word> {
    if !ms_host {
        return None;
    }
    Some(match idim {
        ImageDim::D2Msaa => cs.get(2).copied().unwrap_or_else(|| tr.i(0)),
        ImageDim::D2MsaaArray => cs.get(3).copied().unwrap_or_else(|| tr.i(0)),
        _ => tr.i(0),
    })
}

/// Image operands naming a sample (`ms_sample`), or none.
fn sample_ops(s: Option<Word>) -> (Option<ImageOperands>, Vec<Operand>) {
    match s {
        Some(s) => (Some(ImageOperands::SAMPLE), vec![Operand::IdRef(s)]),
        None => (None, Vec::new()),
    }
}

/// Sample 0 of a multisampled image at the texel normalized coordinates
/// (u, v[, layer]) fall in (clamped to the image), for sampling
/// instructions on multisampled resources. `real`: a multisampled host image
/// (`Spec::ms_real`), else a single-sampled one whose level 0 stands for sample 0;
/// `texels`: the coordinates are in texels already.
pub(super) fn ms_fetch(tr: &mut T, image: Word, coord: Word, arrayed: bool, res_ty: Word, real: bool, texels: bool) -> R<Word> {
    let (f, i) = (tr.t.f32, tr.t.i32);
    let sty = if arrayed { tr.t.v3i } else { tr.t.v2i };
    let (zero, one) = (tr.i(0), tr.i(1));
    let size = if real { e(tr.b.image_query_size(sty, None, image))? } else { e(tr.b.image_query_size_lod(sty, None, image, zero))? };
    let mut parts = Vec::new();
    for k in 0..2 {
        let n = e(tr.b.composite_extract(i, None, size, [k]))?;
        let nf = e(tr.b.convert_s_to_f(f, None, n))?;
        let c = e(tr.b.composite_extract(f, None, coord, [k]))?;
        let s = if texels && real { c } else { e(tr.b.f_mul(f, None, c, nf))? };
        let fl = tr.glsl1(f, GLOp::Floor, s)?;
        let v = e(tr.b.convert_f_to_s(i, None, fl))?;
        let hi = e(tr.b.i_sub(i, None, n, one))?;
        parts.push(tr.glsl3(i, GLOp::SClamp, v, zero, hi)?);
    }
    if arrayed {
        let c = e(tr.b.composite_extract(f, None, coord, [2]))?;
        let r = tr.glsl1(f, GLOp::RoundEven, c)?;
        parts.push(e(tr.b.convert_f_to_s(i, None, r))?);
    }
    let ic = e(tr.b.composite_construct(sty, None, parts))?;
    let op = if real { ImageOperands::SAMPLE } else { ImageOperands::LOD };
    e(tr.b.image_fetch(res_ty, None, image, ic, Some(op), [Operand::IdRef(zero)]))
}

/// Cube coordinates (s+1.5, t+1.5, face) -> direction vector.
pub(super) fn cube_dir(tr: &mut T, s: Word, t: Word, face: Word) -> R<Word> {
    let f = tr.t.f32;
    let bt = tr.t.bool_;
    let k15 = tr.f(1.5);
    let two = tr.f(2.0);
    let sc0 = e(tr.b.f_sub(f, None, s, k15))?;
    let tc0 = e(tr.b.f_sub(f, None, t, k15))?;
    let sc = e(tr.b.f_mul(f, None, sc0, two))?;
    let tc = e(tr.b.f_mul(f, None, tc0, two))?;
    let one = tr.f(1.0);
    let m1 = tr.f(-1.0);
    let nsc = e(tr.b.f_negate(f, None, sc))?;
    let ntc = e(tr.b.f_negate(f, None, tc))?;
    let fr = tr.glsl1(f, GLOp::RoundEven, face)?;
    // face: 0 +X, 1 -X, 2 +Y, 3 -Y, 4 +Z, 5 -Z
    let faces = [[one, ntc, nsc], [m1, ntc, sc], [sc, one, tc], [sc, m1, ntc], [sc, ntc, one], [nsc, ntc, m1]];
    let mut out = Vec::new();
    for c in 0..3 {
        let mut v = faces[5][c];
        for k in (0..5).rev() {
            let kf = tr.f(k as f32);
            let is = e(tr.b.f_ord_equal(bt, None, fr, kf))?;
            v = e(tr.b.select(f, None, is, faces[k][c], v))?;
        }
        out.push(v);
    }
    e(tr.b.composite_construct(tr.t.v3f, None, out))
}

pub fn image(tr: &mut T, ins: &Inst) -> R<()> {
    if let Some(&(ri, _)) = tr.plan.inst_res.get(&ins.pc) {
        if tr.resident_images.contains(&ri) {
            // A global table can mix float, unsigned and signed T#s. Arithmetic on the
            // result cannot reliably identify its class (raw loads may just be copied).
            // Select the typed heap from the actual descriptor, independently of the
            // class guessed when this program was discovered.
            let main = tr.images[&ri];
            let hc = tr.runtime_images[&ri];
            let w1 = tr.sreg(ins.mimg_srsrc() as u32 + 1)?;
            let shift = tr.u(20);
            let fmt = e(tr.b.shift_right_logical(tr.t.u32, None, w1, shift))?;
            let mask = tr.u(511);
            let fmt = e(tr.b.bitwise_and(tr.t.u32, None, fmt, mask))?;
            let masks = match tr.resident_format_masks {
                Some(masks) => masks,
                None => {
                    let masks = crate::translate::resident_format_mask_vars(&mut tr.b);
                    tr.resident_format_masks = Some(masks);
                    masks
                }
            };
            let conditions = crate::translate::resident_format_conditions(&mut tr.b, masks, fmt)?;
            let integer = e(tr.b.logical_or(tr.t.bool_, None, conditions[0], conditions[1]))?;
            let float = e(tr.b.logical_not(tr.t.bool_, None, integer))?;
            for (class, cond) in [(NumClass::Float, float), (NumClass::Uint, conditions[0]), (NumClass::Sint, conditions[1])] {
                tr.images.insert(ri, tr.resident_variants[&(ri, class)]);
                tr.runtime_images.insert(ri, crate::translate::runtime_heap_class(main.dim, class));
                let result = tr.guarded(cond, &mut |tr| image_inner(tr, ins));
                tr.images.insert(ri, main);
                tr.runtime_images.insert(ri, hc);
                result?;
            }
            return Ok(());
        }
    }
    image_inner(tr, ins)
}

fn image_inner(tr: &mut T, ins: &Inst) -> R<()> {
    if ins.name().is_some_and(|n| n.starts_with("image_bvh")) {
        return crate::translate::bvh::intersect(tr, ins);
    }
    // An `ImageDim::D3OrD2` resource: the 3D variable when the T#'s TYPE
    // (word 3 bits 28-31) is 3D (10), else its 2D one.
    if let Some(&(ri, _)) = tr.plan.inst_res.get(&ins.pc) {
        if let Some(alt) = tr.image_alts.get(&ri).copied() {
            let main = tr.images[&ri];
            let (u, bt) = (tr.t.u32, tr.t.bool_);
            let w3 = tr.sreg(ins.mimg_srsrc() as u32 + 3)?;
            let k28 = tr.u(28);
            let ty = e(tr.b.shift_right_logical(u, None, w3, k28))?;
            let k10 = tr.u(10);
            let is3d = e(tr.b.i_equal(bt, None, ty, k10))?;
            let (merge, then_b, else_b) = (tr.b.id(), tr.b.id(), tr.b.id());
            ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
            ok(tr.b.branch_conditional(is3d, then_b, else_b, []))?;
            e(tr.b.begin_block(Some(then_b)))?;
            image_with(tr, ins)?;
            ok(tr.b.branch(merge))?;
            e(tr.b.begin_block(Some(else_b)))?;
            tr.images.insert(ri, alt);
            let r = image_with(tr, ins);
            tr.images.insert(ri, main);
            r?;
            ok(tr.b.branch(merge))?;
            e(tr.b.begin_block(Some(merge)))?;
            return Ok(());
        }
    }
    image_with(tr, ins)
}

/// An image instruction on the variable `tr.images` holds for its resource.
pub(super) fn image_with(tr: &mut T, ins: &Inst) -> R<()> {
    let name = ins.name().unwrap_or("");
    let u = tr.t.u32;
    let f = tr.t.f32;
    let Some(&(ri, si)) = tr.plan.inst_res.get(&ins.pc) else { return Err(format!("{:#x}: image op without resource", ins.pc)) };
    let (var, img_ty, rdim, class, storage, depth, mips) = {
        let ir = &tr.images[&ri];
        (ir.var, ir.img_ty, ir.dim, ir.class, ir.storage, ir.depth, ir.mips)
    };
    if matches!(name, "image_load" | "image_load_mip") && matches!(rdim, ImageDim::Cube | ImageDim::CubeArray) && tr.runtime_images.contains_key(&ri) {
        // (The heap holds no 2D-array aliases of cubes.)
        tr.warn(format!("{:#x}: unsupported {name} of a cube through a run-time image (reads nothing)", ins.pc));
        return Ok(());
    }
    if matches!(name, "image_load" | "image_load_mip") && matches!(rdim, ImageDim::Cube | ImageDim::CubeArray) {
        // OpImageFetch cannot take Dim Cube, even for float results. Keep the cube variable
        // for sampling, and read exactly the same texels through a 2D-array alias. No filtering,
        // float conversion of data or change to LOD, swizzle, class or base array/mip range.
        if storage {
            return Err(format!("{:#x}: cube texel load through a storage image is unsupported", ins.pc));
        }
        // (A table of cubes: a table of the same entries as 2D arrays, indexed as the table is.)
        let table = tr.image_tables.contains_key(&ri);
        let main = tr.images[&ri];
        let faces = match tr.cube_faces.get(&ri).copied() {
            Some(v) => v,
            None => {
                let sampled = match class { NumClass::Float => tr.t.f32, NumClass::Sint => tr.t.i32, NumClass::Uint => tr.t.u32 };
                let ty = tr.b.type_image(sampled, spirv::Dim::Dim2D, 0, 1, 0, 1, spirv::ImageFormat::Unknown, None);
                let held = if table {
                    let n = tr.u(crate::translate::table_len(&tr.plan, ri, tr.spec.learn));
                    tr.b.type_array(ty, n)
                } else {
                    ty
                };
                let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, held);
                let v = tr.global_var(pt, StorageClass::UniformConstant);
                let b = tr.alloc_binding(if table { crate::translate::BindingKind::CubeFacesArray(ri) } else { crate::translate::BindingKind::CubeFaces(ri) });
                tr.decorate_binding(v, b);
                let faces = crate::translate::ImageRes { var: v, img_ty: ty, dim: ImageDim::D2Array, class, storage: false, depth, mips: false };
                tr.cube_faces.insert(ri, faces);
                faces
            }
        };
        tr.images.insert(ri, faces);
        let result = image_with(tr, ins);
        tr.images.insert(ri, main);
        return result;
    }
    // 16-bit addresses (A16) and data (D16): loads, stores, samples and gathers.
    let (a16, d16) = (ins.mimg_a16(), ins.mimg_d16());
    let packed_ok = matches!(name, "image_load" | "image_load_mip" | "image_store" | "image_store_mip" | "image_get_lod") || name.starts_with("image_sample") || name.starts_with("image_gather4");
    if (a16 || d16) && !packed_ok {
        tr.warn(format!("{:#x}: {name} with a16/d16 unsupported", ins.pc));
        return Ok(());
    }
    let idim = inst_dim(ins.mimg_dim());
    if ins.mimg_tfe_lwe() != 0 {
        tr.warn(format!("{:#x}: {name} with tfe/lwe {} (residency status not written)", ins.pc, ins.mimg_tfe_lwe()));
    }
    let vd = ins.vdst() as u32;
    let dmask = ins.mimg_dmask();
    let res_ty = match class {
        NumClass::Float => tr.t.v4f,
        NumClass::Sint => tr.t.v4i,
        NumClass::Uint => tr.t.v4u,
    };
    let comp_ty = match class {
        NumClass::Float => f,
        NumClass::Sint => tr.t.i32,
        NumClass::Uint => u,
    };
    let table = tr.image_tables.get(&ri).copied();
    // Whether a written table binds the entry the instruction names.
    let mut listed = None;
    let runtime = tr.runtime_images.get(&ri).copied();
    // (A table's entries are multisampled images too, `ResKind::ImageTable`; the heap stays single-sampled.)
    let ms_host = tr.spec.ms_real && matches!(rdim, ImageDim::D2Msaa | ImageDim::D2MsaaArray) && runtime.is_none();
    let image = match table {
        // A T# only known when the program runs: the heap view its words name (`runtime_slot`).
        _ if runtime.is_some() => {
            let idx = runtime_slot(tr, ins, ins.mimg_srsrc() as u32, (ins.w0 >> 15) & 1 != 0, runtime.unwrap_or(0))?;
            let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
            let p = e(tr.b.access_chain(pt, None, var, [idx]))?;
            tr.b.decorate(p, Decoration::NonUniform, []);
            let img = e(tr.b.load(img_ty, None, p, None, []))?;
            tr.b.decorate(img, Decoration::NonUniform, []);
            img
        }
        Some(pc) => {
            // The T# came from a table at a run-time offset: index the array
            // of its entries (32 bytes each), per invocation.
            let idx = table_index(tr, ins, ri, pc)?;
            note_missed(tr, ins, ri, pc, idx)?;
            if storage {
                listed = Some(table_listed(tr, ins, ri, pc, idx)?);
            }
            let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
            let p = e(tr.b.access_chain(pt, None, var, [idx]))?;
            tr.b.decorate(p, Decoration::NonUniform, []);
            let img = e(tr.b.load(img_ty, None, p, None, []))?;
            tr.b.decorate(img, Decoration::NonUniform, []);
            img
        }
        // A storage image bound per mip level: the first view (the T#'s
        // base level); image_store_mip and image_load_mip select their own.
        None if mips => {
            let z = tr.u(0);
            let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
            let p = e(tr.b.access_chain(pt, None, var, [z]))?;
            e(tr.b.load(img_ty, None, p, None, []))?
        }
        None => e(tr.b.load(img_ty, None, var, None, []))?,
    };
    // Writes dmask-selected components of a vec4 result to consecutive VGPRs.
    // Gathers return four texels (four VGPRs) of the component dmask selects.
    let out_mask = if name.starts_with("image_gather4") { 0xF } else { dmask };
    let write_result = |tr: &mut T, res: Word| -> R<()> {
        if d16 {
            // D16: the enabled components as 16-bit halves, two per VGPR (low half first):
            // floats converted to f16, integers their low 16 bits.
            let mut halves = Vec::new();
            for c in 0..4 {
                if out_mask & (1 << c) == 0 {
                    continue;
                }
                let x = e(tr.b.composite_extract(comp_ty, None, res, [c]))?;
                let h = match class {
                    NumClass::Float => crate::translate::alu::f_to_half_sat(tr, x)?,
                    _ => {
                        let xu = tr.to_u(x)?;
                        let m = tr.u(0xFFFF);
                        e(tr.b.bitwise_and(u, None, xu, m))?
                    }
                };
                halves.push(h);
            }
            return set_d16_load_results(tr, vd, &halves);
        }
        let mut k = 0;
        for c in 0..4 {
            if out_mask & (1 << c) != 0 {
                let x = e(tr.b.composite_extract(comp_ty, None, res, [c]))?;
                let xu = tr.to_u(x)?;
                tr.set_vreg(vd + k, xu)?;
                k += 1;
            }
        }
        Ok(())
    };
    let mut ad = Addr { ins, next: 0 };
    // The channel order the storage view does not apply (`ResSpec::Image::order`).
    let order = match tr.spec.resources.get(ri) {
        Some(ResSpec::Image { order, .. }) if storage => *order,
        _ => 0,
    };
    match name {
        "image_load" | "image_load_mip" => {
            let mut cs = Vec::new();
            for _ in 0..coord_count(idim) {
                let v = ad.take_int(tr, a16)?;
                cs.push(tr.to_i(v)?);
            }
            let smp = ms_sample(tr, idim, ms_host, &cs);
            let (rops, rargs) = sample_ops(smp);
            let coord = int_coord(tr, idim, rdim, cs)?;
            let res = if storage {
                // image_load_mip reads the level its operand selects.
                let img = if mips && name == "image_load_mip" {
                    let lod = ad.take_int(tr, a16)?;
                    mip_view(tr, var, img_ty, lod)?
                } else {
                    image
                };
                if tr.image64.contains(&ri) {
                    // An image declared R64 for its 64-bit atomics (`image_atomic64_res`): the
                    // texel read as one 64-bit value, its low and high dwords the first two
                    // components (as the console returns a 64-bit texel).
                    let w64 = tr.b.type_int(64, (class == NumClass::Sint) as u32);
                    let v4w = tr.b.type_vector(w64, 4);
                    let u64t = tr.b.type_int(64, 0);
                    let t = e(tr.b.image_read(v4w, None, img, coord, rops, rargs.clone()))?;
                    let x = e(tr.b.composite_extract(w64, None, t, [0]))?;
                    let x = if class == NumClass::Sint { e(tr.b.bitcast(u64t, None, x))? } else { x };
                    let lo = e(tr.b.u_convert(u, None, x))?;
                    let k32 = tr.b.constant_bit64(u64t, 32);
                    let h = e(tr.b.shift_right_logical(u64t, None, x, k32))?;
                    let hi = e(tr.b.u_convert(u, None, h))?;
                    let z = tr.u(0);
                    let mut cs = Vec::new();
                    for v in [lo, hi, z, z] {
                        cs.push(if class == NumClass::Sint { e(tr.b.bitcast(comp_ty, None, v))? } else { v });
                    }
                    e(tr.b.composite_construct(res_ty, None, cs))?
                } else {
                    let t = e(tr.b.image_read(res_ty, None, img, coord, rops, rargs.clone()))?;
                    load_order(tr, t, order, class, comp_ty, res_ty)?
                }
            } else if let Some(sm) = smp {
                // (A multisampled host image: the sample the instruction names.)
                e(tr.b.image_fetch(res_ty, None, image, coord, Some(ImageOperands::SAMPLE), [Operand::IdRef(sm)]))?
            } else if matches!(rdim, ImageDim::D2Msaa | ImageDim::D2MsaaArray) {
                // (Single-sampled on the host: level 0 for sample 0.)
                let l = tr.i(0);
                e(tr.b.image_fetch(res_ty, None, image, coord, Some(ImageOperands::LOD), [Operand::IdRef(l)]))?
            } else {
                let lod = if name == "image_load_mip" {
                    let v = ad.take_int(tr, a16)?;
                    tr.to_i(v)?
                } else {
                    tr.i(0)
                };
                e(tr.b.image_fetch(res_ty, None, image, coord, Some(ImageOperands::LOD), [Operand::IdRef(lod)]))?
            };
            write_result(tr, res)
        }
        "image_store" | "image_store_mip" => {
            if !storage {
                return Err(format!("{:#x}: image_store to a non-storage image", ins.pc));
            }
            let mut cs = Vec::new();
            for _ in 0..coord_count(idim) {
                let v = ad.take_int(tr, a16)?;
                cs.push(tr.to_i(v)?);
            }
            // image_store_mip writes the level its operand selects, counted
            // from the T#'s base level; past its last level nothing is
            // written.
            let mut target = image;
            let mut in_range = listed;
            if name == "image_store_mip" {
                let lod = ad.take_int(tr, a16)?;
                if mips {
                    target = mip_view(tr, var, img_ty, lod)?;
                    in_range = Some(mip_in_range(tr, ins, lod)?);
                } else {
                    tr.warn(format!("{:#x}: image_store_mip writes the bound mip level", ins.pc));
                }
            }
            let (wops, wargs) = sample_ops(ms_sample(tr, idim, ms_host, &cs));
            let coord = int_coord(tr, idim, rdim, cs)?;
            let mut comps = Vec::new();
            let mut k = 0;
            for c in 0..4 {
                if d16 {
                    let v = if dmask & (1 << c) != 0 {
                        let x = d16_component(tr, vd, k, class)?;
                        k += 1;
                        x
                    } else {
                        match class {
                            NumClass::Float => tr.f(0.0),
                            NumClass::Sint => tr.i(0),
                            NumClass::Uint => tr.u(0),
                        }
                    };
                    comps.push(v);
                    continue;
                }
                let v = if dmask & (1 << c) != 0 {
                    let x = tr.store_vreg(vd + k)?;
                    k += 1;
                    x
                } else {
                    tr.u(0)
                };
                comps.push(match class {
                    NumClass::Float => tr.to_f(v)?,
                    NumClass::Sint => tr.to_i(v)?,
                    NumClass::Uint => v,
                });
            }
            let texel = if tr.image64.contains(&ri) {
                // (R64, `image_load`: the first two dwords the texel's low and high halves.)
                let w64 = tr.b.type_int(64, (class == NumClass::Sint) as u32);
                let v4w = tr.b.type_vector(w64, 4);
                let u64t = tr.b.type_int(64, 0);
                let lo = tr.to_u(comps[0])?;
                let hi = tr.to_u(comps[1])?;
                let l = e(tr.b.u_convert(u64t, None, lo))?;
                let h = e(tr.b.u_convert(u64t, None, hi))?;
                let k32 = tr.b.constant_bit64(u64t, 32);
                let h = e(tr.b.shift_left_logical(u64t, None, h, k32))?;
                let x = e(tr.b.bitwise_or(u64t, None, l, h))?;
                let x = if class == NumClass::Sint { e(tr.b.bitcast(w64, None, x))? } else { x };
                let z = tr.b.constant_bit64(w64, 0);
                e(tr.b.composite_construct(v4w, None, [x, z, z, z]))?
            } else {
                let comps: Vec<Word> = store_sources(order).iter().map(|&k| comps[k]).collect();
                e(tr.b.composite_construct(res_ty, None, comps))?
            };
            let mut act = tr.active()?;
            if let Some(k) = in_range {
                act = e(tr.b.logical_and(tr.t.bool_, None, act, k))?;
            }
            tr.guarded(act, &mut |tr| ok(tr.b.image_write(target, coord, texel, wops, wargs.clone())))
        }
        "image_get_resinfo" => {
            // [width, height, depth or layers, levels]
            let lodv = ad.take(tr)?;
            let lod = tr.to_i(lodv)?;
            let (n, sty) = match rdim {
                ImageDim::D1 | ImageDim::D2 | ImageDim::Cube | ImageDim::D2Msaa => (2, tr.t.v2i),
                // Cube arrays report (w, h, layers) where layers count cubes.
                _ => (3, tr.t.v3i),
            };
            let ms = matches!(rdim, ImageDim::D2Msaa | ImageDim::D2MsaaArray);
            // (Multisampled resources are single-sampled host images: their level 0.)
            let size = if storage || ms_host {
                // (Multisampled images take no level: OpImageQuerySize.)
                e(tr.b.image_query_size(sty, None, image))?
            } else {
                let lod = if ms { tr.i(0) } else { lod };
                e(tr.b.image_query_size_lod(sty, None, image, lod))?
            };
            let levels = if storage || ms { tr.i(1) } else { e(tr.b.image_query_levels(tr.t.i32, None, image))? };
            // 1D images are 2D on the host: 1D arrays report (width, layers).
            let order: [u32; 3] = if rdim == ImageDim::D1Array { [0, 2, 1] } else { [0, 1, 2] };
            // A DIM0 table may use one 2D view for both 1D and 2D entries. The T#
            // remains in the program's SGPRs: keep a 1D entry's height query as 1,
            // including ignored nonzero HEIGHT bits, while a 2D entry keeps its size.
            let one_d_entry = if idim == ImageDim::D1 && rdim == ImageDim::D2 && table.is_some()
                && dmask & 2 != 0 && tr.spec.tr_set & crate::translate::tr_set::TABLE_DIM_KEYS != 0 {
                let raw = tr.sreg(ins.mimg_srsrc() as u32 + 3)?;
                let shift = tr.u(28);
                let ty = e(tr.b.shift_right_logical(u, None, raw, shift))?;
                let eight = tr.u(8);
                Some(e(tr.b.i_equal(tr.t.bool_, None, ty, eight))?)
            } else { None };
            let mut vals = Vec::new();
            for (pos, c) in order.into_iter().enumerate() {
                let one_d = matches!(rdim, ImageDim::D1) && pos == 1;
                if c < n && !one_d {
                    let size = e(tr.b.composite_extract(tr.t.i32, None, size, [c]))?;
                    let size = if pos == 1 && let Some(one_d) = one_d_entry {
                        let one = tr.i(1);
                        e(tr.b.select(tr.t.i32, None, one_d, one, size))?
                    } else { size };
                    vals.push(size);
                } else {
                    vals.push(tr.i(1));
                }
            }
            vals.push(levels);
            let mut k = 0;
            for (c, v) in vals.iter().enumerate() {
                if dmask & (1 << c) != 0 {
                    let x = tr.to_u(*v)?;
                    tr.set_vreg(vd + k, x)?;
                    k += 1;
                }
            }
            Ok(())
        }
        n if n.starts_with("image_sample") || n.starts_with("image_gather4") || n == "image_get_lod" => sample(tr, ins, name, image, img_ty, si, idim, rdim, depth, res_ty, &write_result),
        n if n.starts_with("image_atomic_") => {
            // Data in vdata (cmpswap: the new value, then the compare value); with GLC the texel's
            // value before the operation comes back in vdata. Through a texel pointer on the
            // storage image, declared R32 (`atomic_res` in `translate`).
            let op = &n["image_atomic_".len()..];
            // RDNA_SKIP_ATOMIC64=1: 64-bit image atomics (dmask 0x3) left out (diagnosis).
            if ins.mimg_dmask() == 3 && std::env::var("RDNA_SKIP_ATOMIC64").is_ok_and(|v| v == "1") {
                return Ok(());
            }
            if !storage {
                return Err(format!("{:#x}: {name} on a non-storage image", ins.pc));
            }
            let mut cs = Vec::new();
            for _ in 0..coord_count(idim) {
                let v = ad.take_int(tr, a16)?;
                cs.push(tr.to_i(v)?);
            }
            let asmp = ms_sample(tr, idim, ms_host, &cs);
            let coord = int_coord(tr, idim, rdim, cs)?;
            let ptr_img = if mips {
                let z = tr.u(0);
                let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
                e(tr.b.access_chain(pt, None, var, [z]))?
            } else {
                var
            };
            let v_raw = tr.vreg(vd)?;
            let c_raw = if matches!(op, "cmpswap" | "fcmpswap") { Some(tr.vreg(vd + 1)?) } else { None };
            let glc = ins.glc();
            let act = tr.active()?;
            let act = not_helper(tr, act)?;
            let op = op.to_string();
            let name = name.to_string();
            // A 64-bit atomic on an image declared R64 (`image_atomic64_res`): the value from
            // two VGPRs (cmpswap: the new value, then the compare value, two each), the old
            // value back in two.
            if tr.image64.contains(&ri) && crate::translate::is_image_atomic64(ins) {
                let signed = class == NumClass::Sint;
                let ty = tr.b.type_int(64, signed as u32);
                let u64t = tr.b.type_int(64, 0);
                let v_hi = tr.vreg(vd + 1)?;
                let c_raw = if matches!(op.as_str(), "cmpswap") { Some((tr.vreg(vd + 2)?, tr.vreg(vd + 3)?)) } else { None };
                return tr.guarded(act, &mut |tr| {
                    let join = |tr: &mut T, lo: Word, hi: Word| -> R<Word> {
                        let l = e(tr.b.u_convert(u64t, None, lo))?;
                        let h = e(tr.b.u_convert(u64t, None, hi))?;
                        let k32 = tr.u(32);
                        let h = e(tr.b.shift_left_logical(u64t, None, h, k32))?;
                        let w = e(tr.b.bitwise_or(u64t, None, l, h))?;
                        if signed { e(tr.b.bitcast(ty, None, w)) } else { Ok(w) }
                    };
                    if crate::translate::image_int64_minmax() {
                        // (A marked write of the texel, `TEXEL_MAX64`.)
                        let mark = if op == "umin" { crate::translate::TEXEL_MIN64 } else { crate::translate::TEXEL_MAX64 };
                        let v = join(tr, v_raw, v_hi)?;
                        let v4w = tr.b.type_vector(ty, 4);
                        let (mark, z) = (tr.b.constant_bit64(ty, mark), tr.b.constant_bit64(ty, 0));
                        let texel = e(tr.b.composite_construct(v4w, None, [v, mark, z, z]))?;
                        let img = e(tr.b.load(img_ty, None, ptr_img, None, []))?;
                        let (o, a) = sample_ops(asmp);
                        return tr.b.image_write(img, coord, texel, o, a).map_err(|e| format!("{e:?}"));
                    }
                    let pt = tr.b.type_pointer(None, StorageClass::Image, ty);
                    let zero = match asmp { Some(sm) => sm, None => tr.u(0) };
                    let p = e(tr.b.image_texel_pointer(pt, None, ptr_img, coord, zero))?;
                    let v = join(tr, v_raw, v_hi)?;
                    let c = match c_raw {
                        Some((lo, hi)) => Some(join(tr, lo, hi)?),
                        None => None,
                    };
                    match atomic_op_ty(tr, ty, &op, p, spirv::Scope::Device, v, c)? {
                        Some(old) if glc => {
                            let w = if signed { e(tr.b.bitcast(u64t, None, old))? } else { old };
                            let lo = e(tr.b.u_convert(u, None, w))?;
                            let k32 = tr.u(32);
                            let h = e(tr.b.shift_right_logical(u64t, None, w, k32))?;
                            let hi = e(tr.b.u_convert(u, None, h))?;
                            tr.set_vreg_raw(vd, lo)?;
                            tr.set_vreg_raw(vd + 1, hi)?;
                        }
                        Some(_) => {}
                        None => tr.warn(format!("{:#x}: unsupported 64-bit {name}", ins.pc)),
                    }
                    Ok(())
                });
            }
            tr.guarded(act, &mut |tr| {
                let pt = tr.b.type_pointer(None, StorageClass::Image, comp_ty);
                let zero = match asmp { Some(sm) => sm, None => tr.u(0) };
                let p = e(tr.b.image_texel_pointer(pt, None, ptr_img, coord, zero))?;
                let old = match class {
                    NumClass::Uint => match atomic_op(tr, &op, p, spirv::Scope::Device, v_raw, c_raw)? {
                        Some(o) => Some(o),
                        None => atomic_emulated(tr, &op, p, v_raw)?,
                    },
                    NumClass::Sint => {
                        let i = tr.t.i32;
                        let v = e(tr.b.bitcast(i, None, v_raw))?;
                        let c = match c_raw {
                            Some(c) => Some(e(tr.b.bitcast(i, None, c))?),
                            None => None,
                        };
                        match atomic_op_ty(tr, i, &op, p, spirv::Scope::Device, v, c)? {
                            Some(o) => Some(e(tr.b.bitcast(u, None, o))?),
                            None => None,
                        }
                    }
                    // Float texels: exchange only (core SPIR-V on a float pointer).
                    NumClass::Float if op == "swap" => {
                        let scope = tr.u(spirv::Scope::Device as u32);
                        let sem = tr.u(0);
                        let v = e(tr.b.bitcast(f, None, v_raw))?;
                        let o = e(tr.b.atomic_exchange(f, None, p, scope, sem, v))?;
                        Some(e(tr.b.bitcast(u, None, o))?)
                    }
                    NumClass::Float => None,
                };
                match old {
                    Some(old) if glc => tr.set_vreg_raw(vd, old)?,
                    Some(_) => {}
                    None => tr.warn(format!("{:#x}: unsupported {name} on a {class:?} image", ins.pc)),
                }
                Ok(())
            })
        }
        _ => {
            tr.warn(format!("{:#x}: unsupported {name}", ins.pc));
            Ok(())
        }
    }
}

/// View `lod` (clamped to the views bound) of a storage image bound as one
/// view per mip level (`BindingKind::StorageImageMips`), per invocation.
pub(super) fn mip_view(tr: &mut T, var: Word, img_ty: Word, lod: Word) -> R<Word> {
    let u = tr.t.u32;
    let max = tr.u(crate::translate::MIP_VIEWS - 1);
    let idx = tr.glsl2(u, GLOp::UMin, lod, max)?;
    tr.b.decorate(idx, Decoration::NonUniform, []);
    let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
    let p = e(tr.b.access_chain(pt, None, var, [idx]))?;
    tr.b.decorate(p, Decoration::NonUniform, []);
    let img = e(tr.b.load(img_ty, None, p, None, []))?;
    tr.b.decorate(img, Decoration::NonUniform, []);
    Ok(img)
}

/// Whether mip `lod` (from BASE_LEVEL) of an image instruction's T# is at
/// most its LAST_LEVEL (T# dword 3 bits 12..15 and 16..19).
pub(super) fn mip_in_range(tr: &mut T, ins: &Inst, lod: Word) -> R<Word> {
    let u = tr.t.u32;
    let w3 = tr.sreg(ins.mimg_srsrc() as u32 + 3)?;
    let (k12, k16, k4) = (tr.u(12), tr.u(16), tr.u(4));
    let base = e(tr.b.bit_field_u_extract(u, None, w3, k12, k4))?;
    let last = e(tr.b.bit_field_u_extract(u, None, w3, k16, k4))?;
    // Clamped first: base + lod must not wrap.
    let l = tr.glsl2(u, GLOp::UMin, lod, k16)?;
    let level = e(tr.b.i_add(u, None, base, l))?;
    e(tr.b.u_less_than_equal(tr.t.bool_, None, level, last))
}

/// The heap slot of the view the instruction's T# names (`translate::RUNTIME_SET`), for heap
/// class `hc`: its key (`translate::runtime_image_key`, computed here the same way) looked for in
/// `RUNTIME_DIR_PROBES` directory entries from `runtime_image_start`. Not there: slot 0 (a view
/// that reads zeros), and an active lane notes the T# in the miss ring once
/// (`RUNTIME_DIR_NOTED`), for the runtime to make its view.
/// `base`: the descriptor's first SGPR; `four`: only four words (an R128 T#, or an S#), the
/// other four taken as 0.
pub(super) fn runtime_slot(tr: &mut T, ins: &Inst, base: u32, four: bool, hc: u32) -> R<Word> {
    use crate::translate::{RUNTIME_DIR_ENTRIES, RUNTIME_DIR_HEADER, RUNTIME_DIR_NOTED, RUNTIME_DIR_PROBES, RUNTIME_DIR_RING, RUNTIME_HEAP_LEN, RUNTIME_NOTED, RUNTIME_RING};
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let dir = tr.runtime_dir.ok_or("run-time image without its directory")?;
    // (R128, word 0 bit 15: a 128-bit T#, its four SGPRs; the hardware takes dwords 4-7 as 0,
    // and so do the key and the ring record, as the runtime decodes them.)
    let mut w = Vec::new();
    for k in 0..8 {
        w.push(if four && k >= 4 { tr.u(0) } else { tr.sreg(base + k)? });
    }
    // (`runtime_image_key`.)
    let fnv = tr.u(0x0100_0193);
    let mut h = w[1];
    for &x in &w[2..] {
        let y = e(tr.b.bitwise_xor(u, None, h, x))?;
        h = e(tr.b.i_mul(u, None, y, fnv))?;
    }
    let lo = w[0];
    // (`runtime_image_start`.)
    let golden = tr.u(0x9E37_79B1);
    let m = e(tr.b.i_mul(u, None, lo, golden))?;
    let m = e(tr.b.bitwise_xor(u, None, m, h))?;
    let sh = tr.u(32 - RUNTIME_DIR_ENTRIES.trailing_zeros());
    let start = e(tr.b.shift_right_logical(u, None, m, sh))?;
    let (zero, one, two, three, four) = (tr.u(0), tr.u(1), tr.u(2), tr.u(3), tr.u(4));
    let mask = tr.u(RUNTIME_DIR_ENTRIES - 1);
    let class = tr.u(hc);
    let mut slot = zero;
    let mut found = tr.bool_c(false);
    let resident = tr.plan.inst_res.get(&ins.pc).map(|p| p.0).filter(|r| tr.resident_images.contains(r));
    // Native 2D descriptors publish a single-layer array view at the same slot.
    // Keep the requested heap and miss record class; only its directory key uses
    // the native class. The legacy runtime-image lookup remains unchanged.
    let directory_class = if resident.is_some() && hc / 3 == 1 {
        let shift = tr.u(28);
        let ty = e(tr.b.shift_right_logical(u, None, w[3], shift))?;
        let nine = tr.u(9);
        let native_2d = e(tr.b.i_equal(bt, None, ty, nine))?;
        let native_class = tr.u(hc - 3);
        e(tr.b.select(u, None, native_2d, native_class, class))?
    } else { class };
    let directory_base = match resident { Some(r) => tr.res_info(r, 2)?, None => zero };
    let word = |tr: &mut T, at: Word| -> R<Word> {
        let at = e(tr.b.i_add(u, None, at, directory_base))?;
        let p = e(tr.b.access_chain(tr.t.sb_u32, None, dir, [zero, at]))?;
        e(tr.b.load(u, None, p, None, []))
    };
    // (The batch's generation: entries learned after it was recorded are not taken.)
    let gv = tr.runtime_gen.ok_or("run-time image without its generation")?;
    let gp = e(tr.b.access_chain(tr.t.sb_u32, None, gv, [zero, zero]))?;
    let batch_gen = match resident {
        Some(r) => tr.res_info(r, 1)?,
        None => e(tr.b.load(u, None, gp, None, []))?,
    };
    let mut latest = zero;
    let (low8, eight) = (tr.u(0xFF), tr.u(8));
    for k in 0..RUNTIME_DIR_PROBES {
        let kk = tr.u(k);
        let at = e(tr.b.i_add(u, None, start, kk))?;
        let at = e(tr.b.bitwise_and(u, None, at, mask))?;
        let at = e(tr.b.i_mul(u, None, at, four))?;
        // The key last (the runtime writes it last): a key seen here has its slot and class.
        let k0 = word(tr, at)?;
        let a1 = e(tr.b.i_add(u, None, at, one))?;
        let k1 = word(tr, a1)?;
        let a2 = e(tr.b.i_add(u, None, at, two))?;
        let s = word(tr, a2)?;
        let a3 = e(tr.b.i_add(u, None, at, three))?;
        let c = word(tr, a3)?;
        let m0 = e(tr.b.i_equal(bt, None, k0, lo))?;
        let m1 = e(tr.b.i_equal(bt, None, k1, h))?;
        let cl = e(tr.b.bitwise_and(u, None, c, low8))?;
        let mc = e(tr.b.i_equal(bt, None, cl, directory_class))?;
        let cg = e(tr.b.shift_right_logical(u, None, c, eight))?;
        let mg = e(tr.b.u_less_than_equal(bt, None, cg, batch_gen))?;
        let hit = e(tr.b.logical_and(bt, None, m0, m1))?;
        let hit = e(tr.b.logical_and(bt, None, hit, mc))?;
        let hit = e(tr.b.logical_and(bt, None, hit, mg))?;
        let eligible = if resident.is_some() {
            e(tr.b.u_greater_than_equal(bt, None, cg, latest))?
        } else {
            e(tr.b.logical_not(bt, None, found))?
        };
        let take = e(tr.b.logical_and(bt, None, hit, eligible))?;
        latest = e(tr.b.select(u, None, take, cg, latest))?;
        slot = e(tr.b.select(u, None, take, s, slot))?;
        found = e(tr.b.logical_or(bt, None, found, hit))?;
    }
    let max = tr.u(RUNTIME_HEAP_LEN - 1);
    let slot = tr.glsl2(u, GLOp::UMin, slot, max)?;
    tr.b.decorate(slot, Decoration::NonUniform, []);
    // A miss: noted once (a key pair in the noted table, hashed), then its T# and class in the ring.
    let act = tr.active()?;
    let lost = e(tr.b.logical_not(bt, None, found))?;
    let cond = e(tr.b.logical_and(bt, None, lost, act))?;
    tr.guarded(cond, &mut |tr| {
        let nsh = tr.u(32 - RUNTIME_NOTED.trailing_zeros());
        let n = e(tr.b.shift_right_logical(u, None, m, nsh))?;
        let n2 = e(tr.b.i_mul(u, None, n, two))?;
        let nb = tr.u(RUNTIME_DIR_NOTED);
        let at0 = e(tr.b.i_add(u, None, nb, n2))?;
        let at1 = e(tr.b.i_add(u, None, at0, one))?;
        let p0 = e(tr.b.access_chain(tr.t.sb_u32, None, dir, [zero, at0]))?;
        let p1 = e(tr.b.access_chain(tr.t.sb_u32, None, dir, [zero, at1]))?;
        let v0 = e(tr.b.load(u, None, p0, None, []))?;
        let v1 = e(tr.b.load(u, None, p1, None, []))?;
        let n0 = e(tr.b.i_not_equal(bt, None, v0, lo))?;
        let n1 = e(tr.b.i_not_equal(bt, None, v1, h))?;
        let new = e(tr.b.logical_or(bt, None, n0, n1))?;
        tr.guarded(new, &mut |tr| {
            tr.b.store(p0, lo, None, []).map_err(|x| x.to_string())?;
            tr.b.store(p1, h, None, []).map_err(|x| x.to_string())?;
            let scope = tr.u(spirv::Scope::Device as u32);
            let hb = tr.u(RUNTIME_DIR_HEADER);
            let hb1 = tr.u(RUNTIME_DIR_HEADER + 1);
            let pc = e(tr.b.access_chain(tr.t.sb_u32, None, dir, [zero, hb]))?;
            let pn = e(tr.b.access_chain(tr.t.sb_u32, None, dir, [zero, hb1]))?;
            e(tr.b.atomic_i_add(u, None, pn, scope, zero, one))?;
            let i = e(tr.b.atomic_i_add(u, None, pc, scope, zero, one))?;
            let cap = tr.u(RUNTIME_RING);
            let room = e(tr.b.u_less_than(bt, None, i, cap))?;
            tr.guarded(room, &mut |tr| {
                let twelve = tr.u(12);
                let rb = tr.u(RUNTIME_DIR_RING);
                let off = e(tr.b.i_mul(u, None, i, twelve))?;
                let off = e(tr.b.i_add(u, None, rb, off))?;
                for (k, &x) in w.iter().chain(std::iter::once(&class)).enumerate() {
                    let kk = tr.u(k as u32);
                    let a = e(tr.b.i_add(u, None, off, kk))?;
                    let p = e(tr.b.access_chain(tr.t.sb_u32, None, dir, [zero, a]))?;
                    tr.b.store(p, x, None, []).map_err(|x| x.to_string())?;
                }
                Ok(())
            })
        })
    })?;
    Ok(slot)
}

/// Index of the image table entry the T# of table load `pc` selects (per
/// invocation; clamped to the bound entries).
pub(super) fn table_index(tr: &mut T, ins: &Inst, r: usize, pc: u32) -> R<Word> {
    let u = tr.t.u32;
    // (The instruction's own load, of those the table stands for.)
    let pc = tr.plan.inst_tables.get(&ins.pc).copied().unwrap_or(pc);
    let layout = tr.plan.resources[r].layout;
    if let Some(n) = tr.plan.table_choices.get(&pc).map(Vec::len) {
        let list = crate::translate::pick_info_offset(&tr.plan, r).ok_or("descriptor choices without their word list")?;
        let mut words = Vec::with_capacity(8);
        for k in 0..8 {
            words.push(if layout.r128 && k >= 4 { tr.u(0) } else { tr.sreg(ins.mem_srsrc() as u32 + k)? });
        }
        // Every word belongs to the same candidate. Comparing only its address
        // would conflate different views, formats, mip ranges or descriptor flags.
        let mut idx = tr.u(crate::translate::IMAGE_TABLE_LEN - 1);
        for k in 0..n {
            let mut equal = tr.bool_c(true);
            for (j, &word) in words.iter().enumerate() {
                let at = tr.u(list + (8 * k + j) as u32);
                let at = tr.sgpr_index(at)?;
                let candidate = tr.sgpr_raw(at)?;
                let same = e(tr.b.i_equal(tr.t.bool_, None, word, candidate))?;
                equal = e(tr.b.logical_and(tr.t.bool_, None, equal, same))?;
            }
            let slot = tr.u(k as u32);
            idx = e(tr.b.select(u, None, equal, slot, idx))?;
        }
        tr.b.decorate(idx, Decoration::NonUniform, []);
        return Ok(idx);
    }
    let ov = *tr.table_offsets.get(&pc).ok_or_else(|| format!("{:#x}: image table load {pc:#x} not translated", ins.pc))?;
    let off = e(tr.b.load(u, None, ov, None, []))?;
    let learned = crate::translate::learn_info_offset(&tr.plan, r, tr.spec.learn);
    if let Some(list) = learned.or(crate::translate::pick_info_offset(&tr.plan, r)) {
        let len = crate::translate::table_len(&tr.plan, r, tr.spec.learn);
        // The entries' offsets in rising order: the last one not past this offset, halving
        // (an offset not listed, which the draw's records do not name, gets another's entry).
        let (mut idx, mut step) = (tr.u(0), len / 2);
        while step > 0 {
            let s = tr.u(step);
            let next = e(tr.b.i_add(u, None, idx, s))?;
            let base = tr.u(list);
            let at = e(tr.b.i_add(u, None, base, next))?;
            let at = tr.sgpr_index(at)?;
            let key = tr.sgpr_raw(at)?;
            let le = e(tr.b.u_less_than_equal(tr.t.bool_, None, key, off))?;
            idx = e(tr.b.select(u, None, le, next, idx))?;
            step /= 2;
        }
        // (One not learned yet gets the last entry, which is left empty.)
        if learned.is_some() {
            let found = same_offset(tr, list, idx, off)?;
            let none = tr.u(len - 1);
            idx = e(tr.b.select(u, None, found, idx, none))?;
        }
        tr.b.decorate(idx, Decoration::NonUniform, []);
        return Ok(idx);
    }
    let off = if layout.add != 0 {
        let k = tr.u(layout.add as u32);
        e(tr.b.i_add(u, None, off, k))?
    } else {
        off
    };
    let idx = if layout.stride.is_power_of_two() {
        let k = tr.u(layout.stride.trailing_zeros());
        e(tr.b.shift_right_logical(u, None, off, k))?
    } else {
        let k = tr.u(layout.stride);
        e(tr.b.u_div(u, None, off, k))?
    };
    let max = tr.u(crate::translate::IMAGE_TABLE_LEN - 1);
    let idx = tr.glsl2(u, GLOp::UMin, idx, max)?;
    tr.b.decorate(idx, Decoration::NonUniform, []);
    Ok(idx)
}

/// Whether entry `idx` (`table_index`) of a table with a list of entries is the one the T# of table
/// load `pc` was read from: an offset not in the list gets a neighbour's, which must not be written.
fn table_listed(tr: &mut T, ins: &Inst, r: usize, pc: u32, idx: Word) -> R<Word> {
    let u = tr.t.u32;
    let pc = tr.plan.inst_tables.get(&ins.pc).copied().unwrap_or(pc);
    let ov = *tr.table_offsets.get(&pc).ok_or_else(|| format!("{:#x}: image table load {pc:#x} not translated", ins.pc))?;
    let list = crate::translate::pick_info_offset(&tr.plan, r).ok_or("written image table without a list")?;
    let off = e(tr.b.load(u, None, ov, None, []))?;
    same_offset(tr, list, idx, off)
}

/// Whether entry `idx` of the list of offsets at dword `list` of the SGPR data is `off`.
fn same_offset(tr: &mut T, list: u32, idx: Word, off: Word) -> R<Word> {
    let u = tr.t.u32;
    let base = tr.u(list);
    let at = e(tr.b.i_add(u, None, base, idx))?;
    let at = tr.sgpr_index(at)?;
    let key = tr.sgpr_raw(at)?;
    e(tr.b.i_equal(tr.t.bool_, None, key, off))
}

/// Under `Spec::learn`: an active lane whose entry of learned table `r` is not bound leaves the
/// table's number and the offset in `BindingKind::Missed`, once while the note stands there.
/// `idx`: what `table_index` gave it, which for an entry not bound is the empty last one.
fn note_missed(tr: &mut T, ins: &Inst, r: usize, pc: u32, idx: Word) -> R<()> {
    let Some(missed) = tr.missed_var else { return Ok(()) };
    let Some(list) = crate::translate::learn_info_offset(&tr.plan, r, tr.spec.learn) else { return Ok(()) };
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let pc = tr.plan.inst_tables.get(&ins.pc).copied().unwrap_or(pc);
    let ov = *tr.table_offsets.get(&pc).ok_or_else(|| format!("{:#x}: image table load {pc:#x} not translated", ins.pc))?;
    let off = e(tr.b.load(u, None, ov, None, []))?;
    let found = same_offset(tr, list, idx, off)?;
    let number = tr.sgpr_data(list + tr.spec.learn.len())?;
    let zero = tr.u(0);
    let noted = e(tr.b.i_not_equal(bt, None, number, zero))?;
    let lost = e(tr.b.logical_not(bt, None, found))?;
    let act = tr.active()?;
    let cond = e(tr.b.logical_and(bt, None, lost, act))?;
    let cond = e(tr.b.logical_and(bt, None, cond, noted))?;
    tr.guarded(cond, &mut |tr| {
        // (`translate::missed_slot`.)
        let (k1, k2, k22) = (tr.u(1), tr.u(2), tr.u(22));
        let (ka, kb) = (tr.u(0x9E37_79B1), tr.u(0x85EB_CA6B));
        let w = e(tr.b.shift_right_logical(u, None, off, k2))?;
        let a = e(tr.b.i_mul(u, None, w, ka))?;
        let b = e(tr.b.i_mul(u, None, number, kb))?;
        let h = e(tr.b.bitwise_xor(u, None, a, b))?;
        let slot = e(tr.b.shift_right_logical(u, None, h, k22))?;
        let at = e(tr.b.i_mul(u, None, slot, k2))?;
        let at = e(tr.b.i_add(u, None, at, k2))?;
        let at1 = e(tr.b.i_add(u, None, at, k1))?;
        let p0 = e(tr.b.access_chain(tr.t.sb_u32, None, missed, [zero, at]))?;
        let p1 = e(tr.b.access_chain(tr.t.sb_u32, None, missed, [zero, at1]))?;
        let v0 = e(tr.b.load(u, None, p0, None, []))?;
        let v1 = e(tr.b.load(u, None, p1, None, []))?;
        let n0 = e(tr.b.i_not_equal(bt, None, v0, number))?;
        let n1 = e(tr.b.i_not_equal(bt, None, v1, off))?;
        let new = e(tr.b.logical_or(bt, None, n0, n1))?;
        tr.guarded(new, &mut |tr| {
            tr.b.store(p1, off, None, []).map_err(|x| x.to_string())?;
            tr.b.store(p0, number, None, []).map_err(|x| x.to_string())?;
            let scope = tr.u(spirv::Scope::Device as u32);
            let p = e(tr.b.access_chain(tr.t.sb_u32, None, missed, [zero, zero]))?;
            e(tr.b.atomic_i_add(u, None, p, scope, zero, k1))?;
            Ok(())
        })
    })
}

/// For each memory component, the stored component that goes there: the first one whose DST_SEL
/// names it, as the hardware stores through a T#, else its own (`order` 0: all their own).
fn store_sources(order: u16) -> [usize; 4] {
    std::array::from_fn(|m| (0..4).find(|&k| (order >> (3 * k) & 7) as usize == 4 + m).unwrap_or(m))
}

/// A texel read through a storage view in memory's order, as the T#'s DST_SEL gives it.
fn load_order(tr: &mut T, texel: Word, order: u16, class: NumClass, comp_ty: Word, res_ty: Word) -> R<Word> {
    if order == 0 {
        return Ok(texel);
    }
    let mut out = Vec::new();
    for c in 0..4 {
        let sel = order >> (3 * c) & 7;
        out.push(match (sel, class) {
            (4..=7, _) => e(tr.b.composite_extract(comp_ty, None, texel, [sel as u32 - 4]))?,
            (_, NumClass::Float) => tr.f((sel == 1) as u32 as f32),
            (_, NumClass::Sint) => tr.i((sel == 1) as i32),
            (_, NumClass::Uint) => tr.u((sel == 1) as u32),
        });
    }
    e(tr.b.composite_construct(res_ty, None, out))
}

#[cfg(test)]
mod order_tests {
    /// Stores through an alpha-only T# (000X) take the alpha, BGRA swaps, 0 keeps the order.
    #[test]
    fn stores_follow_the_channel_order() {
        assert_eq!(super::store_sources(0), [0, 1, 2, 3]);
        assert_eq!(super::store_sources(0x800), [3, 1, 2, 3]);
        assert_eq!(super::store_sources(0xF2E), [2, 1, 0, 3]);
        assert_eq!(super::store_sources(0xB24), [0, 3, 2, 3]);
    }
}
