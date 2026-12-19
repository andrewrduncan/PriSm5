//! Pixel interpolation (VINTRP).

use super::*;

pub(super) fn attr_input(tr: &mut T, attr: u32) -> R<Option<Word>> {
    let Some((loc, flat)) = crate::translate::attr_location(tr.spec, attr) else { return Ok(None) };
    tr.params = tr.params.max(attr + 1);
    if let Some(&v) = tr.in_attrs.get(&loc) {
        return Ok(Some(v));
    }
    let v = tr.input(tr.t.v4f, None, Some(loc));
    if flat {
        tr.b.decorate(v, Decoration::Flat, []);
    } else if tr.linear_locs.contains(&loc) {
        // Read only with LINEAR_* (i, j): interpolated in screen space.
        tr.b.decorate(v, Decoration::NoPerspective, []);
    }
    tr.in_attrs.insert(loc, v);
    Ok(Some(v))
}

/// v_interp_p1/p2/mov: the interpolated (or flat) attribute value is
/// written by each step; the barycentric arithmetic is done by the host.
pub fn interp(tr: &mut T, ins: &Inst) -> R<()> {
    let attr = ins.intrp_attr();
    let chan = ins.intrp_chan();
    if crate::translate::attr_location(tr.spec, attr).is_some_and(|(loc, _)| tr.per_vertex_locs.contains(&loc)) {
        return interp_per_vertex(tr, ins, attr, chan);
    }
    let val = match attr_input(tr, attr)? {
        Some(var) => {
            let v = e(tr.b.load(tr.t.v4f, None, var, None, []))?;
            e(tr.b.composite_extract(tr.t.f32, None, v, [chan]))?
        }
        None => {
            let d = tr.spec.ps_inputs[attr as usize].default.unwrap_or(0);
            let c = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]][d as usize & 3][chan as usize];
            tr.f(c)
        }
    };
    let u = tr.to_u(val)?;
    tr.set_vreg(ins.vdst() as u32, u)
}

/// Interpolation of an attribute whose location is read per vertex (see
/// `per_vertex_locations`): v_interp_mov returns P0 = vertex 0's value and
/// P10/P20 = vertex 1's / 2's (flat-shaded inputs keep raw values) or their
/// differences from P0 (interpolated inputs); v_interp_p1/p2 give the
/// interpolated value (the provoking vertex's of a flat-shaded input).
pub(super) fn interp_per_vertex(tr: &mut T, ins: &Inst, attr: u32, chan: u32) -> R<()> {
    let f = tr.t.f32;
    let pi = tr.spec.ps_inputs.get(attr as usize).copied();
    if let Some(d) = pi.and_then(|p| p.default) {
        let c = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]][d as usize & 3][chan as usize];
        let v = tr.f(c);
        let u = tr.to_u(v)?;
        return tr.set_vreg(ins.vdst() as u32, u);
    }
    let flat = pi.is_some_and(|p| p.flat);
    // (v_interp_mov reads raw vertex values of flat-shaded and custom-interpolated inputs,
    // P1 - P0 / P2 - P0 of the others.)
    let raw = flat || pi.is_some_and(|p| p.custom);
    let loc = pi.map(|p| p.param as u32).unwrap_or(attr);
    tr.params = tr.params.max(attr + 1);
    if crate::translate::no_per_vertex() && tr.bary_io.is_none() {
        // (`NO_PER_VERTEX`: interpolated reads from the location itself, never declared flat;
        // flat reads and vertex 0's value from its flat copy, `FLAT_COPY_BASE`.)
        let mov = ins.base_name() == Some("v_interp_mov_f32");
        let want_flat = flat || (mov && (raw || ins.intrp_vsrc() & 3 == 2));
        let copies_free = tr.spec.ps_inputs.iter().all(|i| (i.param as u32) < crate::translate::FLAT_COPY_BASE);
        let v = if want_flat && loc < crate::translate::FLAT_COPIES && copies_free {
            match tr.per_vertex_flat.get(&loc) {
                Some(&v) => v,
                None => {
                    let v = tr.input(tr.t.v4f, None, Some(crate::translate::FLAT_COPY_BASE + loc));
                    tr.b.decorate(v, Decoration::Flat, []);
                    tr.per_vertex_flat.insert(loc, v);
                    v
                }
            }
        } else {
            match tr.per_vertex_in.get(&loc) {
                Some(&v) => v,
                None => {
                    let v = tr.input(tr.t.v4f, None, Some(loc));
                    tr.per_vertex_in.insert(loc, v);
                    v
                }
            }
        };
        let pf = tr.b.type_pointer(None, StorageClass::Input, f);
        let kc = tr.u(chan);
        let p = e(tr.b.access_chain(pf, None, v, [kc]))?;
        let x = e(tr.b.load(f, None, p, None, []))?;
        let val = if !mov || raw {
            x
        } else if let (true, Some((pv, _))) = (crate::translate::pv_derivatives(), tr.bary) {
            // Inside a triangle x = P0 + i*P10 + j*P20 with (i, j) its perspective-correct
            // barycentrics: their screen-space derivatives give P10 and P20 (a 2x2 solve; the
            // quad's helper lanes lie on the same triangle), and P0 = x - i*P10 - j*P20.
            let bi = e(tr.b.composite_extract(f, None, pv, [1]))?;
            let bj = e(tr.b.composite_extract(f, None, pv, [2]))?;
            let dxv = e(tr.b.d_pdx(f, None, x))?;
            let dyv = e(tr.b.d_pdy(f, None, x))?;
            let dxi = e(tr.b.d_pdx(f, None, bi))?;
            let dyi = e(tr.b.d_pdy(f, None, bi))?;
            let dxj = e(tr.b.d_pdx(f, None, bj))?;
            let dyj = e(tr.b.d_pdy(f, None, bj))?;
            let m1 = e(tr.b.f_mul(f, None, dxi, dyj))?;
            let m2 = e(tr.b.f_mul(f, None, dxj, dyi))?;
            let det = e(tr.b.f_sub(f, None, m1, m2))?;
            let z = tr.f(0.0);
            let ok_ = e(tr.b.f_unord_not_equal(tr.t.bool_, None, det, z))?;
            let one = tr.f(1.0);
            let safe = e(tr.b.select(f, None, ok_, det, one))?;
            let inv = e(tr.b.f_div(f, None, one, safe))?;
            // P10 = (dxv*dyj - dxj*dyv) / det, P20 = (dxi*dyv - dxv*dyi) / det.
            let a1 = e(tr.b.f_mul(f, None, dxv, dyj))?;
            let a2 = e(tr.b.f_mul(f, None, dxj, dyv))?;
            let n10 = e(tr.b.f_sub(f, None, a1, a2))?;
            let b1 = e(tr.b.f_mul(f, None, dxi, dyv))?;
            let b2 = e(tr.b.f_mul(f, None, dxv, dyi))?;
            let n20 = e(tr.b.f_sub(f, None, b1, b2))?;
            let p10 = e(tr.b.f_mul(f, None, n10, inv))?;
            let p20 = e(tr.b.f_mul(f, None, n20, inv))?;
            let p10 = e(tr.b.select(f, None, ok_, p10, z))?;
            let p20 = e(tr.b.select(f, None, ok_, p20, z))?;
            match ins.intrp_vsrc() & 3 {
                0 => p10,
                1 => p20,
                _ => {
                    let t1 = e(tr.b.f_mul(f, None, bi, p10))?;
                    let t2 = e(tr.b.f_mul(f, None, bj, p20))?;
                    let s1 = e(tr.b.f_sub(f, None, x, t1))?;
                    e(tr.b.f_sub(f, None, s1, t2))?
                }
            }
        } else if ins.intrp_vsrc() & 3 != 2 {
            tr.f(0.0)
        } else {
            x
        };
        let u = tr.to_u(val)?;
        return tr.set_vreg(ins.vdst() as u32, u);
    }
    let vars = vertex_vars(tr, loc);
    let vert = |tr: &mut T, k: u32| -> R<Word> { vertex_value(tr, vars, k, chan) };
    let val = if ins.base_name() == Some("v_interp_mov_f32") {
        match ins.intrp_vsrc() & 3 {
            2 => vert(tr, 0)?,
            sel => {
                let x = vert(tr, sel as u32 + 1)?;
                if raw {
                    x
                } else {
                    let p0 = vert(tr, 0)?;
                    e(tr.b.f_sub(f, None, x, p0))?
                }
            }
        }
    } else if flat {
        vert(tr, 0)?
    } else {
        // (The pair the guest's (i, j) came from: LINEAR_* reads, `linear_interps`.)
        let (pv, lv) = tr.bary.ok_or("per-vertex attribute without barycentrics")?;
        let pv = if tr.linear_pcs.contains(&ins.pc) { lv } else { pv };
        let mut acc = tr.f(0.0);
        for k in 0..3 {
            let w = e(tr.b.composite_extract(f, None, pv, [k]))?;
            let x = vert(tr, k)?;
            acc = tr.glsl3(f, GLOp::Fma, w, x, acc)?;
        }
        acc
    };
    let u = tr.to_u(val)?;
    tr.set_vreg(ins.vdst() as u32, u)
}

/// Each vertex's value of location `loc`: a per-vertex input array, or without fragment
/// barycentrics three flat inputs the geometry shader writes (`gs::bary_gs`: vertex 0's at the
/// location itself).
fn vertex_vars(tr: &mut T, loc: u32) -> Result<Word, [Word; 3]> {
    let gs_at = tr.bary_io.as_ref().and_then(|io| io.per_vertex.iter().find(|(l, _)| *l == loc).map(|(_, m)| *m));
    match gs_at {
        Some(more) => Err(match tr.per_vertex_gs.get(&loc) {
            Some(&v) => v,
            None => {
                let mut v = [0; 3];
                // (Per primitive when a mesh stage writes them, `bary_mesh`.)
                let per_primitive = crate::translate::bary_mesh();
                if per_primitive && tr.per_vertex_gs.is_empty() {
                    tr.b.capability(spirv::Capability::MeshShadingEXT);
                    tr.b.extension("SPV_EXT_mesh_shader");
                }
                for (k, at) in [loc, more[0], more[1]].into_iter().enumerate() {
                    v[k] = tr.input(tr.t.v4f, None, Some(at));
                    tr.b.decorate(v[k], Decoration::Flat, []);
                    if per_primitive {
                        tr.b.decorate(v[k], Decoration::PerPrimitiveEXT, []);
                    }
                }
                tr.per_vertex_gs.insert(loc, v);
                v
            }
        }),
        None => Ok(match tr.per_vertex_in.get(&loc) {
            Some(&v) => v,
            None => {
                let k3 = tr.u(3);
                let arr = tr.b.type_array(tr.t.v4f, k3);
                let v = tr.input(arr, None, Some(loc));
                tr.b.decorate(v, Decoration::PerVertexKHR, []);
                tr.per_vertex_in.insert(loc, v);
                v
            }
        }),
    }
}

/// Vertex `k`'s channel `chan` of `vertex_vars`. (The per-vertex array's constants in their old
/// order: translations with fragment barycentrics keep their SPIR-V, and their stored pipelines
/// their fingerprints.)
fn vertex_value(tr: &mut T, vars: Result<Word, [Word; 3]>, k: u32, chan: u32) -> R<Word> {
    let f = tr.t.f32;
    let pf = tr.b.type_pointer(None, StorageClass::Input, f);
    let p = match vars {
        Ok(arr) => {
            let kk = tr.u(k);
            let kc = tr.u(chan);
            e(tr.b.access_chain(pf, None, arr, [kk, kc]))?
        }
        Err(v) => {
            let kc = tr.u(chan);
            e(tr.b.access_chain(pf, None, v[k as usize], [kc]))?
        }
    };
    e(tr.b.load(f, None, p, None, []))
}

/// The VOP3 16-bit interpolations (`Inst::interp16`): `v_interp_p1ll_f16` /
/// `v_interp_p1lv_f16` give the attribute's half (its 32-bit channel holds two, the high one
/// when the instruction says so) interpolated as f32, `v_interp_p2_f16` the same as f16 into
/// one half of its destination (the high one with op_sel's destination bit), the other kept.
/// As with `interp`, the host does the barycentric arithmetic: each vertex's half is unpacked and
/// weighted (`per_vertex_locations` reads these locations per vertex). GTA 6's interface and
/// title draws interpolate their packed attributes so (1535 of each in its first minute,
/// 2026-12-18).
pub fn interp16(tr: &mut T, ins: &Inst) -> R<()> {
    let (attr, chan, high) = ins.interp16().ok_or("not a 16-bit interpolation")?;
    let f = tr.t.f32;
    let p2 = ins.base_name().is_some_and(|n| n.starts_with("v_interp_p2"));
    let pi = tr.spec.ps_inputs.get(attr as usize).copied();
    tr.params = tr.params.max(attr + 1);
    let located = crate::translate::attr_location(tr.spec, attr);
    let val = match (pi.and_then(|p| p.default), located) {
        (Some(d), _) => {
            let c = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]][d as usize & 3][chan as usize];
            tr.f(c)
        }
        (None, None) => tr.f(0.0),
        (None, Some((loc, flat))) => {
            let per_vertex = !crate::translate::no_per_vertex() || tr.bary_io.is_some();
            let half = |tr: &mut T, x: Word| -> R<Word> {
                let u = e(tr.b.bitcast(tr.t.u32, None, x))?;
                let v2 = tr.glsl1(tr.t.v2f, GLOp::UnpackHalf2x16, u)?;
                e(tr.b.composite_extract(f, None, v2, [high as u32]))
            };
            match (per_vertex, tr.bary) {
                // (Flat everywhere: an ordinary flat input.)
                _ if flat && !tr.per_vertex_locs.contains(&loc) => {
                    let var = attr_input(tr, attr)?.ok_or("no input for the attribute")?;
                    let v = e(tr.b.load(tr.t.v4f, None, var, None, []))?;
                    let x = e(tr.b.composite_extract(f, None, v, [chan]))?;
                    half(tr, x)?
                }
                (true, Some((pv, lv))) if !flat => {
                    let vars = vertex_vars(tr, loc);
                    let w = if tr.linear_pcs.contains(&ins.pc) { lv } else { pv };
                    let mut acc = tr.f(0.0);
                    for k in 0..3 {
                        let wk = e(tr.b.composite_extract(f, None, w, [k]))?;
                        let x = vertex_value(tr, vars, k, chan)?;
                        let h = half(tr, x)?;
                        acc = tr.glsl3(f, GLOp::Fma, wk, h, acc)?;
                    }
                    acc
                }
                (true, _) => {
                    let vars = vertex_vars(tr, loc);
                    let x = vertex_value(tr, vars, 0, chan)?;
                    half(tr, x)?
                }
                (false, _) => {
                    tr.warn(format!("{:#x}: 16-bit interpolation without per-vertex inputs", ins.pc));
                    tr.f(0.0)
                }
            }
        }
    };
    if !p2 {
        let u = tr.to_u(val)?;
        return tr.set_vreg(ins.vdst() as u32, u);
    }
    // (CLAMP; this opcode has no output multiplier.)
    let val = if ins.w0 >> 15 & 1 != 0 {
        let (zero, one) = (tr.f(0.0), tr.f(1.0));
        tr.glsl3(f, GLOp::NClamp, val, zero, one)?
    } else {
        val
    };
    // The f16 result into its half of the destination.
    let z = tr.f(0.0);
    let pair = e(tr.b.composite_construct(tr.t.v2f, None, [val, z]))?;
    let packed = tr.glsl1(tr.t.u32, GLOp::PackHalf2x16, pair)?;
    let old = tr.vreg(ins.vdst() as u32)?;
    let to_high = ins.w0 >> 14 & 1 != 0;
    let u = if to_high {
        let sh = tr.u(16);
        let hi = e(tr.b.shift_left_logical(tr.t.u32, None, packed, sh))?;
        let m = tr.u(0xffff);
        let lo = e(tr.b.bitwise_and(tr.t.u32, None, old, m))?;
        e(tr.b.bitwise_or(tr.t.u32, None, hi, lo))?
    } else {
        let m = tr.u(0xffff_0000);
        let hi = e(tr.b.bitwise_and(tr.t.u32, None, old, m))?;
        e(tr.b.bitwise_or(tr.t.u32, None, hi, packed))?
    };
    tr.set_vreg(ins.vdst() as u32, u)
}

// ---------------------------------------------------------------------------
// Buffer formats
