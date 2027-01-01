//! What a stage starts with: the registers its inputs arrive in.

use super::*;

/// PS input VGPR counts per SPI_PS_INPUT_ADDR bit.
pub(super) const PS_INPUT_VGPRS: [u32; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];

pub fn stage_inputs(tr: &mut T) -> R<()> {
    match tr.spec.stage {
        Stage::Vertex => {
            // NGG (merged ES/GS) wave: s3 = merged wave info (ES threads in
            // [7:0], GS threads in [15:8]); s2 = the threadgroup's info (its
            // vertices in [20:12], its primitives in [30:22]), which programs
            // (wave32 ones among them) read instead of s3's counts to decide
            // which lanes export: the same 64 and 64; v0 = primitive export
            // data, v5 = vertex id, v8 = instance id.
            let k = tr.u(0x4040);
            tr.set_sreg(3, k)?;
            let tg = tr.u((64 << 22) | (64 << 12));
            tr.set_sreg(2, tg)?;
            let vid = tr.input(tr.t.i32, Some(BuiltIn::VertexIndex), None);
            let iid = tr.input(tr.t.i32, Some(BuiltIn::InstanceIndex), None);
            let v = e(tr.b.load(tr.t.i32, None, vid, None, []))?;
            let v = tr.to_u(v)?;
            tr.set_vreg_raw(5, v)?;
            let i = e(tr.b.load(tr.t.i32, None, iid, None, []))?;
            let mut i = tr.to_u(i)?;
            if let Some(k) = tr.spec.base_instance_sgpr {
                // A draw whose arguments the GPU reads: the start instance
                // reaches the shader as the command processor hands it over
                // (in a user SGPR), the instance id counts from 0
                // (DrawParameters is core in SPIR-V 1.3).
                tr.b.capability(rspirv::spirv::Capability::DrawParameters);
                let bid = tr.input(tr.t.i32, Some(BuiltIn::BaseInstance), None);
                let b = e(tr.b.load(tr.t.i32, None, bid, None, []))?;
                let b = tr.to_u(b)?;
                tr.set_sreg(k as u32, b)?;
                i = e(tr.b.i_sub(tr.t.u32, None, i, b))?;
            }
            tr.set_vreg_raw(8, i)?;
            tr.vertex_ids = Some((v, i));
            if let Some(t) = crate::translate::tess::Tess::unpack(tr.spec.tess).filter(|t| t.mode == crate::translate::tess::MODE_DS) {
                tess_ds_inputs(tr, v, None, t)?;
            }
        }
        Stage::Fragment => {
            let fc = tr.input(tr.t.v4f, Some(BuiltIn::FragCoord), None);
            tr.frag_coord = Some(fc);
            let ff = tr.input(tr.t.bool_, Some(BuiltIn::FrontFacing), None);
            let fcv = e(tr.b.load(tr.t.v4f, None, fc, None, []))?;
            // Barycentrics (perspective-correct and linear): vertex 0's
            // weight is 1 - i - j, as in the hardware's (i, j) VGPRs.
            let bary = if tr.spec.barycentric {
                tr.b.capability(rspirv::spirv::Capability::FragmentBarycentricKHR);
                tr.b.extension("SPV_KHR_fragment_shader_barycentric");
                let p = tr.input(tr.t.v3f, Some(BuiltIn::BaryCoordKHR), None);
                let pv = e(tr.b.load(tr.t.v3f, None, p, None, []))?;
                // The linear ones only when the stage reads LINEAR_* (i, j): Metal (MoltenVK)
                // allows one barycentric input per shader, and most stages read only the
                // perspective-correct ones (and per-vertex values, through them).
                let ia = if tr.spec.ps_input_addr == 0 { 0x2 } else { tr.spec.ps_input_addr };
                let lv = if ia & 0x70 != 0 {
                    let l = tr.input(tr.t.v3f, Some(BuiltIn::BaryCoordNoPerspKHR), None);
                    e(tr.b.load(tr.t.v3f, None, l, None, []))?
                } else {
                    pv
                };
                tr.bary = Some((pv, lv));
                Some((pv, lv))
            } else if let Some(io) = tr.bary_io.clone() {
                // From the geometry shader (`gs::bary_gs`): (1, 0, 0),
                // (0, 1, 0), (0, 0, 1) at the vertices, interpolated
                // perspective-correct and linear.
                let p = tr.input(tr.t.v4f, None, Some(io.bary[0]));
                let l = tr.input(tr.t.v4f, None, Some(io.bary[1]));
                tr.b.decorate(l, Decoration::NoPerspective, []);
                let p4 = e(tr.b.load(tr.t.v4f, None, p, None, []))?;
                let l4 = e(tr.b.load(tr.t.v4f, None, l, None, []))?;
                let pv = e(tr.b.vector_shuffle(tr.t.v3f, None, p4, p4, [0, 1, 2]))?;
                let lv = e(tr.b.vector_shuffle(tr.t.v3f, None, l4, l4, [0, 1, 2]))?;
                tr.bary = Some((pv, lv));
                Some((pv, lv))
            } else {
                None
            };
            let mut vg = 0u32;
            let addr = if tr.spec.ps_input_addr == 0 { 0x2 } else { tr.spec.ps_input_addr };
            for bit in 0..16 {
                if addr & (1 << bit) == 0 {
                    continue;
                }
                let n = PS_INPUT_VGPRS[bit];
                for k in 0..n {
                    let val = match bit {
                        // PERSP_SAMPLE/CENTER/CENTROID and LINEAR_* (i, j):
                        // single-sampled rendering, all at the center.
                        0..=2 | 4..=6 if bary.is_some() => {
                            let (pv, lv) = bary.unwrap();
                            let src = if bit < 3 { pv } else { lv };
                            let c = e(tr.b.composite_extract(tr.t.f32, None, src, [k + 1]))?;
                            tr.to_u(c)?
                        }
                        8..=10 => {
                            let c = e(tr.b.composite_extract(tr.t.f32, None, fcv, [(bit - 8) as u32]))?;
                            tr.to_u(c)?
                        }
                        // POS_W_FLOAT holds the clip-space W (the view depth
                        // the title's soft particles and fog lookups read; AMD's
                        // own drivers take its reciprocal for gl_FragCoord.w),
                        // while FragCoord.w is 1/W: with 1/W the particles'
                        // depth fade never hid them behind walls (2026-11-11).
                        11 => {
                            let c = e(tr.b.composite_extract(tr.t.f32, None, fcv, [3]))?;
                            let one = tr.f(1.0);
                            let w = e(tr.b.f_div(tr.t.f32, None, one, c))?;
                            tr.to_u(w)?
                        }
                        // FRONT_FACE: +1.0 / -1.0, or with SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS all bits /
                        // none (a light-volume pass marking tiles from back faces tests it against 0).
                        12 => {
                            let f = e(tr.b.load(tr.t.bool_, None, ff, None, []))?;
                            if addr & crate::translate::PS_FRONT_FACE_ALL_BITS != 0 {
                                let (all, none) = (tr.u(u32::MAX), tr.u(0));
                                e(tr.b.select(tr.t.u32, None, f, all, none))?
                            } else {
                                let one = tr.f(1.0);
                                let m1 = tr.f(-1.0);
                                let s = e(tr.b.select(tr.t.f32, None, f, one, m1))?;
                                tr.to_u(s)?
                            }
                        }
                        // ANCILLARY: the render target's layer in [26:16] (a colour table drawn slice by slice: each
                        // layer's blue is worked out from it), and with `Spec::ms_real` in a draw that iterates
                        // its samples (`PS_ITER_SAMPLES`) the sample in [11:8] (the program then runs once a
                        // sample; otherwise sample 0, once a pixel); no other part.
                        13 if addr & crate::translate::PS_LAYER != 0 || (tr.spec.ms_real && addr & crate::translate::PS_ITER_SAMPLES != 0) => {
                            let mut v = tr.u(0);
                            if addr & crate::translate::PS_LAYER != 0 {
                                tr.b.capability(spirv::Capability::Geometry);
                                let l = tr.input(tr.t.u32, Some(BuiltIn::Layer), None);
                                tr.b.decorate(l, Decoration::Flat, []);
                                let l = e(tr.b.load(tr.t.u32, None, l, None, []))?;
                                let mask = tr.u(0x7FF);
                                let by = tr.u(16);
                                let l = e(tr.b.bitwise_and(tr.t.u32, None, l, mask))?;
                                v = e(tr.b.shift_left_logical(tr.t.u32, None, l, by))?;
                            }
                            if tr.spec.ms_real && addr & crate::translate::PS_ITER_SAMPLES != 0 {
                                tr.b.capability(spirv::Capability::SampleRateShading);
                                let sid = tr.input(tr.t.i32, Some(BuiltIn::SampleId), None);
                                tr.b.decorate(sid, Decoration::Flat, []);
                                let sid = e(tr.b.load(tr.t.i32, None, sid, None, []))?;
                                let sid = e(tr.b.bitcast(tr.t.u32, None, sid))?;
                                let (mask, by) = (tr.u(0xF), tr.u(8));
                                let sid = e(tr.b.bitwise_and(tr.t.u32, None, sid, mask))?;
                                let sid = e(tr.b.shift_left_logical(tr.t.u32, None, sid, by))?;
                                v = e(tr.b.bitwise_or(tr.t.u32, None, v, sid))?;
                            }
                            v
                        }
                        14 => tr.u(1),
                        _ => tr.u(0),
                    };
                    tr.set_vreg_raw(vg + k, val)?;
                }
                vg += n;
            }
        }
        Stage::Compute => {
            let lid = tr.input(tr.t.v3u, Some(BuiltIn::LocalInvocationId), None);
            // Batched dispatches loaded WorkgroupId in the entry block (one
            // variable per built-in).
            let wid = if tr.batch_wg.is_none() { Some(tr.input(tr.t.v3u, Some(BuiltIn::WorkgroupId), None)) } else { None };
            let lidx = tr.input(tr.t.u32, Some(BuiltIn::LocalInvocationIndex), None);
            let l = if tr.whole_wave {
                // Host geometry is linear; guest IDs keep the original multidimensional shape.
                let idx = e(tr.b.load(tr.t.u32, None, lidx, None, []))?;
                let [sx, sy, _] = tr.spec.cs_local_size.map(|x| x.max(1));
                let xsize = tr.u(sx);
                let ysize = tr.u(sy);
                let plane = tr.u(sx * sy);
                let x = e(tr.b.u_mod(tr.t.u32, None, idx, xsize))?;
                let y = e(tr.b.u_div(tr.t.u32, None, idx, xsize))?;
                let y = e(tr.b.u_mod(tr.t.u32, None, y, ysize))?;
                let z = e(tr.b.u_div(tr.t.u32, None, idx, plane))?;
                e(tr.b.composite_construct(tr.t.v3u, None, [x, y, z]))?
            } else {
                e(tr.b.load(tr.t.v3u, None, lid, None, []))?
            };
            let tid_cnt = (tr.spec.cs_rsrc2 >> 11) & 3;
            for k in 0..=tid_cnt.min(2) {
                let c = e(tr.b.composite_extract(tr.t.u32, None, l, [k]))?;
                tr.set_vreg_raw(k, c)?;
            }
            // Batched dispatches: x within the workgroup's own command.
            let w = match (tr.batch_wg, wid) {
                (Some((local, w0)), _) => e(tr.b.composite_insert(tr.t.v3u, None, local, w0, [0]))?,
                (None, Some(wid)) => e(tr.b.load(tr.t.v3u, None, wid, None, []))?,
                (None, None) => return Err("no workgroup id".into()),
            };
            tr.wg_id = Some(w);
            let mut s = tr.spec.user_base as u32 + tr.spec.user_sgprs as u32;
            for k in 0..3 {
                if tr.spec.cs_rsrc2 & (1 << (7 + k)) != 0 {
                    let c = e(tr.b.composite_extract(tr.t.u32, None, w, [k]))?;
                    tr.set_sreg(s, c)?;
                    s += 1;
                }
            }
            let idx = e(tr.b.load(tr.t.u32, None, lidx, None, []))?;
            if tr.spec.cs_rsrc2 & (1 << 10) != 0 {
                // Guest RDNA1 TG_SIZE: wave count [5:0], ordered append term
                // [17:6], first-wave flag [31]. For ordinary workgroups the
                // ordered term is the guest wave's position in the group.
                // A host subgroup can be a different size from a guest wave.
                let shift = if tr.spec.wave64 { 6 } else { 5 };
                let threads: u32 = tr.spec.cs_local_size.iter().map(|&x| x.max(1)).product();
                let count = threads.div_ceil(1 << shift);
                let v = if count == 1 {
                    tr.u(0x80000001)
                } else {
                    let wave_shift = tr.u(shift);
                    let wave = e(tr.b.shift_right_logical(tr.t.u32, None, idx, wave_shift))?;
                    let six = tr.u(6);
                    let ordered = e(tr.b.shift_left_logical(tr.t.u32, None, wave, six))?;
                    let count = tr.u(count & 0x3f);
                    let zero = tr.u(0);
                    let flag = tr.u(0x80000000);
                    let first = e(tr.b.i_equal(tr.t.bool_, None, wave, zero))?;
                    let first = e(tr.b.select(tr.t.u32, None, first, flag, zero))?;
                    let value = e(tr.b.bitwise_or(tr.t.u32, None, count, ordered))?;
                    e(tr.b.bitwise_or(tr.t.u32, None, value, first))?
                };
                tr.set_sreg(s, v)?;
            }
            tr.local_index = Some(idx);
            // (Subgroup waves: lanes numbered within the subgroup, `T::lane`.)
            // (Pair waves: lanes numbered in the wave, a subgroup being half of one.)
            if !tr.sg_waves || tr.pair {
                let km = tr.u(if tr.spec.wave64 { 63 } else { 31 });
                tr.lane_id = Some(e(tr.b.bitwise_and(tr.t.u32, None, idx, km))?);
            }
            // (None where LDS holds only the lanes' own spills: `T::spill_slots`.)
            let lds_dwords = if tr.spill_slots.is_empty() { ((tr.spec.cs_rsrc2 >> 15) & 0x1FF) * 128 } else { 0 };
            let locked = tr.lds_wide;
            if lds_dwords > 0 && tr.spec.lds_device {
                if lds_dwords > crate::translate::LDS_SLICE_DWORDS {
                    tr.warn(format!("LDS of {lds_dwords} dwords: slices hold {}", crate::translate::LDS_SLICE_DWORDS));
                }
                crate::translate::lds_device_setup(tr, idx, w)?;
                if locked && lds_dwords + LDS_LOCKS <= crate::translate::LDS_SLICE_DWORDS {
                    tr.lds_locks = Some(lds_dwords);
                }
            } else if lds_dwords > 0 {
                // The size the program asks for. The caller sends what doesn't fit the device's
                // workgroup memory (with room for the locks) to device memory (`lds_device`), so
                // within that limit nothing is cut: Metal's 32 KiB and the 64 KiB of the
                // others alike. A larger size here (over the 64 KiB of the hardware) is a
                // caller's error, not something to drop silently: dwords past a clamp read 0
                // and lose their writes.
                if lds_dwords > crate::translate::LDS_SLICE_DWORDS {
                    return Err(format!("LDS of {lds_dwords} dwords in workgroup memory: more than {} (lds_device not set)", crate::translate::LDS_SLICE_DWORDS));
                }
                let n = lds_dwords;
                // (Locks only under 32 KiB, as before.)
                let locks = locked && n + LDS_LOCKS <= 8192;
                let len = tr.u(if locks { n + LDS_LOCKS } else { n });
                let arr = tr.b.type_array(tr.t.u32, len);
                let pt = tr.b.type_pointer(None, StorageClass::Workgroup, arr);
                let v = tr.global_var(pt, StorageClass::Workgroup);
                tr.lds = Some(v);
                tr.lds_locks = locks.then_some(n);
            }
            if let Some(base) = tr.lds_locks {
                // The locks open (workgroup memory starts undefined), before any is taken.
                let lanes = tr.host_threads().max(1);
                let z = tr.u(0);
                for first in (0..LDS_LOCKS).step_by(lanes as usize) {
                    let (k, m, b) = (tr.u(first), tr.u(LDS_LOCKS - 1), tr.u(base));
                    let k = e(tr.b.i_add(tr.t.u32, None, idx, k))?;
                    let k = e(tr.b.bitwise_and(tr.t.u32, None, k, m))?;
                    let k = e(tr.b.i_add(tr.t.u32, None, k, b))?;
                    let p = tr.lds_ptr(k)?;
                    let scope = tr.u(spirv::Scope::Workgroup as u32);
                    ok(tr.b.atomic_store(p, scope, z, z))?;
                }
                tr.workgroup_barrier(crate::translate::Why::Init)?;
            }
            if tr.spec.ngg_mesh {
                ngg_inputs(tr, idx)?;
            }
            if let Some(t) = crate::translate::tess::Tess::unpack(tr.spec.tess).filter(|t| t.mode == crate::translate::tess::MODE_HS) {
                tess_hs_inputs(tr, idx, w, t)?;
            }
        }
    }
    Ok(())
}

/// `Spec::ngg_mesh`: the registers the console's NGG subgroup starts with, from the inputs the
/// mesh stage fills (`mesh::ngg_to_mesh`). Thread t of a subgroup of n input primitives of k
/// vertices each (points 1, lines 2; vertex j of primitive i is vertex k * i + j of the
/// subgroup): s2 = GS_TG_INFO (k * n vertices in [20:12], n primitives in [30:22]), s3 = merged
/// wave info (this wave's ES and GS threads in [7:0] and [15:8], the wave in [27:24], the
/// subgroup's waves in [31:28]), v0 = primitive t's first two vertices (16 bits each), v1 its
/// third, v2 = primitive id, v5 = vertex index (vertex t's; of a strip, its primitives' vertices
/// one after the other), v8 = instance. A subgroup of
/// triangles (`mesh::NGG_TRI_THREADS`) counts its vertices and primitives apart and takes v0, v1, v2
/// and v5 as the entry assembled them.
pub(super) fn ngg_inputs(tr: &mut T, idx: Word) -> R<()> {
    let u = tr.t.u32;
    let n_in = tr.u(if tr.spec.cs_local_size[0] == crate::translate::mesh::NGG_TRI_THREADS { crate::translate::mesh::NGG_TRI_IN } else { crate::translate::mesh::NGG_IN });
    let arr = tr.b.type_array(u, n_in);
    let p_arr = tr.b.type_pointer(None, StorageClass::Private, arr);
    let p_u = tr.b.type_pointer(None, StorageClass::Private, u);
    let p_wg = tr.b.type_pointer(None, StorageClass::Workgroup, u);
    let inp = tr.global_var(p_arr, StorageClass::Private);
    let prim = tr.global_var(p_u, StorageClass::Private);
    let alloc = tr.global_var(p_wg, StorageClass::Workgroup);
    tr.b.name(inp, crate::translate::mesh::NGG_IN_NAME);
    tr.b.name(prim, crate::translate::mesh::NGG_PRIM_NAME);
    tr.b.name(alloc, crate::translate::mesh::NGG_ALLOC_NAME);
    tr.ngg = Some([inp, prim, alloc]);
    let word = |tr: &mut T, k: u32| -> R<Word> {
        let kk = tr.u(k);
        let p = e(tr.b.access_chain(p_u, None, inp, [kk]))?;
        e(tr.b.load(u, None, p, None, []))
    };
    let first = word(tr, 0)?;
    let n = word(tr, 1)?;
    let inst = word(tr, 2)?;
    let vpp = word(tr, 3)?;
    let strip = word(tr, 4)?;
    let first_prim = word(tr, 5)?;
    let w = if tr.spec.wave64 { 64 } else { 32 };
    // (A subgroup of triangles, `mesh::NGG_TRI_THREADS`: its primitives counted apart from its
    // vertices, and the thread's own inputs as the entry assembled them.)
    let tris = tr.spec.cs_local_size[0] == crate::translate::mesh::NGG_TRI_THREADS;
    let tri = if tris { Some([word(tr, 3)?, word(tr, 4)?, word(tr, 5)?, word(tr, 6)?]) } else { None };
    // (Else the subgroup's vertices are `vpp` per primitive, numbered in order.)
    // (The domain pass of a tessellated draw: the subgroup lies in one patch, `Tess::subgroup`,
    // and has the triangles that patch has there.)
    let domain = crate::translate::tess::Tess::unpack(tr.spec.tess).filter(|t| t.mode == crate::translate::tess::MODE_DS && !tris);
    let n = match domain {
        Some(t) => tess_subgroup(tr, t, first, n)?,
        None => n,
    };
    let (nverts, nprims) = match tri {
        Some([prims, ..]) => (n, prims),
        None => (e(tr.b.i_mul(u, None, n, vpp))?, n),
    };
    let waves = tr.spec.cs_local_size[0] / w;
    let kw_shift = tr.u(w.trailing_zeros());
    let wave = e(tr.b.shift_right_logical(u, None, idx, kw_shift))?;
    let kw = tr.u(w);
    let wave_base = e(tr.b.i_mul(u, None, wave, kw))?;
    let z = tr.u(0);
    // This wave's threads with a vertex (ES) or a primitive (GS): clamp(count - wave * w, 0, w).
    let in_wave = |tr: &mut T, count: Word| -> R<Word> {
        let left = e(tr.b.i_sub(u, None, count, wave_base))?;
        let past = e(tr.b.u_greater_than_equal(tr.t.bool_, None, wave_base, count))?;
        let left = e(tr.b.ext_inst(u, None, tr.glsl, rspirv::spirv::GlslStd450Op::UMin as u32, [Operand::IdRef(left), Operand::IdRef(kw)]))?;
        e(tr.b.select(u, None, past, z, left))
    };
    let es = in_wave(tr, nverts)?;
    let gs = in_wave(tr, nprims)?;
    let k8 = tr.u(8);
    let gs = e(tr.b.shift_left_logical(u, None, gs, k8))?;
    let k24 = tr.u(24);
    let wv = e(tr.b.shift_left_logical(u, None, wave, k24))?;
    let s3 = e(tr.b.bitwise_or(u, None, es, gs))?;
    let s3 = e(tr.b.bitwise_or(u, None, s3, wv))?;
    let nw = tr.u(waves << 28);
    let s3 = e(tr.b.bitwise_or(u, None, s3, nw))?;
    tr.set_sreg(3, s3)?;
    let k12 = tr.u(12);
    let k22 = tr.u(22);
    let nv = e(tr.b.shift_left_logical(u, None, nverts, k12))?;
    let np = e(tr.b.shift_left_logical(u, None, nprims, k22))?;
    let s2 = e(tr.b.bitwise_or(u, None, nv, np))?;
    tr.set_sreg(2, s2)?;
    if let Some([_, v0, v1, prim]) = tri {
        let inst = match tr.spec.base_instance_sgpr {
            // (As a vertex stage's: the start instance in its register, the instances from 0.)
            Some(k) => {
                let base = word(tr, 7)?;
                tr.set_sreg(k as u32, base)?;
                e(tr.b.i_sub(u, None, inst, base))?
            }
            None => inst,
        };
        for (k, v) in [(0, v0), (1, v1), (2, prim), (3, z), (4, z), (6, z), (7, z), (5, first), (8, inst)] {
            tr.set_vreg_raw(k, v)?;
        }
        return Ok(());
    }
    // The primitive's vertices (16 bits each: v0 the first two, v1 the third): thread t's
    // primitive has vertices vpp * t + k, k < vpp (a point: v0 = t).
    // A fused pair's geometry half (`Spec::fused_back`) takes them as offsets of 4 per vertex
    // (A text program: `v_bfe_u32 v1, v0, 2, 14; v_lshrrev_b32 v0, 18, v0`; with plain
    // indices both ends of a line read its first vertex and no glyph had an area).
    let o0 = e(tr.b.i_mul(u, None, idx, vpp))?;
    let k1 = tr.u(1);
    let k2 = tr.u(2);
    let k16 = tr.u(16);
    let scale = tr.u(if tr.spec.fused_back != 0 { 2 } else { 0 });
    let o1 = e(tr.b.i_add(u, None, o0, k1))?;
    let o1 = e(tr.b.shift_left_logical(u, None, o1, scale))?;
    let has1 = e(tr.b.u_greater_than(tr.t.bool_, None, vpp, k1))?;
    let o1 = e(tr.b.select(u, None, has1, o1, z))?;
    let o1 = e(tr.b.shift_left_logical(u, None, o1, k16))?;
    let o2 = e(tr.b.i_add(u, None, o0, k2))?;
    let o2 = e(tr.b.shift_left_logical(u, None, o2, scale))?;
    let o0 = e(tr.b.shift_left_logical(u, None, o0, scale))?;
    let v0 = e(tr.b.bitwise_or(u, None, o0, o1))?;
    let has2 = e(tr.b.u_greater_than(tr.t.bool_, None, vpp, k2))?;
    let v1 = e(tr.b.select(u, None, has2, o2, z))?;
    tr.set_vreg_raw(0, v0)?;
    tr.set_vreg_raw(1, v1)?;
    for k in [3, 4, 6, 7] {
        tr.set_vreg_raw(k, z)?;
    }
    let prim_id = if tr.spec.fused_back != 0 { e(tr.b.i_add(u, None, first_prim, idx))? } else { idx };
    tr.set_vreg_raw(2, prim_id)?;
    let at = if tr.spec.fused_back != 0 {
        // A triangle strip (`mesh::NGG_STRIP`): the subgroup holds each primitive's own three
        // vertices, thread t vertex j = t % 3 of primitive p = t / 3, the draw's vertex p + j; of
        // the odd primitives the second and third change places, so all face the same way.
        let k3 = tr.u(3);
        let p = e(tr.b.u_div(u, None, idx, k3))?;
        let j = e(tr.b.u_mod(u, None, idx, k3))?;
        let gp = e(tr.b.i_add(u, None, p, first_prim))?;
        let odd = e(tr.b.bitwise_and(u, None, gp, k1))?;
        let odd = e(tr.b.i_not_equal(tr.t.bool_, None, odd, z))?;
        let later = e(tr.b.i_not_equal(tr.t.bool_, None, j, z))?;
        let swap = e(tr.b.logical_and(tr.t.bool_, None, odd, later))?;
        let other = e(tr.b.i_sub(u, None, k3, j))?;
        let j = e(tr.b.select(u, None, swap, other, j))?;
        let in_strip = e(tr.b.i_add(u, None, p, j))?;
        let is_strip = e(tr.b.i_not_equal(tr.t.bool_, None, strip, z))?;
        let at = e(tr.b.select(u, None, is_strip, in_strip, idx))?;
        // (An index buffer: the mesh stage read the thread's index, `mesh::NGG_INDEXED`.)
        let indexed = word(tr, 6)?;
        let index = word(tr, 7)?;
        let indexed = e(tr.b.i_not_equal(tr.t.bool_, None, indexed, z))?;
        e(tr.b.select(u, None, indexed, index, at))?
    } else {
        idx
    };
    if let Some(t) = domain {
        return tess_ds_inputs(tr, first, Some(idx), t);
    }
    let vid = e(tr.b.i_add(u, None, first, at))?;
    tr.set_vreg_raw(5, vid)?;
    tr.set_vreg_raw(8, inst)?;
    Ok(())
}

/// Parameter `k` of a tessellation pass: the SGPR after the stage's user SGPRs, or the word
/// appended to its data (`Tess::appended`).
fn tess_param(tr: &mut T, t: crate::translate::tess::Tess, k: u32) -> R<Word> {
    if t.appended {
        let at = crate::translate::tess_params_at(tr.plan, tr.spec.learn);
        return tr.sgpr_data(at + k);
    }
    tr.sreg(t.param_sgpr + k)
}

/// Patch `g` of a tessellated draw's hull pass as (the patch within its instance, the instance): itself and 0
/// without instances (`Tess::instanced`).
fn tess_patch_of(tr: &mut T, t: crate::translate::tess::Tess, g: Word) -> R<(Word, Word)> {
    let u = tr.t.u32;
    let z = tr.u(0);
    let Some(k) = t.per_instance_param() else { return Ok((g, z)) };
    let n = tess_param(tr, t, k)?;
    let patch = e(tr.b.u_mod(u, None, g, n))?;
    let instance = e(tr.b.u_div(u, None, g, n))?;
    Ok((patch, instance))
}

/// `Spec::tess` HS pass ([`crate::translate::tess`]): the merged LS-HS stage's registers for
/// thread `idx` of workgroup `wg` (the pass's threadgroup `wg.x`), from the pass's parameter
/// SGPRs (first patch, patches, index buffer address low/high, base vertex): s2 = the
/// threadgroup's off-chip slot, s3 = merged wave info (this wave's LS threads in [7:0], HS
/// threads in [15:8], the wave in [27:24], the waves in [31:28]), s4 = its tessellation factors'
/// offset, s5 = 0; HS thread t: v0 = patch id, v1 = relative patch [7:0] | control point
/// [12:8]; LS thread t: v2 = vertex id (the index of input control point t, plus the base
/// vertex), v3 = t (relative auto id), v4 = 0, v5 = the instance.
pub(super) fn tess_hs_inputs(tr: &mut T, idx: Word, wg: Word, t: crate::translate::tess::Tess) -> R<()> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let first = tess_param(tr, t, 0)?;
    let total = tess_param(tr, t, 1)?;
    let ia_lo = tess_param(tr, t, 2)?;
    let ia_hi = tess_param(tr, t, 3)?;
    let base_vertex = tess_param(tr, t, 4)?;
    let tgx = e(tr.b.composite_extract(u, None, wg, [0]))?;
    let kppt = tr.u(t.ppt);
    let tg_first_rel = e(tr.b.i_mul(u, None, tgx, kppt))?;
    let tg_first = e(tr.b.i_add(u, None, first, tg_first_rel))?;
    // Patches in this threadgroup: min(ppt, total - tgx * ppt).
    let left = e(tr.b.i_sub(u, None, total, tg_first_rel))?;
    let here = e(tr.b.ext_inst(u, None, tr.glsl, rspirv::spirv::GlslStd450Op::UMin as u32, [Operand::IdRef(left), Operand::IdRef(kppt)]))?;
    let kin = tr.u(t.in_cp);
    let kout = tr.u(t.out_cp);
    let ls_n = e(tr.b.i_mul(u, None, here, kin))?;
    let hs_n = e(tr.b.i_mul(u, None, here, kout))?;
    let w = if tr.spec.wave64 { 64 } else { 32 };
    let waves = t.threads(w) / w;
    let kshift = tr.u(w.trailing_zeros());
    let wave = e(tr.b.shift_right_logical(u, None, idx, kshift))?;
    let kw = tr.u(w);
    let wave_base = e(tr.b.i_mul(u, None, wave, kw))?;
    let z = tr.u(0);
    let count = |tr: &mut T, n: Word| -> R<Word> {
        let past = e(tr.b.u_greater_than_equal(b, None, wave_base, n))?;
        let left = e(tr.b.i_sub(u, None, n, wave_base))?;
        let left = e(tr.b.ext_inst(u, None, tr.glsl, rspirv::spirv::GlslStd450Op::UMin as u32, [Operand::IdRef(left), Operand::IdRef(kw)]))?;
        e(tr.b.select(u, None, past, z, left))
    };
    let ls_c = count(tr, ls_n)?;
    let hs_c = count(tr, hs_n)?;
    let k8 = tr.u(8);
    let k24 = tr.u(24);
    let hs_c = e(tr.b.shift_left_logical(u, None, hs_c, k8))?;
    let wv = e(tr.b.shift_left_logical(u, None, wave, k24))?;
    let s3 = e(tr.b.bitwise_or(u, None, ls_c, hs_c))?;
    let s3 = e(tr.b.bitwise_or(u, None, s3, wv))?;
    let nw = tr.u(waves << 28);
    let s3 = e(tr.b.bitwise_or(u, None, s3, nw))?;
    tr.set_sreg(3, s3)?;
    let ks = tr.u(t.slot_log2);
    let s2 = e(tr.b.shift_left_logical(u, None, tgx, ks))?;
    tr.set_sreg(2, s2)?;
    let ktf = tr.u(t.ppt * t.tf_bytes);
    let s4 = e(tr.b.i_mul(u, None, tgx, ktf))?;
    tr.set_sreg(4, s4)?;
    tr.set_sreg(5, z)?;
    // HS thread: its patch and control point.
    let rel = e(tr.b.u_div(u, None, idx, kout))?;
    let cp = e(tr.b.u_mod(u, None, idx, kout))?;
    let pid = e(tr.b.i_add(u, None, tg_first, rel))?;
    let (pid, _) = tess_patch_of(tr, t, pid)?;
    tr.set_vreg_raw(0, pid)?;
    let cp8 = e(tr.b.shift_left_logical(u, None, cp, k8))?;
    let v1 = e(tr.b.bitwise_or(u, None, rel, cp8))?;
    tr.set_vreg_raw(1, v1)?;
    // LS thread: input control point `idx` of the threadgroup.
    let lrel = e(tr.b.u_div(u, None, idx, kin))?;
    let lcp = e(tr.b.u_mod(u, None, idx, kin))?;
    let lp = e(tr.b.i_add(u, None, tg_first, lrel))?;
    let (lp, instance) = tess_patch_of(tr, t, lp)?;
    let k = e(tr.b.i_mul(u, None, lp, kin))?;
    let k = e(tr.b.i_add(u, None, k, lcp))?;
    let vid = if t.index_size == 2 || t.index_size == 4 {
        let u64t = tr.t.u64;
        let base = access::u64_of(tr, ia_lo, ia_hi)?;
        let ksz = tr.u(t.index_size);
        let off = e(tr.b.i_mul(u, None, k, ksz))?;
        let off = e(tr.b.u_convert(u64t, None, off))?;
        let a = e(tr.b.i_add(u64t, None, base, off))?;
        let m4 = tr.u64c(!3u64);
        // (Threads past the threadgroup's input control points read the first index: past the
        // last patch the index buffer may end at an unmapped page, a GPU fault.)
        let inb = e(tr.b.u_less_than(b, None, idx, ls_n))?;
        let a = e(tr.b.select(u64t, None, inb, a, base))?;
        let a4 = e(tr.b.bitwise_and(u64t, None, a, m4))?;
        let (ptr, _) = global::guest_ptr(tr, a4, u)?;
        let (ma, ops) = access::aligned(4);
        let word = e(tr.b.load(u, None, ptr, ma, ops))?;
        if t.index_size == 2 {
            let k3 = tr.u64c(3);
            let lowb = e(tr.b.bitwise_and(u64t, None, a, k3))?;
            let lowb = e(tr.b.u_convert(u, None, lowb))?;
            let sh = e(tr.b.i_mul(u, None, lowb, k8))?;
            let k16 = tr.u(16);
            e(tr.b.bit_field_u_extract(u, None, word, sh, k16))?
        } else {
            word
        }
    } else {
        k
    };
    let vid = e(tr.b.i_add(u, None, vid, base_vertex))?;
    tr.set_vreg_raw(2, vid)?;
    tr.set_vreg_raw(3, idx)?;
    tr.set_vreg_raw(4, z)?;
    tr.set_vreg_raw(5, instance)?;
    Ok(())
}

/// What the domain pass's ring says of patch `pi`: whether the tessellator keeps it, and the cells
/// it has along u and v (with a grid, `Tess::side` above 1). None: the ring is not read (`Tess::cull`).
fn tess_patch_cells(tr: &mut T, t: crate::translate::tess::Tess, pi: Word) -> R<Option<(Word, Option<[Word; 2]>)>> {
    if !t.cull {
        return Ok(None);
    }
    let (u, b, f) = (tr.t.u32, tr.t.bool_, tr.t.f32);
    let side = t.side();
    // (The ring's address / 256.)
    let ring = tess_param(tr, t, 1)?;
    let u64t = tr.t.u64;
    let ring = e(tr.b.u_convert(u64t, None, ring))?;
    let k8 = tr.u(8);
    let base = e(tr.b.shift_left_logical(u64t, None, ring, k8))?;
    let kb = tr.u(t.tf_bytes);
    let off = e(tr.b.i_mul(u, None, pi, kb))?;
    let off = e(tr.b.u_convert(u64t, None, off))?;
    let rec = e(tr.b.i_add(u64t, None, base, off))?;
    let zero = tr.f(0.0);
    let outer = t.outer_factors();
    let mut factors = Vec::new();
    // (A quad's record: the edges u = 0, v = 0, u = 1, v = 1, then the inside along u and v.)
    for k in 0..outer + if side > 1 { 2 } else { 0 } {
        let ko = tr.u64c(4 * k as u64);
        let a = e(tr.b.i_add(u64t, None, rec, ko))?;
        let (ptr, _) = global::guest_ptr(tr, a, u)?;
        let (ma, ops) = access::aligned(4);
        let w = e(tr.b.load(u, None, ptr, ma, ops))?;
        factors.push(e(tr.b.bitcast(f, None, w))?);
    }
    let mut kept: Option<Word> = None;
    for &w in &factors[..outer as usize] {
        // (Ordered: a NaN discards too.)
        let on = e(tr.b.f_ord_greater_than(b, None, w, zero))?;
        kept = Some(match kept {
            Some(p) => e(tr.b.logical_and(b, None, p, on))?,
            None => on,
        });
    }
    let kept = kept.ok_or("a patch without outer factors")?;
    if side <= 1 {
        return Ok(Some((kept, None)));
    }
    let (one, most) = (tr.f(1.0), tr.f(side as f32));
    let mut sides = [0; 2];
    // Along u: the edges v = 0 and v = 1 and the inside's first; along v the others.
    for (d, [x, y, z]) in [[1, 3, 4], [0, 2, 5]].into_iter().enumerate() {
        let op = |tr: &mut T, op: rspirv::spirv::GlslStd450Op, a: &[Word]| e(tr.b.ext_inst(f, None, tr.glsl, op as u32, a.iter().map(|&w| Operand::IdRef(w)).collect::<Vec<_>>()));
        use rspirv::spirv::GlslStd450Op as GLOp;
        let m = op(tr, GLOp::NMax, &[factors[x], factors[y]])?;
        let m = op(tr, GLOp::NMax, &[m, factors[z]])?;
        let m = op(tr, GLOp::Ceil, &[m])?;
        let m = op(tr, GLOp::NClamp, &[m, one, most])?;
        sides[d] = e(tr.b.convert_f_to_u(u, None, m))?;
    }
    Ok(Some((kept, Some(sides))))
}

/// The triangles of a domain pass's subgroup (`Spec::ngg_mesh`): of the `n` from the draw's vertex
/// `first` on, which lie in one patch (`Tess::subgroup`), those the patch has. Its cells are
/// numbered without gaps (`tess_ds_inputs`), so they are the subgroup's first ones. The tessellator
/// gives the geometry stage no others: one that records its triangles must not see points without
/// area in the place of the cells a patch does not have.
fn tess_subgroup(tr: &mut T, t: crate::translate::tess::Tess, first: Word, n: Word) -> R<Word> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let kv = tr.u(t.verts_per_patch());
    let pi = e(tr.b.u_div(u, None, first, kv))?;
    let Some((kept, sides)) = tess_patch_cells(tr, t, pi)? else { return Ok(n) };
    let (z, k2, k3) = (tr.u(0), tr.u(2), tr.u(3));
    let own = match sides {
        Some([nu, nv]) => {
            let cells = e(tr.b.i_mul(u, None, nu, nv))?;
            e(tr.b.i_mul(u, None, cells, k2))?
        }
        None => tr.u(t.verts_per_patch() / 3),
    };
    let own = e(tr.b.select(u, None, kept, own, z))?;
    let from = e(tr.b.u_mod(u, None, first, kv))?;
    let from = e(tr.b.u_div(u, None, from, k3))?;
    let left = e(tr.b.i_sub(u, None, own, from))?;
    let none = e(tr.b.u_greater_than_equal(b, None, from, own))?;
    let left = e(tr.b.select(u, None, none, z, left))?;
    e(tr.b.ext_inst(u, None, tr.glsl, rspirv::spirv::GlslStd450Op::UMin as u32, [Operand::IdRef(left), Operand::IdRef(n)]))
}

/// `Spec::tess` DS pass ([`crate::translate::tess`]): the domain stage's registers for vertex
/// `vid` of the pass's triangle list (patch `vid / verts_per_patch`, its corner the rest), from
/// the pass's first patch (its parameter SGPR): v5/v6 = (u, v), v7 = the patch's relative id in
/// its threadgroup, v8 = patch id, s4 = the threadgroup's off-chip slot. `thread`: of a mesh
/// stage's subgroup, whose first vertex is `vid`, this one is for vertex `vid + thread`; its patch
/// is the subgroup's for every thread, also those without a vertex (s4 is the wave's).
pub(super) fn tess_ds_inputs(tr: &mut T, vid: Word, thread: Option<Word>, t: crate::translate::tess::Tess) -> R<()> {
    let (u, b, f) = (tr.t.u32, tr.t.bool_, tr.t.f32);
    let first = tess_param(tr, t, 0)?;
    let kv = tr.u(t.verts_per_patch());
    let pi = e(tr.b.u_div(u, None, vid, kv))?;
    let mut c = e(tr.b.u_mod(u, None, vid, kv))?;
    if let Some(k) = thread {
        c = e(tr.b.i_add(u, None, c, k))?;
    }
    // The cell of the patch's grid and the corner in it.
    let side = t.side();
    let (cell, c) = if side > 1 {
        let k6 = tr.u(6);
        (Some(e(tr.b.u_div(u, None, c, k6))?), e(tr.b.u_mod(u, None, c, k6))?)
    } else {
        (None, c)
    };
    // The cells (column, row) and how many a side the patch has, with a grid.
    let mut grid: Option<[Word; 4]> = None;
    // (A patch the hull stage discarded, or a cell past the patch's own: all its vertices at one
    // corner, triangles without area.)
    let c = match tess_patch_cells(tr, t, pi)? {
        Some((mut kept, sides)) => {
            if let (Some(cell), Some([nu, nv])) = (cell, sides) {
                // (A subgroup's: the patch's own cells in a row, `tess_subgroup`.)
                let row_of = if thread.is_some() { nu } else { tr.u(side) };
                let at = [e(tr.b.u_mod(u, None, cell, row_of))?, e(tr.b.u_div(u, None, cell, row_of))?];
                for (at, n) in at.into_iter().zip([nu, nv]) {
                    let own = e(tr.b.u_less_than(b, None, at, n))?;
                    kept = e(tr.b.logical_and(b, None, kept, own))?;
                }
                grid = Some([at[0], at[1], nu, nv]);
            }
            let z = tr.u(0);
            // (Its cell too: all of them at the patch's first corner.)
            if let Some(g) = &mut grid {
                for w in &mut g[..2] {
                    *w = e(tr.b.select(u, None, kept, *w, z))?;
                }
            }
            e(tr.b.select(u, None, kept, c, z))?
        }
        None => c,
    };
    let corners = t.corners();
    let (mut cu, mut cv) = (tr.f(corners[0].0), tr.f(corners[0].1));
    for (k, &(x, y)) in corners.iter().enumerate().skip(1) {
        let kk = tr.u(k as u32);
        let is = e(tr.b.i_equal(b, None, c, kk))?;
        let fx = tr.f(x);
        let fy = tr.f(y);
        cu = e(tr.b.select(f, None, is, fx, cu))?;
        cv = e(tr.b.select(f, None, is, fy, cv))?;
    }
    if let Some([col, row, nu, nv]) = grid {
        // (Both cells beside a line of the grid divide the same two numbers: no gaps.)
        for (w, at, n) in [(&mut cu, col, nu), (&mut cv, row, nv)] {
            let at = e(tr.b.convert_u_to_f(f, None, at))?;
            let n = e(tr.b.convert_u_to_f(f, None, n))?;
            let sum = e(tr.b.f_add(f, None, at, *w))?;
            *w = e(tr.b.f_div(f, None, sum, n))?;
        }
    }
    let cu = tr.to_u(cu)?;
    let cv = tr.to_u(cv)?;
    tr.set_vreg_raw(5, cu)?;
    tr.set_vreg_raw(6, cv)?;
    let kppt = tr.u(t.ppt);
    let tgx = e(tr.b.u_div(u, None, pi, kppt))?;
    let rel = e(tr.b.u_mod(u, None, pi, kppt))?;
    tr.set_vreg_raw(7, rel)?;
    // (`tess::ds_first`)
    let pid = if t.instanced {
        let (mask, k16) = (tr.u(0xFFFF), tr.u(16));
        let start = e(tr.b.bitwise_and(u, None, first, mask))?;
        let n = e(tr.b.shift_right_logical(u, None, first, k16))?;
        let g = e(tr.b.i_add(u, None, start, pi))?;
        e(tr.b.u_mod(u, None, g, n))?
    } else {
        e(tr.b.i_add(u, None, first, pi))?
    };
    tr.set_vreg_raw(8, pid)?;
    let ks = tr.u(t.slot_log2);
    let s4 = e(tr.b.shift_left_logical(u, None, tgx, ks))?;
    tr.set_sreg(4, s4)
}

// ---------------------------------------------------------------------------
// Raw buffer access
