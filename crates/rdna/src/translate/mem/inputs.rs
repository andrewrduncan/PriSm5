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
            let l = e(tr.b.load(tr.t.v3u, None, lid, None, []))?;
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
            let lds_dwords = ((tr.spec.cs_rsrc2 >> 15) & 0x1FF) * 128;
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
                let n = lds_dwords.min(12288);
                if n < lds_dwords {
                    tr.warn(format!("LDS of {lds_dwords} dwords clamped to {n}"));
                }
                // (32 KiB: what Metal has a workgroup, and most of the others.)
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
                let lanes = tr.spec.cs_local_size.iter().product::<u32>().max(1);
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
        }
    }
    Ok(())
}

/// `Spec::ngg_mesh`: the registers the console's NGG subgroup starts with, from the inputs the
/// mesh stage fills (`mesh::ngg_to_mesh`). Thread t of a subgroup of n input points (each its own
/// primitive and vertex): s2 = GS_TG_INFO (n vertices in [20:12], n primitives in [30:22]), s3 =
/// merged wave info (this wave's ES and GS threads in [7:0] and [15:8], the wave in [27:24], the
/// subgroup's waves in [31:28]), v0 = the primitive's vertex (thread t's own: t), v2 = primitive
/// id, v5 = vertex index, v8 = instance. A subgroup of triangles (`mesh::NGG_TRI_THREADS`) has
/// three vertices a primitive: v0 and v1 hold the offsets of the primitive's.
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
    let w = if tr.spec.wave64 { 64 } else { 32 };
    // (A subgroup of triangles, `mesh::NGG_TRI_THREADS`: its primitives counted apart from its
    // vertices, and the thread's own inputs as the entry assembled them.)
    let tris = tr.spec.cs_local_size[0] == crate::translate::mesh::NGG_TRI_THREADS;
    let tri = if tris { Some([word(tr, 3)?, word(tr, 4)?, word(tr, 5)?, word(tr, 6)?]) } else { None };
    let waves = tr.spec.cs_local_size[0] / w;
    let kw_shift = tr.u(w.trailing_zeros());
    let wave = e(tr.b.shift_right_logical(u, None, idx, kw_shift))?;
    let kw = tr.u(w);
    let wave_base = e(tr.b.i_mul(u, None, wave, kw))?;
    // This wave's threads with a point: clamp(n - wave * w, 0, w).
    let z = tr.u(0);
    let here = |tr: &mut T, n: Word| -> R<Word> {
        let left = e(tr.b.i_sub(u, None, n, wave_base))?;
        let past = e(tr.b.u_greater_than_equal(tr.t.bool_, None, wave_base, n))?;
        let left = e(tr.b.ext_inst(u, None, tr.glsl, rspirv::spirv::GlslStd450Op::UMin as u32, [Operand::IdRef(left), Operand::IdRef(kw)]))?;
        e(tr.b.select(u, None, past, z, left))
    };
    let es = here(tr, n)?;
    let gs = match tri {
        Some([prims, ..]) => here(tr, prims)?,
        None => es,
    };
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
    let nv = e(tr.b.shift_left_logical(u, None, n, k12))?;
    let np = e(tr.b.shift_left_logical(u, None, tri.map_or(n, |t| t[0]), k22))?;
    let s2 = e(tr.b.bitwise_or(u, None, nv, np))?;
    tr.set_sreg(2, s2)?;
    for k in [1, 3, 4, 6, 7] {
        tr.set_vreg_raw(k, z)?;
    }
    let vid = match tri {
        // (`first` is the thread's vertex index itself.)
        Some([_, v0, v1, prim]) => {
            tr.set_vreg_raw(0, v0)?;
            tr.set_vreg_raw(1, v1)?;
            tr.set_vreg_raw(2, prim)?;
            first
        }
        None => {
            tr.set_vreg_raw(0, idx)?;
            tr.set_vreg_raw(2, idx)?;
            e(tr.b.i_add(u, None, first, idx))?
        }
    };
    tr.set_vreg_raw(5, vid)?;
    tr.set_vreg_raw(8, inst)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Raw buffer access
