//! Exports (EXP): positions, parameters, colours, depth.

use super::*;

/// Whether a program of `stage` cannot have an export to target `tgt`: colours and depth (0 to 8)
/// are a pixel program's, positions, primitives and parameters (12 and up) a vertex program's.
fn wrong_stage(stage: Stage, tgt: u32) -> bool {
    match stage {
        Stage::Fragment => tgt >= 12,
        Stage::Vertex => tgt <= 8,
        Stage::Compute => false,
    }
}

/// Whether the program's exports are those of `stage`.
pub fn exports_fit(code: &[Inst], stage: Stage) -> bool {
    !code.iter().any(|i| i.name() == Some("exp") && wrong_stage(stage, i.exp_target()))
}

pub fn export(tr: &mut T, ins: &Inst) -> R<()> {
    let tgt = ins.exp_target();
    // Another stage's program (a title loads new code over a program's address, and registers name
    // it for the wrong stage): no module is made of it. A position written by a fragment stage ended
    // the process inside a driver's compiler.
    if wrong_stage(tr.spec.stage, tgt) {
        return Err(format!("{:#x}: export to target {tgt} in a {:?} stage: another stage's program", ins.pc, tr.spec.stage));
    }
    let en = ins.exp_en();
    let f = tr.t.f32;
    let mut vals = Vec::new();
    for k in 0..4 {
        let v = tr.vreg(ins.exp_src(k) as u32)?;
        vals.push(v);
    }
    let act = tr.active()?;
    // Kill inactive fragments at the valid-mask export. (Not in a probed program: what a discarded
    // fragment computed is often the question, `Spec::probe`.)
    if tr.spec.stage == Stage::Fragment && ins.exp_vm() && tr.probe_var.is_none() {
        let nact = e(tr.b.logical_not(tr.t.bool_, None, act))?;
        let merge = tr.b.id();
        let kill = tr.b.id();
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(nact, kill, merge, []))?;
        e(tr.b.begin_block(Some(kill)))?;
        if crate::translate::pops_ordered(tr) {
            // In an ordered critical section (`pops_ordered`) the fragment must reach the section's
            // end at the return: it is demoted (its outputs and stores dropped) and runs on, not
            // killed. (rspirv's demote ends its block; the instruction does not, so it goes in raw.)
            tr.b.extension("SPV_EXT_demote_to_helper_invocation");
            tr.b.capability(spirv::Capability::DemoteToHelperInvocation);
            let demote = rspirv::dr::Instruction::new(spirv::Op::DemoteToHelperInvocation, None, None, vec![]);
            ok(tr.b.insert_into_block(rspirv::dr::InsertPoint::End, demote))?;
            ok(tr.b.branch(merge))?;
        } else {
            ok(tr.b.kill())?;
        }
        e(tr.b.begin_block(Some(merge)))?;
    }
    match tgt {
        0..=7 => {
            let mrt = tr.spec.mrt[tgt as usize];
            // (The outputs are packed; the target's number is the Location: `MrtSpec::targets`.)
            let Some(loc) = mrt.target(tgt as u8).map(|t| t as u32) else { return Ok(()) };
            let comps: Vec<Word> = if ins.exp_compr() {
                let mut c = Vec::new();
                for &w in vals.iter().take(2) {
                    let op = match mrt.export_format {
                        5 => Some(GLOp::UnpackUnorm2x16),
                        6 => Some(GLOp::UnpackSnorm2x16),
                        7 | 8 => None,
                        _ => Some(GLOp::UnpackHalf2x16),
                    };
                    if let Some(op) = op {
                        let v = tr.glsl1(tr.t.v2f, op, w)?;
                        c.push(e(tr.b.composite_extract(f, None, v, [0]))?);
                        c.push(e(tr.b.composite_extract(f, None, v, [1]))?);
                    } else {
                        let u = tr.t.u32;
                        let z = tr.u(0);
                        let k16 = tr.u(16);
                        let (lo, hi) = if mrt.export_format == 8 {
                            (e(tr.b.bit_field_s_extract(u, None, w, z, k16))?, e(tr.b.bit_field_s_extract(u, None, w, k16, k16))?)
                        } else {
                            (e(tr.b.bit_field_u_extract(u, None, w, z, k16))?, e(tr.b.bit_field_u_extract(u, None, w, k16, k16))?)
                        };
                        c.push(tr.to_f(lo)?);
                        c.push(tr.to_f(hi)?);
                    }
                }
                c
            } else {
                let mut c = Vec::new();
                for v in vals.iter().take(4) {
                    c.push(tr.to_f(*v)?);
                }
                c
            };
            // (MRT1 as target 0's second blend source: location 0, index 1, no target of its own.)
            let source1 = tgt == 1 && mrt.source1();
            let (ty, var) = match tr.out_mrt.get(&tgt) {
                Some(&x) => x,
                None => {
                    let ty = mrt_type(tr, mrt);
                    let v = if source1 { tr.output_indexed(ty, 0, 1) } else { tr.output(ty, None, Some(loc)) };
                    tr.out_mrt.insert(tgt, (ty, v));
                    (ty, v)
                }
            };
            if !source1 {
                tr.mrt_mask |= 1 << loc;
            }
            // Target 0's blend reads source 1, and no MRT1 export came first: zeros there until one
            // does (a program that exports none leaves the hardware's second source undefined; the
            // host refuses a pipeline without the output).
            if tgt == 0 && tr.spec.mrt[1].source1() && !tr.out_mrt.contains_key(&1) {
                let ty1 = mrt_type(tr, tr.spec.mrt[1]);
                let v1 = tr.output_indexed(ty1, 0, 1);
                tr.out_mrt.insert(1, (ty1, v1));
                let z = if ty1 == tr.t.v4f { tr.f(0.0) } else if ty1 == tr.t.v4i { tr.i(0) } else { tr.u(0) };
                let zv = e(tr.b.composite_construct(ty1, None, [z, z, z, z]))?;
                ok(tr.b.store(v1, zv, None, []))?;
            }
            let mut cs = Vec::new();
            for c in comps {
                cs.push(if ty == tr.t.v4f {
                    c
                } else {
                    let u = tr.to_u(c)?;
                    if ty == tr.t.v4i { tr.to_i(u)? } else { u }
                });
            }
            while cs.len() < 4 {
                cs.push(if ty == tr.t.v4f { tr.f(0.0) } else if ty == tr.t.v4i { tr.i(0) } else { tr.u(0) });
            }
            // The target's channel order (COMP_SWAP, a host format holding the layout's
            // components in another order): output channel c takes export component perm[c].
            if mrt.swizzle != 0 {
                let p = mrt.perm();
                cs = p.iter().map(|&k| cs[k as usize]).collect();
            }
            let mut v = e(tr.b.composite_construct(ty, None, cs))?;
            if let Some(pv) = tr.probe_var {
                let pu = e(tr.b.load(tr.t.u32, None, pv, None, []))?;
                v = if ty == tr.t.v4f {
                    let pf = tr.to_f(pu)?;
                    let one = tr.f(1.0);
                    e(tr.b.composite_construct(ty, None, [pf, pf, pf, one]))?
                } else {
                    // Integer targets: the raw bits in every channel.
                    let pc = if ty == tr.t.v4i { tr.to_i(pu)? } else { pu };
                    e(tr.b.composite_construct(ty, None, [pc, pc, pc, pc]))?
                };
            }
            if tr.probe_var.is_some() {
                ok(tr.b.store(var, v, None, []))?;
            } else {
                tr.guarded(act, &mut |tr| ok(tr.b.store(var, v, None, [])))?;
            }
        }
        8 => {
            if en & 1 != 0 {
                let var = match tr.out_depth {
                    Some(v) => v,
                    None => {
                        let v = tr.output(f, Some(BuiltIn::FragDepth), None);
                        tr.out_depth = Some(v);
                        v
                    }
                };
                let d = tr.to_f(vals[0])?;
                tr.guarded(act, &mut |tr| ok(tr.b.store(var, d, None, [])))?;
            }
            if en & 0xE != 0 {
                tr.warn("mrtz stencil/sample-mask export ignored".into());
            }
        }
        // `Spec::ngg_mesh`: the primitive (vertex indices in [8:0], [18:10], [28:20], bit 31
        // null), kept for the mesh stage's output.
        20 if tr.ngg.is_some() => {
            let prim = tr.ngg.unwrap()[1];
            let v = vals[0];
            tr.guarded(act, &mut |tr| ok(tr.b.store(prim, v, None, [])))?;
        }
        9 | 20 => {} // null; NGG primitive export
        12 => {
            let var = match tr.out_pos {
                Some(v) => v,
                None => {
                    let v = tr.output(tr.t.v4f, Some(BuiltIn::Position), None);
                    // Passes that test depth EQUAL against a prepass need
                    // bit-identical positions from separately built pipelines.
                    tr.b.decorate(v, spirv::Decoration::Invariant, []);
                    tr.out_pos = Some(v);
                    v
                }
            };
            let mut cs = Vec::new();
            for v in vals.iter() {
                cs.push(tr.to_f(*v)?);
            }
            // A position with a NaN or infinite component: the console's
            // clipper discards the primitive (the D3D rule), which the
            // title's instancing relies on: a draw covers a fixed number of
            // instance slots, the unused ones zero records whose vertices
            // come out NaN (a zero-length normal normalized). Vulkan leaves
            // such primitives undefined, and the RTX driver drew them as
            // plant-shaped streaks across the view (the tutorial's opening
            // tunnel). Such a vertex goes to one point outside the clip
            // volume (z < 0) instead: a primitive with all three there is
            // dropped.
            // The test reads the bits (`alu::nonfinite_bits`): `OpIsNan` / `OpIsInf` may be
            // folded to false by a driver free to assume no NaNs, as the RTX 50 series did
            // before the modules declared NaN preservation there (0.1.4).
            let bt = tr.t.bool_;
            let mut bad = tr.bool_c(false);
            for &c in &cs {
                let ni = crate::translate::alu::nonfinite_bits(tr, c)?;
                bad = e(tr.b.logical_or(bt, None, bad, ni))?;
            }
            // Diagnosis (`Spec::outlier`): finite positions counted in the program's census
            // slots: beyond the threshold (|x|, |y| or |w|) under the code hash, and with |w|
            // under 1e-4 (points at or near infinity, all-zero ones too) under the hash with its
            // lowest bit flipped.
            if let (Some((tbits, tag)), Some(buf)) = (tr.spec.outlier, tr.dump_buf) {
                let f = tr.t.f32;
                let u = tr.t.u32;
                let ax = tr.glsl1(f, GLOp::FAbs, cs[0])?;
                let ay = tr.glsl1(f, GLOp::FAbs, cs[1])?;
                let aw = tr.glsl1(f, GLOp::FAbs, cs[3])?;
                let m1 = tr.glsl2(f, GLOp::FMax, ax, ay)?;
                let m = tr.glsl2(f, GLOp::FMax, m1, aw)?;
                let t = tr.f(f32::from_bits(tbits));
                let over = e(tr.b.f_ord_greater_than(bt, None, m, t))?;
                let tiny = tr.f(1.0e-4);
                let wz = e(tr.b.f_ord_less_than(bt, None, aw, tiny))?;
                let fin = e(tr.b.logical_not(bt, None, bad))?;
                let live = e(tr.b.logical_and(bt, None, fin, act))?;
                let mu = tr.to_u(m)?;
                let mut raw = Vec::with_capacity(6);
                for &c in &cs {
                    raw.push(tr.to_u(c)?);
                }
                // (The first two user-data SGPRs: which draw, e.g. its vertex buffer's address;
                // `DS_VS_OUTLIER_REGS`: the registers named there, at the export.)
                match crate::translate::outlier_regs() {
                    Some(regs) => {
                        for &(v, k) in regs {
                            raw.push(if v { tr.vreg(k)? } else { tr.sreg(k)? });
                        }
                    }
                    None => {
                        let ub = tr.spec.user_base as u32;
                        raw.push(tr.sreg(ub)?);
                        raw.push(tr.sreg(ub + 1)?);
                    }
                }
                for (class_tag, c) in [(tag, over), (tag ^ 1, wz)] {
                    let cond = e(tr.b.logical_and(bt, None, c, live))?;
                    let base = crate::translate::outlier_slot(class_tag) * crate::translate::OUTLIER_STRIDE;
                    tr.guarded(cond, &mut |tr| {
                        let z = tr.u(0);
                        let at = |tr: &mut T, k: u32| -> R<Word> {
                            let i = tr.u(base + k);
                            e(tr.b.access_chain(tr.t.sb_u32, None, buf, [z, i]))
                        };
                        let p0 = at(tr, 0)?;
                        let lo = tr.u(class_tag as u32);
                        ok(tr.b.store(p0, lo, None, []))?;
                        let p1 = at(tr, 1)?;
                        let hi = tr.u((class_tag >> 32) as u32);
                        ok(tr.b.store(p1, hi, None, []))?;
                        let scope = tr.u(spirv::Scope::Device as u32);
                        let sem = tr.u(0);
                        let one = tr.u(1);
                        let p2 = at(tr, 2)?;
                        e(tr.b.atomic_i_add(u, None, p2, scope, sem, one))?;
                        let p3 = at(tr, 3)?;
                        e(tr.b.atomic_u_max(u, None, p3, scope, sem, mu))?;
                        for (k, &v) in raw.iter().enumerate() {
                            let p = at(tr, 4 + k as u32)?;
                            ok(tr.b.store(p, v, None, []))?;
                        }
                        Ok(())
                    })?;
                }
            }
            // The console's window transform where the host's differs (`Spec::pos_xform`).
            let x = tr.spec.pos_xform;
            if x != 0 {
                let f = tr.t.f32;
                let w = cs[3];
                if x & crate::translate::POS_SCREEN != 0 {
                    let k = tr.f(2.0 / crate::translate::SCREEN_EXTENT);
                    for c in cs.iter_mut().take(2) {
                        let s = e(tr.b.f_mul(f, None, *c, k))?;
                        *c = if x & crate::translate::POS_XY_RAW != 0 {
                            let one = tr.f(1.0);
                            let n = e(tr.b.f_sub(f, None, s, one))?;
                            e(tr.b.f_mul(f, None, n, w))?
                        } else {
                            e(tr.b.f_sub(f, None, s, w))?
                        };
                    }
                } else if x & crate::translate::POS_NEG_X != 0 {
                    cs[0] = e(tr.b.f_negate(f, None, cs[0]))?;
                }
                if x & crate::translate::POS_Z_RAW != 0 {
                    cs[2] = e(tr.b.f_mul(f, None, cs[2], w))?;
                }
                if x & crate::translate::POS_GL_Z != 0 {
                    let half = tr.f(0.5);
                    let s = e(tr.b.f_add(f, None, cs[2], w))?;
                    cs[2] = e(tr.b.f_mul(f, None, s, half))?;
                }
            }
            for (k, c) in cs.iter_mut().enumerate() {
                let o = tr.f([0.0, 0.0, -1.0, 1.0][k]);
                *c = e(tr.b.select(tr.t.f32, None, bad, o, *c))?;
            }
            let p = e(tr.b.composite_construct(tr.t.v4f, None, cs))?;
            ok(tr.b.store(var, p, None, []))?;
        }
        13..=15 => {
            let x = tr.spec.pos_xform;
            if tgt == 13 && x & crate::translate::POS_LAYER != 0 {
                // The miscellaneous vector: the layer in the third word's bits [10:0].
                if en >> 2 & 1 != 0 {
                    let var = match tr.out_layer {
                        Some(v) => v,
                        None => {
                            let v = tr.output(tr.t.u32, Some(BuiltIn::Layer), None);
                            tr.out_layer = Some(v);
                            v
                        }
                    };
                    let mask = tr.u(0x7FF);
                    let z = tr.u(0);
                    let l = e(tr.b.bitwise_and(tr.t.u32, None, vals[2], mask))?;
                    let l = e(tr.b.select(tr.t.u32, None, act, l, z))?;
                    ok(tr.b.store(var, l, None, []))?;
                }
                return Ok(());
            }
            let Some(first) = crate::translate::clip_export(x, tgt - 12) else {
                tr.warn(format!("export to pos{} ignored", tgt - 12));
                return Ok(());
            };
            for (k, (cap, builtin)) in [(spirv::Capability::ClipDistance, BuiltIn::ClipDistance), (spirv::Capability::CullDistance, BuiltIn::CullDistance)].into_iter().enumerate() {
                let used = x >> (8 + 8 * k) & 0xFF;
                if used == 0 {
                    continue;
                }
                let var = match tr.out_clip[k] {
                    Some(v) => v,
                    None => {
                        tr.b.capability(cap);
                        let n = tr.u(used.count_ones());
                        let ty = tr.b.type_array(f, n);
                        let v = tr.output(ty, Some(builtin), None);
                        tr.out_clip[k] = Some(v);
                        v
                    }
                };
                for c in 0..4 {
                    let d = first + c;
                    if used >> d & 1 == 0 {
                        continue;
                    }
                    // (A thread without a vertex: dropped, as its position is. A component left
                    // out of the export: nothing cut.)
                    let v = if en >> c & 1 != 0 { tr.to_f(vals[c as usize])? } else { tr.f(0.0) };
                    let out = tr.f(-1.0);
                    let v = e(tr.b.select(f, None, act, v, out))?;
                    let i = tr.u((used & ((1 << d) - 1)).count_ones());
                    let pt = tr.b.type_pointer(None, spirv::StorageClass::Output, f);
                    let p = e(tr.b.access_chain(pt, None, var, [i]))?;
                    ok(tr.b.store(p, v, None, []))?;
                }
            }
        }
        32..=63 => {
            let p = tgt - 32;
            let var = match tr.out_params.get(&p) {
                Some(&v) => v,
                None => {
                    let v = tr.output(tr.t.v4f, None, Some(p));
                    tr.out_params.insert(p, v);
                    v
                }
            };
            tr.params = tr.params.max(p + 1);
            let mut cs = Vec::new();
            for (k, v) in vals.iter().enumerate() {
                // Disabled channels export 0.
                cs.push(if en >> k & 1 != 0 { tr.to_f(*v)? } else { tr.f(0.0) });
            }
            let pv = e(tr.b.composite_construct(tr.t.v4f, None, cs))?;
            ok(tr.b.store(var, pv, None, []))?;
            // (`NO_PER_VERTEX`: the copy the pixel stage reads flat, `FLAT_COPY_BASE`.)
            if tr.flat_copy && p < crate::translate::FLAT_COPIES {
                let at = crate::translate::FLAT_COPY_BASE + p;
                let copy = match tr.out_params.get(&at) {
                    Some(&v) => v,
                    None => {
                        let v = tr.output(tr.t.v4f, None, Some(at));
                        tr.out_params.insert(at, v);
                        v
                    }
                };
                ok(tr.b.store(copy, pv, None, []))?;
            }
        }
        _ => tr.warn(format!("export target {tgt} ignored")),
    }
    Ok(())
}

/// The vector type of colour output `mrt`: its target's number type (`MrtSpec::num_class`).
fn mrt_type(tr: &T, mrt: crate::translate::MrtSpec) -> Word {
    match mrt.num_class() {
        1 => tr.t.v4i,
        2 => tr.t.v4u,
        _ => tr.t.v4f,
    }
}

// ---------------------------------------------------------------------------
// LDS / GDS
