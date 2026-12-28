//! Buffer instructions (MUBUF, MTBUF).

use super::*;

/// Byte address (relative to the binding) of a MUBUF/MTBUF access.
pub(super) fn buffer_addr(tr: &mut T, ins: &Inst, r: usize) -> R<Word> {
    let u = tr.t.u32;
    let mut addr = tr.u(ins.buf_offset());
    let mut vreg = ins.buf_vaddr() as u32;
    let mut in_range = None;
    let rt = tr.rt_vsharp.filter(|v| v.r == r);
    if ins.buf_idxen() {
        let idx = tr.vreg(vreg)?;
        vreg += 1;
        let st = match rt {
            Some(v) => v.stride,
            None => tr.res_info(r, 1)?,
        };
        let m = e(tr.b.i_mul(u, None, idx, st))?;
        addr = e(tr.b.i_add(u, None, addr, m))?;
        // Structured buffers check the index before scaling it (an index at
        // or beyond NUM_RECORDS reads 0): titles store flags in the high
        // bits of indices, and the 32-bit product could wrap back into the
        // bound range.
        let limit = match rt {
            Some(v) => v.limit,
            None => tr.res_info(r, 3)?,
        };
        in_range = Some(e(tr.b.u_less_than(tr.t.bool_, None, idx, limit))?);
    }
    if ins.buf_offen() {
        let off = tr.vreg(vreg)?;
        addr = e(tr.b.i_add(u, None, addr, off))?;
    }
    let so = tr.operand(ins, ins.buf_soffset())?;
    addr = e(tr.b.i_add(u, None, addr, so))?;
    if rt.is_none() {
        let index = if ins.buf_idxen() { Some(tr.vreg(ins.buf_vaddr() as u32)?) } else { None };
        if let Some(own) = own_range(tr, r, ins.buf_srsrc() as u32, index, addr)? {
            in_range = Some(match in_range {
                Some(ok) => e(tr.b.logical_and(tr.t.bool_, None, ok, own))?,
                None => own,
            });
        }
    }
    // A GPU-resolved resource's offsets are from its V#'s base.
    let bias = match rt {
        Some(v) => v.bias,
        None => tr.res_info(r, 0)?,
    };
    let addr = e(tr.b.i_add(u, None, addr, bias))?;
    // A V# the program picked: stores through another than the one bound go nowhere.
    if let Some(at) = crate::translate::picked_info_offset(&tr.plan, r) {
        for (k, mask) in [(0, u32::MAX), (1, 0xFFFF)] {
            let bound = tr.sgpr_data(at + k)?;
            let own = tr.sreg(ins.buf_srsrc() as u32 + k)?;
            let x = e(tr.b.bitwise_xor(u, None, bound, own))?;
            let m = tr.u(mask);
            let x = e(tr.b.bitwise_and(u, None, x, m))?;
            let z = tr.u(0);
            let same = e(tr.b.i_equal(tr.t.bool_, None, x, z))?;
            in_range = Some(match in_range {
                Some(ok) => e(tr.b.logical_and(tr.t.bool_, None, ok, same))?,
                None => same,
            });
        }
    }
    match in_range {
        // Beyond every bound range: robust access reads 0, drops writes.
        Some(ok) => {
            let out = tr.u(0xFFFF_FFF0);
            e(tr.b.select(u, None, ok, addr, out))
        }
        None => Ok(addr),
    }
}

/// Whether an access at byte `at` of buffer `r` (its lane's `index` in that, for one with an index)
/// lies inside the length in the program's registers (the V# at `sr`), for a buffer whose length
/// the runtime left to the program (`Resource::open`): it is bound with more than that
/// (`shaders::open_records`), and behind the buffer's end lies other data. GTA VI unpacks its
/// streamed ray tracing trees in a pool, one beside the other, and an access past NUM_RECORDS is
/// to do nothing there. None: the range bound is the buffer's own, or the V# checks nothing.
pub(super) fn own_range(tr: &mut T, r: usize, sr: u32, index: Option<Word>, at: Word) -> R<Option<Word>> {
    let res = &tr.plan.resources[r];
    if !res.open || res.runtime {
        return Ok(None);
    }
    // OOB_SELECT (word 3 bits 28-29; `open_lengths` leaves word 3 a constant): 2 checks nothing,
    // 0 and 1 the index of a structured buffer.
    let how = match res.dwords.get(3) {
        Some(crate::analysis::Prov::Const(w)) => bits(*w, 28, 2),
        _ => 0,
    };
    if how == 2 {
        return Ok(None);
    }
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let records = tr.sreg(sr + 2)?;
    let (stride, zero, one) = (tr.res_info(r, 1)?, tr.u(0), tr.u(1));
    let strided = e(tr.b.i_not_equal(b, None, stride, zero))?;
    let by = e(tr.b.select(u, None, strided, stride, one))?;
    let mut record = e(tr.b.u_div(u, None, at, by))?;
    if let (Some(i), true) = (index, how < 2) {
        record = e(tr.b.select(u, None, strided, i, record))?;
    }
    Ok(Some(e(tr.b.u_less_than(b, None, record, records))?))
}

pub fn buffer(tr: &mut T, ins: &Inst) -> R<()> {
    // (glc loads: coherent across workgroups, `T::volatile_loads`.)
    tr.volatile_loads = ins.glc();
    let r = buffer_inner(tr, ins);
    tr.volatile_loads = false;
    r
}

pub(super) fn buffer_inner(tr: &mut T, ins: &Inst) -> R<()> {
    let name = ins.name().unwrap_or("");
    let Some(&(r, _)) = tr.plan.inst_res.get(&ins.pc) else { return Err(format!("{:#x}: buffer op without resource", ins.pc)) };
    if name.starts_with("buffer_gl") {
        return Ok(()); // cache invalidations
    }
    // (MTBUF has no LDS bit: its word 0 bits 16-18 are the opcode.)
    let (lds, tfe) = (ins.enc == Enc::Mubuf && bits(ins.w0, 16, 1) != 0, bits(ins.w1, 23, 1) != 0);
    let load = name.contains("_load_");
    if (lds || tfe) && !load {
        tr.warn(format!("{:#x}: {name} with lds/tfe unsupported", ins.pc));
    }
    if lds && load {
        return buffer_load_lds(tr, ins);
    }
    buffer_access(tr, ins, r, name)?;
    // TFE: one more VGPR after the data holds the fetch's status; buffers are never sparse
    // here, so it is 0 (no fault).
    if tfe && load {
        if let Some(n) = buffer_load_vgprs(name) {
            let z = tr.u(0);
            tr.set_vreg(ins.vdst() as u32 + n, z)?;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn load_dwords_for_test(name: &str) -> Option<u32> {
    buffer_load_vgprs(name)
}

/// Data VGPRs a buffer load writes (without TFE's status VGPR).
pub(super) fn buffer_load_vgprs(name: &str) -> Option<u32> {
    let n = name.trim_start_matches('t');
    Some(if let Some(c) = n.strip_prefix("buffer_load_format_d16_") {
        match c {
            "x" | "xy" | "hi_x" => 1,
            "xyz" | "xyzw" => 2,
            _ => return None,
        }
    } else if let Some(c) = n.strip_prefix("buffer_load_format_") {
        c.len() as u32
    } else if let Some(c) = n.strip_prefix("buffer_load_dword") {
        match c {
            "" => 1,
            "x2" => 2,
            "x3" => 3,
            "x4" => 4,
            _ => return None,
        }
    } else if n.starts_with("buffer_load_") {
        1 // ubyte, sbyte, ushort, sshort and their d16 forms
    } else {
        return None;
    })
}

/// A buffer load with LDS set: each lane's dword goes to LDS at M0 + the instruction offset +
/// lane * 4 (AMD's RDNA2 ISA reference, buffer loads to LDS), not to VGPRs. Loaded through the
/// usual path into the VDATA register, which is then restored.
pub(super) fn buffer_load_lds(tr: &mut T, ins: &Inst) -> R<()> {
    let name = ins.name().unwrap_or("");
    let Some(lds) = tr.lds else {
        tr.warn(format!("{:#x}: {name} to LDS without LDS", ins.pc));
        return Ok(());
    };
    let Some(&(r, _)) = tr.plan.inst_res.get(&ins.pc) else { return Err(format!("{:#x}: buffer op without resource", ins.pc)) };
    let u = tr.t.u32;
    let vd = ins.vdst() as u32;
    let saved = tr.vreg(vd)?;
    buffer_access(tr, ins, r, name)?;
    let val = tr.vreg(vd)?;
    tr.set_vreg_raw(vd, saved)?;
    tr.lds_order(ins.pc, true)?;
    let m0 = tr.sreg(crate::OP_M0 as u32)?;
    let lane = tr.lane()?;
    let k4 = tr.u(4);
    let t = e(tr.b.i_mul(u, None, lane, k4))?;
    let off = tr.u(ins.buf_offset());
    let a = e(tr.b.i_add(u, None, m0, off))?;
    let a = e(tr.b.i_add(u, None, a, t))?;
    let two = tr.u(2);
    let i = e(tr.b.shift_right_logical(u, None, a, two))?;
    let _ = lds;
    let p = tr.lds_ptr(i)?;
    let act = tr.active()?;
    tr.guarded(act, &mut |tr| ok(tr.b.store(p, val, None, [])))
}

pub(super) fn buffer_access(tr: &mut T, ins: &Inst, r: usize, name: &str) -> R<()> {
    let var = tr.buffers[&r];
    if gpu_resolved(tr, r) {
        let v = rt_vsharp(tr, r, ins.buf_srsrc() as u32)?;
        tr.rt_vsharp = Some(v);
    }
    let addr = buffer_addr(tr, ins, r)?;
    let (vfmt, dst_sel) = match tr.spec.resources.get(r) {
        Some(ResSpec::Buffer { format, dst_sel }) => (*format as u16, *dst_sel),
        _ => (0, 0xFAC), // identity swizzle
    };
    // (A typed buffer instruction brings its own format, and the V#'s swizzle belongs to the
    // V#'s format: tbuffer loads take the components as they are, as `emu` does. GTA VI's vertex
    // programs read their streams this way through raw V#s of swizzle (x, 0, 0, 0): swizzled,
    // every texture coordinate's y was 0, and textures were streaks along v.)
    let (fmt, dst_sel) = if ins.enc == Enc::Mtbuf { (ins.mtbuf_format() as u16, 0xFAC) } else { (vfmt, dst_sel) };
    // (`FORMAT_RT`: the V#'s word 3 names the format when the program runs.)
    if fmt == crate::translate::FORMAT_RT as u16 {
        let (run, n) = tr.rt_format_runs.get(&ins.pc).copied().unwrap_or((ins.pc, 4));
        let f = match tr.rt_formats.get(&run) {
            Some(f) => f.clone(),
            None => {
                let w3 = tr.sreg(ins.buf_srsrc() as u32 + 3)?;
                let f = rt_format(tr, w3, n)?;
                tr.rt_formats.insert(run, f.clone());
                f
            }
        };
        tr.rt_format = Some(f);
    }
    let in_run = tr.page_runs.contains_key(&ins.pc);
    // (A formatted load's dwords share one lookup of the pages they lie on.)
    let element = tr.rt_format.clone().filter(|_| !in_run && !tr.spec.pt_linear && name.starts_with("buffer_load_format_"));
    // (The address read, not the buffer's first byte: a page missing further in, or behind a hole in
    // the title's mappings, was never named, so never imported. A run's lookup reports its own.)
    if let Some(v) = tr.rt_vsharp.filter(|_| !in_run) {
        match &element {
            Some(f) => element_span(tr, v, addr, f)?,
            None => {
                let act = tr.active()?;
                check_rt_at(tr, v, addr, Some(act))?;
            }
        }
    }
    if let Some(v) = tr.rt_vsharp {
        buf_span(tr, ins, v, addr)?;
    }
    let res = mem_access(tr, ins, name.trim_start_matches('t'), r, var, addr, fmt, dst_sel);
    tr.rt_vsharp = None;
    tr.rt_span = None;
    tr.rt_format = None;
    res
}

/// Whether a formatted buffer access's register values are integers (UINT, SINT; others are
/// floats): from the instruction's format, or for a run-time format (`FORMAT_RT`) from the
/// V#'s format through the format table. A constant bool or one computed in the program.
pub(super) fn d16_int_class(tr: &mut T, rt: bool, fmt: u16) -> R<Word> {
    Ok(d16_int_class_signed(tr, rt, fmt)?.0)
}

/// (integer class, signed integer class) of a formatted buffer access (`d16_int_class`).
pub(super) fn d16_int_class_signed(tr: &mut T, rt: bool, fmt: u16) -> R<(Word, Word)> {
    if !rt {
        let num = format::gfx10(fmt).map(|f| f.num);
        let int = num.is_some_and(|n| !n.is_float());
        return Ok((tr.bool_c(int), tr.bool_c(num == Some(format::Num::Sint))));
    }
    let Some(f) = &tr.rt_format else { return Err("a run-time format access without its V#".into()) };
    Ok(f.int_class())
}

/// A register value of a formatted load as D16 data: f32 to f16 bits (as the hardware's
/// conversion rounds, `f_to_half_sat`), an integer's low 16 bits.
pub(super) fn d16_half(tr: &mut T, x: Word, int: Word) -> R<Word> {
    let u = tr.t.u32;
    let m = tr.u(0xFFFF);
    let low = e(tr.b.bitwise_and(u, None, x, m))?;
    if int == tr.bool_c(true) {
        return Ok(low);
    }
    let f = tr.to_f(x)?;
    let h = crate::translate::alu::f_to_half_sat(tr, f)?;
    if int == tr.bool_c(false) {
        return Ok(h);
    }
    e(tr.b.select(u, None, int, low, h))
}

/// The low or high half of a D16 data VGPR as the register value a formatted store takes:
/// f16 to f32 bits, integers zero- (UINT) or sign-extended (SINT).
pub(super) fn d16_widen(tr: &mut T, raw: Word, upper: bool, int: Word, signed: Word) -> R<Word> {
    let u = tr.t.u32;
    let off = tr.u(if upper { 16 } else { 0 });
    let w16 = tr.u(16);
    let zx = e(tr.b.bit_field_u_extract(u, None, raw, off, w16))?;
    let sx = e(tr.b.bit_field_s_extract(u, None, raw, off, w16))?;
    let iv = e(tr.b.select(u, None, signed, sx, zx))?;
    if int == tr.bool_c(true) {
        return Ok(iv);
    }
    let f = crate::translate::alu::half_to_f(tr, raw, upper)?;
    let fv = tr.to_u(f)?;
    if int == tr.bool_c(false) {
        return Ok(fv);
    }
    e(tr.b.select(u, None, int, iv, fv))
}

/// Shared MUBUF/GLOBAL semantics on a raw storage buffer at byte `addr`
/// (resource `r`).
#[allow(clippy::too_many_arguments)]
pub(super) fn mem_access(tr: &mut T, ins: &Inst, name: &str, r: usize, var: Word, addr: Word, fmt: u16, dst_sel: u16) -> R<()> {
    let u = tr.t.u32;
    let vd = match ins.enc {
        Enc::Global | Enc::Flat | Enc::Scratch => {
            if name.contains("_store") || name.contains("_atomic") {
                ins.flat_data() as u32
            } else {
                ins.vdst() as u32
            }
        }
        _ => ins.vdst() as u32,
    };
    let rdst = ins.vdst() as u32;
    let two = tr.u(2);
    if let Some(comps) = name.strip_prefix("buffer_load_format_") {
        // D16 (`_d16_x`.. `_d16_xyzw`, `_d16_hi_x`): the components as 16-bit halves, two per
        // VGPR from the low half up (floats as f16, integers their low 16 bits); `_hi` writes the
        // high half of one VGPR and keeps the low one.
        let (d16, hi, comps) = match comps.strip_prefix("d16_") {
            Some(c) => match c.strip_prefix("hi_") {
                Some(c) => (true, true, c),
                None => (true, false, c),
            },
            None => (false, false, comps),
        };
        let n = comps.len();
        let rt = fmt == crate::translate::FORMAT_RT as u16;
        let v = if rt {
            load_formatted_rt(tr, var, addr, n)?
        } else {
            let v = load_formatted(tr, var, addr, fmt)?;
            let float = format::gfx10(fmt).is_none_or(|f| f.num.is_float());
            apply_dst_sel(tr, v, dst_sel, float)
        };
        if d16 {
            let int = d16_int_class(tr, rt, fmt)?;
            let mut halves = Vec::new();
            for x in v.iter().take(n) {
                halves.push(d16_half(tr, *x, int)?);
            }
            let k16 = tr.u(16);
            let m = tr.u(0xFFFF);
            if hi {
                let old = tr.vreg(vd)?;
                let lo = e(tr.b.bitwise_and(u, None, old, m))?;
                let h = e(tr.b.shift_left_logical(u, None, halves[0], k16))?;
                let w = e(tr.b.bitwise_or(u, None, lo, h))?;
                return tr.set_vreg(vd, w);
            }
            return set_d16_load_results(tr, vd, &halves);
        }
        for (k, x) in v.iter().enumerate().take(n) {
            tr.set_vreg(vd + k as u32, *x)?;
        }
        return Ok(());
    }
    if let Some(comps) = name.strip_prefix("buffer_store_format_") {
        let (d16, hi, comps) = match comps.strip_prefix("d16_") {
            Some(c) => match c.strip_prefix("hi_") {
                Some(c) => (true, true, c),
                None => (true, false, c),
            },
            None => (false, false, comps),
        };
        let n = comps.len() as u32;
        let mut vals = Vec::new();
        if d16 {
            // The halves back to register values: f16 to f32, integers zero- or sign-extended.
            let rt = fmt == crate::translate::FORMAT_RT as u16;
            let (int, signed) = d16_int_class_signed(tr, rt, fmt)?;
            for k in 0..n {
                let (reg, upper) = if hi { (vd, true) } else { (vd + k / 2, k % 2 == 1) };
                let raw = tr.store_vreg(reg)?;
                vals.push(d16_widen(tr, raw, upper, int, signed)?);
            }
        } else {
            for k in 0..n {
                vals.push(tr.store_vreg(vd + k)?);
            }
        }
        let act = tr.active()?;
        // (`FORMAT_RT`: packed per the format the V# names when the program
        // runs, since 2026-11-18; before, the runtime kept stored buffers'
        // formats in the spec and every format a dispatch bound took a
        // translation of its own.)
        if fmt == crate::translate::FORMAT_RT as u16 {
            return tr.guarded(act, &mut |tr| store_formatted_rt(tr, var, addr, &vals, r));
        }
        let size = format::gfx10(fmt).filter(|f| !f.block && f.components() > 0).map(|f| f.bytes());
        return tr.guarded(act, &mut |tr| {
            store_formatted(tr, var, addr, &vals, fmt)?;
            match size {
                Some(sz) if sz >= 4 => {
                    let two = tr.u(2);
                    let d0 = e(tr.b.shift_right_logical(tr.t.u32, None, addr, two))?;
                    mark_dwords(tr, r, d0, sz.div_ceil(4))
                }
                Some(sz) => mark_bytes(tr, r, addr, sz),
                None => Ok(()),
            }
        });
    }
    if let Some(kind) = name.strip_prefix("buffer_load_") {
        match kind {
            "ubyte" | "sbyte" | "ushort" | "sshort" => {
                let nb = if kind.ends_with("byte") { 1 } else { 2 };
                let raw = load_bytes(tr, var, addr, nb)?;
                let r = if kind.starts_with('s') {
                    let z = tr.u(0);
                    let w = tr.u(nb * 8);
                    e(tr.b.bit_field_s_extract(u, None, raw, z, w))?
                } else {
                    raw
                };
                tr.set_vreg(rdst, r)?;
            }
            "dword" | "dwordx2" | "dwordx3" | "dwordx4" => {
                let n = match kind {
                    "dword" => 1,
                    "dwordx2" => 2,
                    "dwordx3" => 3,
                    _ => 4,
                };
                let vals = load_dwords(tr, var, addr, n, false)?;
                for (k, v) in vals.into_iter().enumerate() {
                    tr.set_vreg(rdst + k as u32, v)?;
                }
            }
            "ubyte_d16" | "ubyte_d16_hi" | "sbyte_d16" | "sbyte_d16_hi" | "short_d16" | "short_d16_hi" => {
                let nb = if kind.contains("byte") { 1 } else { 2 };
                let raw = load_bytes(tr, var, addr, nb)?;
                let val = if kind.starts_with('s') && nb == 1 {
                    let z = tr.u(0);
                    let w = tr.u(8);
                    let s = e(tr.b.bit_field_s_extract(u, None, raw, z, w))?;
                    let m = tr.u(0xFFFF);
                    e(tr.b.bitwise_and(u, None, s, m))?
                } else {
                    raw
                };
                let old = tr.vreg(rdst)?;
                let r = if kind.ends_with("_hi") {
                    let k16 = tr.u(16);
                    let hs = e(tr.b.shift_left_logical(u, None, val, k16))?;
                    let m = tr.u(0xFFFF);
                    let lo = e(tr.b.bitwise_and(u, None, old, m))?;
                    e(tr.b.bitwise_or(u, None, lo, hs))?
                } else {
                    let m = tr.u(0xFFFF_0000);
                    let hi = e(tr.b.bitwise_and(u, None, old, m))?;
                    e(tr.b.bitwise_or(u, None, hi, val))?
                };
                tr.set_vreg(rdst, r)?;
            }
            _ => tr.warn(format!("{:#x}: unsupported {name}", ins.pc)),
        }
        return Ok(());
    }
    if let Some(kind) = name.strip_prefix("buffer_store_") {
        let act = tr.active()?;
        let mut unsupported = false;
        tr.guarded(act, &mut |tr| {
            match kind {
                "dword" | "dwordx2" | "dwordx3" | "dwordx4" => {
                    let n = match kind {
                        "dword" => 1,
                        "dwordx2" => 2,
                        "dwordx3" => 3,
                        _ => 4,
                    };
                    let mut vals = Vec::new();
                    for k in 0..n {
                        vals.push(tr.store_vreg(vd + k)?);
                    }
                    // (The dword index before the store: the order of the
                    // modules the pipeline store holds since 2026-11-04.)
                    let two = tr.u(2);
                    let d0 = e(tr.b.shift_right_logical(u, None, addr, two))?;
                    store_dwords(tr, var, addr, &vals)?;
                    mark_dwords(tr, r, d0, n)?;
                }
                "byte" | "short" | "byte_d16_hi" | "short_d16_hi" => {
                    let nb = if kind.starts_with("byte") { 1 } else { 2 };
                    let mut v = tr.vreg(vd)?;
                    if kind.ends_with("_hi") {
                        let k16 = tr.u(16);
                        v = e(tr.b.shift_right_logical(u, None, v, k16))?;
                    }
                    store_bytes(tr, var, addr, v, nb)?;
                    mark_bytes(tr, r, addr, nb)?;
                }
                _ => unsupported = true,
            }
            Ok(())
        })?;
        if unsupported {
            tr.warn(format!("{:#x}: unsupported {name}", ins.pc));
        }
        return Ok(());
    }
    if let Some(op) = name.strip_prefix("buffer_atomic_") {
        let glc = match ins.enc {
            Enc::Global => bits(ins.w0, 16, 1) != 0,
            _ => bits(ins.w0, 14, 1) != 0,
        };
        let ret = if ins.enc == Enc::Global { rdst } else { vd };
        if let Some(op) = op.strip_suffix("_x2") {
            // 64-bit: a u64 of the buffer (`atomic_u64`), or two dwords (`atomic_x2`).
            let idx = e(tr.b.shift_right_logical(u, None, addr, two))?;
            let one = tr.u(1);
            let idx1 = e(tr.b.i_add(u, None, idx, one))?;
            let (p0, inr) = dword_ref(tr, var, idx)?;
            let pair = u64_ref(tr, var, idx)?;
            let wide = if crate::translate::buffer_int64_atomics() { pair } else { None };
            let (p1, inr) = match wide {
                Some((_, inr64)) => (p0, inr64.or(inr)),
                None => (dword_ref(tr, var, idx1)?.0, inr),
            };
            let v = [tr.vreg(vd)?, tr.vreg(vd + 1)?];
            let cmp = if op == "cmpswap" { Some([tr.vreg(vd + 2)?, tr.vreg(vd + 3)?]) } else { None };
            let act = tr.active()?;
            let act = not_helper(tr, act)?;
            let act = match inr {
                Some(c) => e(tr.b.logical_and(tr.t.bool_, None, act, c))?,
                None => act,
            };
            let op = op.to_string();
            tr.guarded(act, &mut |tr| {
                let old = match wide {
                    Some((p, _)) => atomic_u64(tr, &op, p, v, cmp)?,
                    None => buffer_atomic_x2(tr, &op, p0, p1, pair.map(|p| p.0), v, cmp)?,
                };
                match old {
                    Some((l, h)) if glc => {
                        tr.set_vreg_raw(ret, l)?;
                        tr.set_vreg_raw(ret + 1, h)?;
                    }
                    Some(_) => {}
                    None => tr.warn(format!("{:#x}: unsupported 64-bit atomic {op}", ins.pc)),
                }
                mark_dwords(tr, r, idx, 2)
            })?;
            return Ok(());
        }
        let idx = e(tr.b.shift_right_logical(u, None, addr, two))?;
        let (p, inr) = dword_ref(tr, var, idx)?;
        let v = tr.vreg(vd)?;
        let cmp = if op == "cmpswap" || op == "fcmpswap" { Some(tr.vreg(vd + 1)?) } else { None };
        let op = if op == "fcmpswap" { "cmpswap" } else { op };
        let act = tr.active()?;
        let act = not_helper(tr, act)?;
        // Address mode: an atomic outside the bound range does nothing.
        let act = match inr {
            Some(c) => e(tr.b.logical_and(tr.t.bool_, None, act, c))?,
            None => act,
        };
        tr.guarded(act, &mut |tr| {
            let old = match atomic_op(tr, op, p, spirv::Scope::Device, v, cmp)? {
                Some(o) => Some(o),
                None => atomic_emulated(tr, op, p, v)?,
            };
            match old {
                Some(old) if glc => tr.set_vreg_raw(ret, old)?,
                Some(_) => {}
                None => tr.warn(format!("{:#x}: unsupported atomic {op}", ins.pc)),
            }
            mark_dwords(tr, r, idx, 1)
        })?;
        return Ok(());
    }
    tr.warn(format!("{:#x}: unsupported {name}", ins.pc));
    Ok(())
}

// ---------------------------------------------------------------------------
// Images
