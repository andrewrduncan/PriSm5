//! Scalar memory loads (SMEM).

use super::*;

pub(in crate::translate) fn smem_dwords(name: &str) -> u32 {
    for (suf, n) in [("x16", 16), ("x8", 8), ("x4", 4), ("x3", 3), ("x2", 2)] {
        if name.ends_with(suf) {
            return n;
        }
    }
    1
}

pub fn smem(tr: &mut T, ins: &Inst) -> R<()> {
    // (glc loads: coherent across workgroups, `T::volatile_loads`.)
    tr.volatile_loads = ins.glc();
    tr.scalar_load = !ins.glc() && !tr.drops_scalar_cache;
    // (A load at a record's offset that a comparison bounds, `Plan::load_bounds`: decided before
    // the load, which may overwrite the bound's register; past the bound it reads 0.)
    let within = match tr.plan.load_bounds.get(&ins.pc).copied() {
        Some(b) if ins.smem_soffset() != crate::OP_NULL => Some(load_within(tr, ins, b)),
        _ => None,
    }
    .transpose();
    let r = within.and_then(|w| {
        smem_inner(tr, ins, w)?;
        let Some(w) = w else { return Ok(()) };
        let (u, z) = (tr.t.u32, tr.u(0));
        for j in 0..smem_dwords(ins.name().unwrap_or("")) {
            let d = ins.sdst() as u32 + j;
            let v = tr.sreg(d)?;
            let v = e(tr.b.select(u, None, w, v, z))?;
            tr.set_sreg(d, v)?;
        }
        Ok(())
    });
    tr.volatile_loads = false;
    tr.scalar_load = false;
    r
}

/// Whether the offset register of load `ins` lies inside `Plan::load_bounds`' bound
/// `(register, scale k, <=)`: offset / k < (or <=) the register.
fn load_within(tr: &mut T, ins: &Inst, (reg, k, le): (u16, u32, bool)) -> R<Word> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let so = tr.operand(ins, ins.smem_soffset())?;
    let kk = tr.u(k);
    let q = e(tr.b.u_div(u, None, so, kk))?;
    let n = tr.sreg(reg as u32)?;
    e(if le { tr.b.u_less_than_equal(b, None, q, n) } else { tr.b.u_less_than(b, None, q, n) })
}

/// `within`: `load_within`'s decision for a bounded load; past the bound its offset register
/// counts as 0, before any address is made of it.
pub(super) fn smem_inner(tr: &mut T, ins: &Inst, within: Option<Word>) -> R<()> {
    let name = ins.name().unwrap_or("");
    let u = tr.t.u32;
    let d = ins.sdst() as u32;
    // Dynamic-offset s_load from a known base: read through its binding
    // (same path as s_buffer_load).
    let dynamic_load = name.starts_with("s_load_dword") && !tr.plan.inst_load.contains_key(&ins.pc) && tr.plan.inst_res.contains_key(&ins.pc);
    if name.starts_with("s_load_dword") && !dynamic_load {
        let n = smem_dwords(name);
        let Some(&k) = tr.plan.inst_load.get(&ins.pc) else {
            // (An address only known when the program runs: read through the guest page table,
            // `Output::guest_reads`.)
            return gpu_smem(tr, ins, d, n);
        };
        if k < 64 && tr.spec.gpu_loads & (1u64 << k) != 0 {
            return gpu_smem(tr, ins, d, n);
        }
        let base = tr.load_offsets[k];
        for j in 0..n {
            let v = tr.sgpr_data(base + j)?;
            tr.set_sreg(d + j, v)?;
        }
        return Ok(());
    }
    if name.starts_with("s_buffer_load_dword") || dynamic_load {
        let n = smem_dwords(name);
        let Some(&(r, _)) = tr.plan.inst_res.get(&ins.pc) else {
            // (A V# only known when the program runs: `gpu_sbuf`.)
            return gpu_sbuf(tr, ins, d, n);
        };
        let var = tr.buffers[&r];
        let mut off = tr.u(ins.smem_offset() as u32);
        let mut dynamic = None;
        if ins.smem_soffset() != crate::OP_NULL {
            let so = tr.operand(ins, ins.smem_soffset())?;
            let so = match within {
                Some(w) => {
                    let z = tr.u(0);
                    e(tr.b.select(u, None, w, so, z))?
                }
                None => so,
            };
            dynamic = Some(so);
            off = e(tr.b.i_add(u, None, off, so))?;
        }
        let joined = tr.plan.joined_loads.iter().filter(|(_, loads)| loads.contains(&ins.pc)).map(|(at, _)| at);
        let mut indices: Vec<Word> = std::iter::once(&ins.pc).chain(joined).filter_map(|at| tr.table_offsets.get(at).copied()).collect();
        indices.sort_unstable();
        if !indices.is_empty() {
            // The table entry this load reads (an image table's index): the
            // offset into a V#'s range, or for a T#-sized s_load the offset
            // register alone (its table starts at the immediate offset).
            let pointer_table = tr.plan.table_loads.get(&ins.pc).is_some_and(|d| d.len() == 2);
            let x = match (pointer_table, dynamic) {
                (true, Some(so)) => so,
                _ => off,
            };
            for v in indices {
                ok(tr.b.store(v, x, None, []))?;
            }
        }
        let km = tr.u(!3);
        let off = e(tr.b.bitwise_and(u, None, off, km))?;
        if gpu_resolved(tr, r) {
            // The V# in the base SGPRs, as the instruction reads it.
            let v = rt_vsharp(tr, r, ins.smem_sbase() as u32)?;
            // (A run's lookup reports what it misses itself.)
            let first = e(tr.b.i_add(u, None, off, v.bias))?;
            if !tr.page_runs.contains_key(&ins.pc) {
                check_rt_at(tr, v, first, None)?;
            }
            let (u64t, b) = (tr.t.u64, tr.t.bool_);
            let o64 = e(tr.b.u_convert(u64t, None, first))?;
            let a = e(tr.b.i_add(u64t, None, v.base, o64))?;
            let am = tr.u64c(!3);
            let a = e(tr.b.bitwise_and(u64t, None, a, am))?;
            // (As `rt_ref`: a V# only in the program's registers has no address entry.)
            let entry = (!tr.plan.resources[v.r].runtime).then_some(v.r);
            let vals = match sbuf_run(tr, ins, n, v.base, first)? {
                Some(vals) => vals,
                None => guest_dwords(tr, a, n, entry)?.0,
            };
            let range = e(tr.b.u_convert(u64t, None, v.range))?;
            let z = tr.u(0);
            for (j, x) in vals.into_iter().enumerate() {
                let past = tr.u64c(4 * (j as u64 + 1));
                let end = e(tr.b.i_add(u64t, None, o64, past))?;
                let inr = e(tr.b.u_less_than_equal(b, None, end, range))?;
                let x = e(tr.b.select(u, None, inr, x, z))?;
                tr.set_sreg(d + j as u32, x)?;
            }
            return Ok(());
        }
        let bias = tr.res_info(r, 0)?;
        // Out-of-range dwords read 0: checked here, or by the device past the
        // binding's range (`Spec::hw_bounds`, a buffer only scalar loads
        // read: the runtime binds it to end where these checks would,
        // `Output::unchecked_res`).
        // (`Resource::open`: the range bound is longer than the buffer, whose own length counts.)
        let open = tr.plan.resources[r].open;
        let unchecked = !open && tr.spec.hw_bounds && r < 64 && tr.scalar_only & (1u64 << r) != 0;
        if unchecked {
            tr.unchecked_res |= 1u64 << r;
        }
        let size = if unchecked { None } else { Some(tr.res_info(r, 2)?) };
        let addr = e(tr.b.i_add(u, None, off, bias))?;
        let two = tr.u(2);
        let idx0 = e(tr.b.shift_right_logical(u, None, addr, two))?;
        // (Set together: a load may write over its own V#.)
        let mut vals = Vec::with_capacity(n as usize);
        for j in 0..n {
            let kj = tr.u(j);
            let idx = e(tr.b.i_add(u, None, idx0, kj))?;
            let v = load_dword(tr, var, idx)?;
            let v = match size {
                Some(size) => {
                    let kb = tr.u(4 * j);
                    let o = e(tr.b.i_add(u, None, off, kb))?;
                    let mut inr = e(tr.b.u_less_than(tr.t.bool_, None, o, size))?;
                    if let Some(own) = buffer::own_range(tr, r, ins.smem_sbase() as u32, None, o)? {
                        inr = e(tr.b.logical_and(tr.t.bool_, None, inr, own))?;
                    }
                    let z = tr.u(0);
                    e(tr.b.select(u, None, inr, v, z))?
                }
                None => v,
            };
            vals.push(v);
        }
        for (j, v) in vals.into_iter().enumerate() {
            tr.set_sreg(d + j as u32, v)?;
        }
        return Ok(());
    }
    match name {
        "s_dcache_inv" | "s_gl1_inv" | "s_dcache_wb" | "s_dcache_discard" | "s_dcache_discard_x2" | "s_atc_probe" | "s_atc_probe_buffer" => {}
        "s_memtime" | "s_memrealtime" | "s_get_waveid_in_workgroup" => {
            let z = tr.u(0);
            let clock = if name == "s_memrealtime" { real_time(tr)? } else { None };
            let [lo, hi] = clock.unwrap_or([z, z]);
            tr.set_sreg(d, lo)?;
            if name != "s_get_waveid_in_workgroup" {
                tr.set_sreg(d + 1, hi)?;
            }
        }
        _ => tr.warn(format!("{:#x}: unsupported {name}", ins.pc)),
    }
    Ok(())
}

/// The device's clock now in the console's 100 MHz ticks (low, high), one value for the wave's
/// lanes; None without a device clock (`crate::translate::shader_clock_div`), or where a wave is several
/// subgroups in lockstep, whose halves would read different times and part at a branch on it.
/// Titles wait on it: Ratchet & Clank holds its graphics queue until a time the CPU chose.
pub(in crate::translate) fn real_time(tr: &mut T) -> R<Option<[Word; 2]>> {
    let div = crate::translate::shader_clock_div();
    let threads: u32 = tr.spec.cs_local_size.iter().map(|&x| x.max(1)).product();
    if div == 0 || tr.lockstep && threads > if tr.spec.wave_sg64 && tr.spec.wave64 { 64 } else { 32 } {
        return Ok(None);
    }
    tr.b.capability(spirv::Capability::ShaderClockKHR);
    tr.b.capability(spirv::Capability::GroupNonUniformBallot);
    tr.b.extension("SPV_KHR_shader_clock");
    let (u, u64t) = (tr.t.u32, tr.t.u64);
    let device = tr.u(spirv::Scope::Device as u32);
    let mut t = e(tr.b.read_clock_khr(u64t, None, device))?;
    if div > 1 {
        let k = tr.u64c(div as u64);
        t = e(tr.b.u_div(u64t, None, t, k))?;
    }
    let w = e(tr.b.bitcast(tr.t.v2u, None, t))?;
    let sg = tr.u(spirv::Scope::Subgroup as u32);
    let mut out = [0; 2];
    for (k, o) in out.iter_mut().enumerate() {
        let x = e(tr.b.composite_extract(u, None, w, [k as u32]))?;
        *o = e(tr.b.group_non_uniform_broadcast_first(u, None, sg, x))?;
    }
    Ok(Some(out))
}

// ---------------------------------------------------------------------------
// Attribute interpolation
