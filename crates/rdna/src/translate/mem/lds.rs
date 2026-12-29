//! Shared memory (DS): LDS and GDS.

use super::*;

/// GDS instructions on the shared GDS storage buffer. M0 holds the
/// allocation: base in [31:16], size in bytes in [15:0]. Address: base +
/// instruction offset (+ VGPR address except for append/consume/ordered
/// count); an access at or past the size is dropped (a read returns 0), as
/// on the hardware. The command processors' DMA_DATA and COPY_DATA name GDS
/// by absolute byte address, so a title that clears and copies out its
/// counters there sees the shaders' counts only with the base applied
/// (Astro Bot: M0 0x0c600020, counters at 0xc68..0xc7c; with the base taken
/// from [15:0] they landed at 0x28..0x3c, were never cleared, and an
/// indirect dispatch sized from them grew by ~6,000 groups a frame, 27 ms
/// at flip 103 to 250 ms at flip 603). Where lanes are waves of one, ds_append
/// / ds_consume add / subtract 1 per active lane and return the pre-op value (the
/// lane's v_mbcnt of a lane mask is 0 there); in wave-mask mode see `wave_append`.
pub(super) fn gds(tr: &mut T, ins: &Inst, name: &str) -> R<()> {
    let u = tr.t.u32;
    let Some(gds) = tr.gds else { return Err(format!("{:#x}: GDS binding missing", ins.pc)) };
    let append = matches!(name, "ds_append" | "ds_consume" | "ds_ordered_count");
    if name.starts_with("ds_gws_") {
        tr.warn(format!("{:#x}: {name} (global wave sync) ignored", ins.pc));
        return Ok(());
    }
    if name == "ds_ordered_count" && !(tr.lockstep && tr.batch_wg.is_none() && tr.wg_id.is_some()) {
        tr.warn(format!("{:#x}: ds_ordered_count approximated by an unordered atomic add", ins.pc));
    }
    let off16 = ins.ds_offset0() | (ins.ds_offset1() << 8);
    let m0 = tr.sreg(crate::OP_M0 as u32)?;
    let lo16 = tr.u(0xFFFF);
    let sixteen = tr.u(16);
    let base = e(tr.b.shift_right_logical(u, None, m0, sixteen))?;
    let size = e(tr.b.bitwise_and(u, None, m0, lo16))?;
    let mut rel = tr.u(off16);
    if !append {
        let va = tr.vreg(ins.ds_addr() as u32)?;
        rel = e(tr.b.i_add(u, None, rel, va))?;
    }
    let mut in_range = e(tr.b.u_less_than(tr.t.bool_, None, rel, size))?;
    if name == "ds_ordered_count" {
        // The offset fields are no address here: offset0[7:2] the ordered counter's index,
        // offset1 wave_release / wave_done / shader type / operation. The counter is the dword
        // at M0's base + index × 4 (M0[15:0] is no size: programs put the workgroup's wave
        // count there, from TG_SIZE).
        rel = tr.u(((ins.ds_offset0() >> 2) & 0x3F) * 4);
        in_range = tr.bool_c(true);
    }
    let addr = e(tr.b.i_add(u, None, base, rel))?;
    let two = tr.u(2);
    let dw = e(tr.b.shift_right_logical(u, None, addr, two))?;
    let lim = tr.u(crate::translate::GDS_BYTES / 4 - 1);
    let dw = e(tr.b.bitwise_and(u, None, dw, lim))?;
    let p = dword_ptr(tr, gds, dw)?;
    let vd = ins.vdst() as u32;
    let d0 = ins.ds_data0() as u32;
    let act = tr.active()?;
    let act = e(tr.b.logical_and(tr.t.bool_, None, act, in_range))?;
    let mut unsupported = false;
    let name = name.to_string();
    // (A read past the size returns 0: the destination is zeroed for the lanes the access skips.)
    if name == "ds_read_b32" || (name.contains("_rtn_") || append) {
        let z = tr.u(0);
        let cur = tr.vreg(vd)?;
        let all = tr.active()?;
        let skipped = e(tr.b.logical_not(tr.t.bool_, None, in_range))?;
        let skipped = e(tr.b.logical_and(tr.t.bool_, None, all, skipped))?;
        let v = e(tr.b.select(u, None, skipped, z, cur))?;
        tr.set_vreg_raw(vd, v)?;
    }
    if tr.wave_masks && matches!(name.as_str(), "ds_append" | "ds_consume") {
        return wave_append(tr, name == "ds_append", p, vd, act);
    }
    // Ordered append where the lanes are a wave's (lockstep): the waves add in their order.
    if name == "ds_ordered_count" && tr.lockstep && tr.batch_wg.is_none() && tr.wg_id.is_some() {
        let index = (ins.ds_offset0() >> 2) & 0x3F;
        let done = ins.ds_offset1() & 2 != 0;
        // (Its value is in the address VGPR: a one-address GDS instruction, `vdst, vaddr`.)
        let va = ins.ds_addr() as u32;
        return ordered_count(tr, gds, p, index, done, vd, va, act);
    }
    tr.guarded(act, &mut |tr| {
        let one = tr.u(1);
        let ret = match name.as_str() {
            "ds_append" => atomic_op(tr, "add", p, spirv::Scope::Device, one, None)?,
            "ds_consume" => atomic_op(tr, "sub", p, spirv::Scope::Device, one, None)?,
            "ds_ordered_count" => {
                // (The value is in the address VGPR.)
                let v = tr.vreg(ins.ds_addr() as u32)?;
                atomic_op(tr, "add", p, spirv::Scope::Device, v, None)?
            }
            "ds_write_b32" => {
                let v = tr.vreg(d0)?;
                ok(tr.b.store(p, v, None, []))?;
                None
            }
            "ds_read_b32" => Some(e(tr.b.load(u, None, p, None, []))?),
            "ds_write_b64" => {
                // Two dwords: data0 and data0 + 1 at the address and the next dword.
                let v = tr.vreg(d0)?;
                ok(tr.b.store(p, v, None, []))?;
                let one = tr.u(1);
                let dw1 = e(tr.b.i_add(u, None, dw, one))?;
                let dw1 = e(tr.b.bitwise_and(u, None, dw1, lim))?;
                let p1 = dword_ptr(tr, gds, dw1)?;
                let v1 = tr.vreg(d0 + 1)?;
                ok(tr.b.store(p1, v1, None, []))?;
                None
            }
            n => {
                let rtn = n.contains("_rtn_");
                let op = n.trim_start_matches("ds_").replace("_rtn", "");
                let op = op.trim_end_matches("_u32").trim_end_matches("_i32").trim_end_matches("_b32");
                let op = match op {
                    "min" if n.ends_with("i32") => "smin",
                    "max" if n.ends_with("i32") => "smax",
                    "min" => "umin",
                    "max" => "umax",
                    "wrxchg" => "swap",
                    o => o,
                };
                let v = tr.vreg(d0)?;
                // (inc / dec, wrapping at the operand, by compare-exchange: `atomic_emulated`.)
                let old = match atomic_op(tr, op, p, spirv::Scope::Device, v, None)? {
                    Some(o) => Some(o),
                    None => atomic_emulated(tr, op, p, v)?,
                };
                match old {
                    Some(old) => rtn.then_some(old),
                    None => {
                        unsupported = true;
                        None
                    }
                }
            }
        };
        if let Some(r) = ret {
            tr.set_vreg_raw(vd, r)?;
        }
        Ok(())
    })?;
    if unsupported {
        tr.warn(format!("{:#x}: unsupported GDS {}", ins.pc, ins.name().unwrap_or("")));
    }
    Ok(())
}

/// ds_ordered_count in lockstep (a wave's lanes are lanes here): ordered append, a wave-level
/// operation. The hardware adds the wave's value once, in the order the dispatch launched its
/// waves (the ordered-append unit holds a wave until the waves before it released the
/// counter), and returns the pre-op value to the wave's lanes. Programs pack records with it:
/// the wave's total is added once, each lane writes at `old + its prefix` (STAR WARS Galactic
/// Racer builds its material-pass command list so, the last wave's records ending in the jump
/// back to the frame). Programs elect a lane first (EXEC = EXEC & -EXEC), which lanes that
/// each hold their own EXEC bit cannot express, so the wave is the unit here: its first active
/// lane (found in workgroup memory; lockstep code is workgroup-uniform, and a program reading
/// wave scalars is one wave a workgroup) waits for the wave's turn (`GDS_ORDER_BYTES`, past
/// the data share; ordinal = workgroup in launch order × waves per workgroup + wave), adds its
/// value, with `wave_done` passes the turn on (the last wave back to 0; wave 0 starts without
/// waiting), and every active lane of the wave gets the pre-op value. A wait gives up after
/// `ORDERED_SPIN` polls and adds unordered.
#[allow(clippy::too_many_arguments)]
pub(super) fn ordered_count(tr: &mut T, gds: Word, p: Word, index: u32, done: bool, vd: u32, d0: u32, act: Word) -> R<()> {
    const ORDERED_SPIN: u32 = 1 << 16;
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let w = tr.wg_id.ok_or("no workgroup id")?;
    let li = tr.local_index.ok_or("no local index")?;
    let nv = tr.input(tr.t.v3u, Some(spirv::BuiltIn::NumWorkgroups), None);
    let n = e(tr.b.load(tr.t.v3u, None, nv, None, []))?;
    let c = |tr: &mut T, v: Word, k: u32| e(tr.b.composite_extract(u, None, v, [k]));
    let (wx, wy, wz) = (c(tr, w, 0)?, c(tr, w, 1)?, c(tr, w, 2)?);
    let (nx, ny, nz) = (c(tr, n, 0)?, c(tr, n, 1)?, c(tr, n, 2)?);
    let lin = e(tr.b.i_mul(u, None, ny, wz))?;
    let lin = e(tr.b.i_add(u, None, lin, wy))?;
    let lin = e(tr.b.i_mul(u, None, nx, lin))?;
    let lin = e(tr.b.i_add(u, None, lin, wx))?;
    let lanes = if tr.spec.wave64 { 64 } else { 32 };
    let threads = tr.spec.cs_local_size.iter().map(|&x| x.max(1)).product::<u32>();
    let per = threads.div_ceil(lanes).max(1);
    let kper = tr.u(per);
    let kl = tr.u(lanes);
    let wv = e(tr.b.u_div(u, None, li, kl))?;
    let base = e(tr.b.i_mul(u, None, lin, kper))?;
    let ord = e(tr.b.i_add(u, None, base, wv))?;
    let total = e(tr.b.i_mul(u, None, nx, ny))?;
    let total = e(tr.b.i_mul(u, None, total, nz))?;
    let total = e(tr.b.i_mul(u, None, total, kper))?;
    // Workgroup slots per wave: [0, per) the first active lane, [per, 2 per) the result.
    let len = tr.u(2 * per);
    let arr = tr.b.type_array(u, len);
    let pt = tr.b.type_pointer(None, spirv::StorageClass::Workgroup, arr);
    let slots = tr.global_var(pt, spirv::StorageClass::Workgroup);
    let p_wg = tr.b.type_pointer(None, spirv::StorageClass::Workgroup, u);
    let lead_p = e(tr.b.access_chain(p_wg, None, slots, [wv]))?;
    let rix = e(tr.b.i_add(u, None, wv, kper))?;
    let res_p = e(tr.b.access_chain(p_wg, None, slots, [rix]))?;
    let wgs = tr.u(spirv::Scope::Workgroup as u32);
    let none = tr.u(u32::MAX);
    // The wave's first lane clears its slot; active lanes take the least index.
    let inw = e(tr.b.u_mod(u, None, li, kl))?;
    let z = tr.u(0);
    let wfirst = e(tr.b.i_equal(bt, None, inw, z))?;
    tr.guarded(wfirst, &mut |tr| ok(tr.b.store(lead_p, none, None, [])))?;
    tr.workgroup_barrier(crate::translate::Why::Init)?;
    let act0 = act;
    tr.guarded(act0, &mut |tr| {
        let sem = tr.u(0);
        e(tr.b.atomic_u_min(u, None, lead_p, wgs, sem, li))?;
        Ok(())
    })?;
    tr.workgroup_barrier(crate::translate::Why::Init)?;
    let lead = e(tr.b.load(u, None, lead_p, None, []))?;
    let me = e(tr.b.i_equal(bt, None, lead, li))?;
    let tix = tr.u(crate::translate::GDS_BYTES / 4 + (index & 63));
    let turn = dword_ptr(tr, gds, tix)?;
    let v = tr.vreg(d0)?;
    tr.guarded(me, &mut |tr| {
        let (hdr, body, cont, merge) = (tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id());
        let before = tr.current_label()?;
        ok(tr.b.branch(hdr))?;
        e(tr.b.begin_block(Some(hdr)))?;
        // The polls so far (a phi: a variable may only be declared where the function begins).
        let k1 = tr.b.id();
        let k = e(tr.b.phi(u, None, [(z, before), (k1, cont)]))?;
        ok(tr.b.loop_merge(merge, cont, spirv::LoopControl::NONE, []))?;
        ok(tr.b.branch(body))?;
        e(tr.b.begin_block(Some(body)))?;
        let scope = tr.u(spirv::Scope::Device as u32);
        // Acquire | UniformMemory.
        let acq = tr.u(0x42);
        let t = e(tr.b.atomic_load(u, None, turn, scope, acq))?;
        let mine = e(tr.b.i_equal(bt, None, t, ord))?;
        let z = tr.u(0);
        let first = e(tr.b.i_equal(bt, None, ord, z))?;
        let lim = tr.u(ORDERED_SPIN);
        let late = e(tr.b.u_greater_than_equal(bt, None, k, lim))?;
        let go = e(tr.b.logical_or(bt, None, mine, first))?;
        let go = e(tr.b.logical_or(bt, None, go, late))?;
        ok(tr.b.branch_conditional(go, merge, cont, []))?;
        e(tr.b.begin_block(Some(cont)))?;
        let one = tr.u(1);
        e(tr.b.i_add(u, Some(k1), k, one))?;
        ok(tr.b.branch(hdr))?;
        e(tr.b.begin_block(Some(merge)))?;
        let scope = tr.u(spirv::Scope::Device as u32);
        // AcquireRelease | UniformMemory.
        let ar = tr.u(0x48);
        ok(tr.b.memory_barrier(scope, ar))?;
        let old = atomic_op(tr, "add", p, spirv::Scope::Device, v, None)?.ok_or("atomic add")?;
        ok(tr.b.memory_barrier(scope, ar))?;
        if done {
            let one = tr.u(1);
            let next = e(tr.b.i_add(u, None, ord, one))?;
            let last = e(tr.b.i_equal(bt, None, next, total))?;
            let z = tr.u(0);
            let next = e(tr.b.select(u, None, last, z, next))?;
            // Release | UniformMemory.
            let rel = tr.u(0x44);
            e(tr.b.atomic_exchange(u, None, turn, scope, rel, next))?;
        }
        ok(tr.b.store(res_p, old, None, []))
    })?;
    tr.workgroup_barrier(crate::translate::Why::Init)?;
    let r = e(tr.b.load(u, None, res_p, None, []))?;
    let cur = tr.vreg(vd)?;
    let r = e(tr.b.select(u, None, act, r, cur))?;
    tr.set_vreg_raw(vd, r)
}

/// ds_append / ds_consume in wave-mask mode, where v_mbcnt ranks a lane among the wave's EXEC
/// lanes. The hardware adds (subtracts) the wave's active-lane count once and gives every lane the
/// pre-op value; the program then takes slot `old + rank` (append) or `old - 1 - rank` (consume).
/// Here the first active lane of each subgroup does the atomic for the subgroup's active lanes,
/// and every lane takes that lane's pre-op value corrected by that lane's rank in the wave, so
/// `ret ± rank` is the lane's slot and the slots are dense and distinct; where the subgroup holds
/// the whole wave the correction is 0 and the value is the hardware's. (Per-lane atomics with the
/// wave's ranks added gave slots up to twice the count apart: Astro's tile classification
/// 0x5007b4c00 appended tiles to slots its indirect dispatch never read, and read slots never
/// written that frame: the screen-aligned tile mosaic.)
pub(super) fn wave_append(tr: &mut T, append: bool, p: Word, vd: u32, act: Word) -> R<()> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    tr.b.capability(spirv::Capability::GroupNonUniformBallot);
    let sg = tr.u(spirv::Scope::Subgroup as u32);
    // This lane's rank among the wave's EXEC lanes (v_mbcnt of EXEC).
    let (lo, hi) = crate::translate::alu::lane_masks(tr)?;
    let exec_lo = tr.sreg(crate::OP_EXEC_LO as u32)?;
    let below = e(tr.b.bitwise_and(u, None, exec_lo, lo))?;
    let mut rank = e(tr.b.bit_count(u, None, below))?;
    if tr.spec.wave64 {
        let exec_hi = tr.sreg(crate::OP_EXEC_HI as u32)?;
        let below = e(tr.b.bitwise_and(u, None, exec_hi, hi))?;
        let c = e(tr.b.bit_count(u, None, below))?;
        rank = e(tr.b.i_add(u, None, rank, c))?;
    }
    let ballot = e(tr.b.group_non_uniform_ballot(tr.t.v4u, None, sg, act))?;
    let count = e(tr.b.group_non_uniform_ballot_bit_count(u, None, sg, spirv::GroupOperation::Reduce, ballot))?;
    let first = e(tr.b.group_non_uniform_ballot_find_lsb(u, None, sg, ballot))?;
    let me = tr.subgroup_lane()?;
    let is_first = e(tr.b.i_equal(bt, None, me, first))?;
    let lead = e(tr.b.logical_and(bt, None, act, is_first))?;
    let mut unsupported = false;
    tr.guarded(lead, &mut |tr| {
        match atomic_op(tr, if append { "add" } else { "sub" }, p, spirv::Scope::Device, count, None)? {
            Some(old) => tr.set_vreg_raw(vd, old)?,
            None => unsupported = true,
        }
        Ok(())
    })?;
    if unsupported {
        return Err("GDS append: atomic unsupported".into());
    }
    let v = tr.vreg(vd)?;
    let (old, _) = tr.lane_fetch(v, first)?;
    let (lead_rank, _) = tr.lane_fetch(rank, first)?;
    let ret = if append { e(tr.b.i_sub(u, None, old, lead_rank))? } else { e(tr.b.i_add(u, None, old, lead_rank))? };
    tr.guarded(act, &mut |tr| tr.set_vreg_raw(vd, ret))
}

/// ds_swizzle_b32 (no LDS access; the value swizzled is the ADDR operand's): offset bits 15:14
/// both set select rotate mode, bit 15 alone quad permute mode
/// (lane i of each quad reads lane offset[2i+1:2i]); otherwise lanes read
/// lane ((id & and) | or) ^ xor within groups of 32.
pub(super) fn swizzle(tr: &mut T, ins: &Inst) -> R<()> {
    let u = tr.t.u32;
    let off = ins.ds_offset0() | (ins.ds_offset1() << 8);
    // (The source is the ADDR operand: ds_swizzle has no data operand.)
    let v = tr.vreg(ins.ds_addr() as u32)?;
    let lane = tr.subgroup_lane()?;
    let src = if off & 0xC000 == 0xC000 {
        // Rotate mode: within groups of 32, by offset[9:5] lanes, to the right when
        // offset[10] is set (lane i reads lane i + n to the left, i - n to the right), the
        // lane bits in offset[4:0] kept.
        let n = (off >> 5) & 31;
        let n = if off & 0x400 != 0 { (32 - n) & 31 } else { n };
        let keep = off & 31;
        let m31 = tr.u(31);
        let l = e(tr.b.bitwise_and(u, None, lane, m31))?;
        let hi_mask = tr.u(!31);
        let hi = e(tr.b.bitwise_and(u, None, lane, hi_mask))?;
        let kn = tr.u(n);
        let s = e(tr.b.i_add(u, None, l, kn))?;
        let krot = tr.u(31 & !keep);
        let s = e(tr.b.bitwise_and(u, None, s, krot))?;
        let kkeep = tr.u(keep);
        let kept = e(tr.b.bitwise_and(u, None, l, kkeep))?;
        let s = e(tr.b.bitwise_or(u, None, s, kept))?;
        e(tr.b.bitwise_or(u, None, hi, s))?
    } else if off & 0x8000 != 0 {
        let three = tr.u(3);
        let q = e(tr.b.bitwise_and(u, None, lane, three))?;
        let qbase = e(tr.b.i_sub(u, None, lane, q))?;
        let two = tr.u(2);
        let sh = e(tr.b.i_mul(u, None, q, two))?;
        let c = tr.u(off & 0xFF);
        let sel = e(tr.b.shift_right_logical(u, None, c, sh))?;
        let sel = e(tr.b.bitwise_and(u, None, sel, three))?;
        e(tr.b.bitwise_or(u, None, qbase, sel))?
    } else {
        let (and, or, xor) = (off & 0x1F, (off >> 5) & 0x1F, (off >> 10) & 0x1F);
        let m31 = tr.u(31);
        let l = e(tr.b.bitwise_and(u, None, lane, m31))?;
        let hi_mask = tr.u(!31);
        let hi = e(tr.b.bitwise_and(u, None, lane, hi_mask))?;
        let ka = tr.u(and);
        let ko = tr.u(or);
        let kx = tr.u(xor);
        let s = e(tr.b.bitwise_and(u, None, l, ka))?;
        let s = e(tr.b.bitwise_or(u, None, s, ko))?;
        let s = e(tr.b.bitwise_xor(u, None, s, kx))?;
        e(tr.b.bitwise_or(u, None, hi, s))?
    };
    let (r, _) = tr.lane_fetch_active(v, src)?;
    tr.set_vreg(ins.vdst() as u32, r)
}

pub fn ds(tr: &mut T, ins: &Inst) -> R<()> {
    let name = ins.name().unwrap_or("");
    if ins.ds_gds() {
        return gds(tr, ins, name);
    }
    if name == "ds_swizzle_b32" {
        return swizzle(tr, ins);
    }
    let u = tr.t.u32;
    let off16 = ins.ds_offset0() | (ins.ds_offset1() << 8);
    let vd = ins.vdst() as u32;
    let d0 = ins.ds_data0() as u32;
    let d1 = ins.ds_data1() as u32;
    if name == "ds_bpermute_b32" || name == "ds_permute_b32" {
        // Lane-addressed exchange (address / 4 = lane) within 32 lanes: a wave64's within its
        // half (the hardware's), the half this invocation's subgroup lane is in where the
        // subgroup has 64.
        let a = tr.vreg(ins.ds_addr() as u32)?;
        let k = tr.u(off16);
        let a = e(tr.b.i_add(u, None, a, k))?;
        let two = tr.u(2);
        let l = e(tr.b.shift_right_logical(u, None, a, two))?;
        let k31 = tr.u(31);
        let l = e(tr.b.bitwise_and(u, None, l, k31))?;
        let l = if tr.spec.wave64 {
            let me = tr.subgroup_lane()?;
            let k32 = tr.u(32);
            let half = e(tr.b.bitwise_and(u, None, me, k32))?;
            e(tr.b.bitwise_or(u, None, l, half))?
        } else {
            l
        };
        let v = tr.vreg(d0)?;
        if name == "ds_permute_b32" {
            tr.warn(format!("{:#x}: ds_permute_b32 approximated as a backward permute", ins.pc));
        }
        let (r, _) = tr.lane_fetch_active(v, l)?;
        return tr.set_vreg(vd, r);
    }
    if name.ends_with("_addtid_b32") && tr.lds.is_none() {
        // A stage without LDS (vertex, pixel): the lane-addressed forms are
        // the compiler's register spills (address M0 + offset + lane * 4,
        // each lane its own dword), held in a private array per invocation.
        // Dropped before, the spilled values read back as stale registers:
        // pixel shaders that spill (many) computed garbage after the spill
        // (1-2's crystal creatures wrote negative colors and bloomed into
        // vertical streaks).
        let arr = tr.spill_var();
        // (A compute program's, with LDS for nothing else: the slot is known, `T::spill_slots`.)
        let slot = if let Some(&s) = tr.spill_slots.get(&ins.pc) {
            tr.u(s)
        } else {
            let m0 = tr.sreg(crate::OP_M0 as u32)?;
            let k = tr.u(off16);
            let a = e(tr.b.i_add(u, None, m0, k))?;
            let k7 = tr.u(7);
            let slot = e(tr.b.shift_right_logical(u, None, a, k7))?;
            let km = tr.u(crate::translate::SPILL_SLOTS - 1);
            e(tr.b.bitwise_and(u, None, slot, km))?
        };
        let pp = tr.b.type_pointer(None, StorageClass::Private, u);
        let p = e(tr.b.access_chain(pp, None, arr, [slot]))?;
        if name.starts_with("ds_read") {
            let v = e(tr.b.load(u, None, p, None, []))?;
            return tr.set_vreg(vd, v);
        }
        let act = tr.active()?;
        let v = tr.vreg(d0)?;
        return tr.guarded(act, &mut |tr| ok(tr.b.store(p, v, None, [])));
    }
    let Some(lds) = tr.lds else {
        tr.warn(format!("{:#x}: {name} without LDS", ins.pc));
        return Ok(());
    };
    tr.lds_order(ins.pc, !name.starts_with("ds_read"))?;
    let p_wg = tr.b.type_pointer(None, StorageClass::Workgroup, u);
    let mut addr = tr.vreg(ins.ds_addr() as u32)?;
    if name.ends_with("_addtid_b32") {
        // Address = M0 base + offset + lane id * 4.
        let m0 = tr.sreg(crate::OP_M0 as u32)?;
        let lane = tr.lane()?;
        let k4 = tr.u(4);
        let t = e(tr.b.i_mul(u, None, lane, k4))?;
        addr = e(tr.b.i_add(u, None, m0, t))?;
    }
    let two = tr.u(2);
    let _ = (p_wg, lds);
    let elem = |tr: &mut T, byte: Word| -> R<Word> {
        let i = e(tr.b.shift_right_logical(u, None, byte, two))?;
        tr.lds_ptr(i)
    };
    let add = |tr: &mut T, a: Word, k: u32| -> R<Word> {
        let kk = tr.u(k);
        e(tr.b.i_add(u, None, a, kk))
    };
    let act = tr.active()?;
    let nwords = |n: &str| -> u32 {
        if n.ends_with("b128") {
            4
        } else if n.ends_with("b96") {
            3
        } else if n.ends_with("b64") {
            2
        } else {
            1
        }
    };
    match name {
        "ds_write_b32" | "ds_write_b64" | "ds_write_b96" | "ds_write_b128" | "ds_write_addtid_b32" => {
            let n = nwords(name);
            tr.guarded(act, &mut |tr| {
                let a = add(tr, addr, off16)?;
                for k in 0..n {
                    let ak = add(tr, a, k * 4)?;
                    let p = elem(tr, ak)?;
                    let v = tr.vreg(d0 + k)?;
                    ok(tr.b.store(p, v, None, []))?;
                }
                Ok(())
            })?;
        }
        "ds_write2_b32" | "ds_write2st64_b32" | "ds_write2_b64" | "ds_write2st64_b64" => {
            let st = if name.contains("st64") { 64 } else { 1 };
            let esz = if name.ends_with("b64") { 8 } else { 4 };
            tr.guarded(act, &mut |tr| {
                for (off, src) in [(ins.ds_offset0(), d0), (ins.ds_offset1(), d1)] {
                    let a = add(tr, addr, off * esz * st)?;
                    for w in 0..(esz / 4) {
                        let aw = add(tr, a, w * 4)?;
                        let p = elem(tr, aw)?;
                        let v = tr.vreg(src + w)?;
                        ok(tr.b.store(p, v, None, []))?;
                    }
                }
                Ok(())
            })?;
        }
        "ds_write_b8" | "ds_write_b16" | "ds_write_b8_d16_hi" | "ds_write_b16_d16_hi" => {
            let nb = if name.contains("b8") { 8 } else { 16 };
            tr.guarded(act, &mut |tr| {
                let a = add(tr, addr, off16)?;
                let p = elem(tr, a)?;
                let mut v = tr.vreg(d0)?;
                if name.ends_with("_hi") {
                    let k16 = tr.u(16);
                    v = e(tr.b.shift_right_logical(u, None, v, k16))?;
                }
                let k3 = tr.u(3);
                let sub = e(tr.b.bitwise_and(u, None, a, k3))?;
                let sh = e(tr.b.shift_left_logical(u, None, sub, k3))?;
                let m = tr.u((1u32 << nb) - 1);
                let mask = e(tr.b.shift_left_logical(u, None, m, sh))?;
                let vm = e(tr.b.bitwise_and(u, None, v, m))?;
                let vs = e(tr.b.shift_left_logical(u, None, vm, sh))?;
                let scope = tr.u(spirv::Scope::Workgroup as u32);
                let sem = tr.u(0);
                let nm = e(tr.b.not(u, None, mask))?;
                e(tr.b.atomic_and(u, None, p, scope, sem, nm))?;
                e(tr.b.atomic_or(u, None, p, scope, sem, vs))?;
                Ok(())
            })?;
        }
        "ds_read_b32" | "ds_read_b64" | "ds_read_b96" | "ds_read_b128" | "ds_read_addtid_b32" => {
            let n = nwords(name);
            let a = add(tr, addr, off16)?;
            for k in 0..n {
                let ak = add(tr, a, k * 4)?;
                let p = elem(tr, ak)?;
                let v = e(tr.b.load(u, None, p, None, []))?;
                tr.set_vreg(vd + k, v)?;
            }
        }
        "ds_read2_b32" | "ds_read2st64_b32" | "ds_read2_b64" | "ds_read2st64_b64" => {
            let st = if name.contains("st64") { 64 } else { 1 };
            let esz = if name.ends_with("b64") { 8 } else { 4 };
            let mut dst = vd;
            for off in [ins.ds_offset0(), ins.ds_offset1()] {
                let a = add(tr, addr, off * esz * st)?;
                for w in 0..(esz / 4) {
                    let aw = add(tr, a, w * 4)?;
                    let p = elem(tr, aw)?;
                    let v = e(tr.b.load(u, None, p, None, []))?;
                    tr.set_vreg(dst, v)?;
                    dst += 1;
                }
            }
        }
        "ds_read_u8" | "ds_read_i8" | "ds_read_u16" | "ds_read_i16" | "ds_read_u8_d16" | "ds_read_u8_d16_hi" | "ds_read_i8_d16" | "ds_read_i8_d16_hi" | "ds_read_u16_d16" | "ds_read_u16_d16_hi" => {
            let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
            let nb = if base.ends_with('8') { 8 } else { 16 };
            let a = add(tr, addr, off16)?;
            let p = elem(tr, a)?;
            let w = e(tr.b.load(u, None, p, None, []))?;
            let k3 = tr.u(3);
            let sub = e(tr.b.bitwise_and(u, None, a, k3))?;
            let sh = e(tr.b.shift_left_logical(u, None, sub, k3))?;
            let kw = tr.u(nb);
            let r = if base.contains("_i") { e(tr.b.bit_field_s_extract(u, None, w, sh, kw))? } else { e(tr.b.bit_field_u_extract(u, None, w, sh, kw))? };
            let r = if name.contains("_d16") {
                // d16: the value (as 16 bits) replaces the low or high half; the other half stays.
                let old = tr.vreg(vd)?;
                let m = tr.u(0xFFFF);
                let r16 = e(tr.b.bitwise_and(u, None, r, m))?;
                if name.ends_with("_hi") {
                    let k16 = tr.u(16);
                    let hi = e(tr.b.shift_left_logical(u, None, r16, k16))?;
                    let keep = e(tr.b.bitwise_and(u, None, old, m))?;
                    e(tr.b.bitwise_or(u, None, keep, hi))?
                } else {
                    let mh = tr.u(0xFFFF_0000);
                    let keep = e(tr.b.bitwise_and(u, None, old, mh))?;
                    e(tr.b.bitwise_or(u, None, keep, r16))?
                }
            } else {
                r
            };
            tr.set_vreg(vd, r)?;
        }
        n if n.ends_with("_u32") || n.ends_with("_i32") || n.ends_with("_b32") || matches!(n.trim_start_matches("ds_").replace("_rtn", "").as_str(), "min_f32" | "max_f32" | "add_f32" | "cmpst_f32") => {
            // Atomics; only active lanes perform them (float min/max, add and compare-store by
            // compare-exchange, `atomic_emulated`).
            let rtn = n.contains("_rtn_");
            let op = n.trim_start_matches("ds_").replace("_rtn", "");
            let signed = op.ends_with("_i32");
            let op = match op.as_str() {
                "min_f32" => "fmin".to_string(),
                "max_f32" => "fmax".to_string(),
                "add_f32" => "fadd".to_string(),
                "cmpst_f32" => "cmpst".to_string(),
                o => o.to_string(),
            };
            let op = op.trim_end_matches("_u32").trim_end_matches("_i32").trim_end_matches("_b32").to_string();
            let op = match op.as_str() {
                "min" if signed => "smin".to_string(),
                "max" if signed => "smax".to_string(),
                "min" => "umin".to_string(),
                "max" => "umax".to_string(),
                "wrxchg" => "swap".to_string(),
                "cmpst" => "cmpswap".to_string(),
                o => o.to_string(),
            };
            let mut unsupported = false;
            tr.in_lane_order(ins.pc, rtn, act, &mut |tr| {
                let a = add(tr, addr, off16)?;
                let p = elem(tr, a)?;
                let v = tr.vreg(d0)?;
                // ds_cmpst: data0 = compare value, data1 = new value.
                let (v, cmp) = if op == "cmpswap" { (tr.vreg(d1)?, Some(v)) } else { (v, None) };
                let old = match atomic_op(tr, &op, p, spirv::Scope::Workgroup, v, cmp)? {
                    Some(o) => Some(o),
                    None => atomic_emulated(tr, &op, p, v)?,
                };
                match old {
                    Some(old) if rtn => tr.set_vreg_raw(vd, old)?,
                    Some(_) => {}
                    None => unsupported = true,
                }
                Ok(())
            })?;
            if unsupported {
                tr.warn(format!("{:#x}: unsupported {name}", ins.pc));
            }
        }
        n if matches!(n.trim_start_matches("ds_").replace("_rtn", "").as_str(), "add_u64" | "sub_u64" | "or_b64" | "and_b64" | "xor_b64") => {
            // 64-bit atomics on two 32-bit LDS dwords: the bitwise ones dword by dword (each bit
            // on its own, so the same memory); add and subtract on the low dword, then the high
            // one with the carry (borrow) of what the low one's atomic returned, so every
            // lane's operation lands whole whatever the order. A returned old value is each
            // dword's own (the pair is no snapshot).
            let rtn = n.contains("_rtn_");
            let op = n.trim_start_matches("ds_").replace("_rtn", "");
            let op = op[..op.len() - 4].to_string();
            tr.guarded(act, &mut |tr| {
                let a = add(tr, addr, off16)?;
                let k4 = tr.u(4);
                let a1 = e(tr.b.i_add(u, None, a, k4))?;
                let (p0, p1) = (elem(tr, a)?, elem(tr, a1)?);
                let (v0, v1) = (tr.vreg(d0)?, tr.vreg(d0 + 1)?);
                let ws = spirv::Scope::Workgroup;
                let (o0, o1) = match op.as_str() {
                    "add" | "sub" => {
                        let o0 = atomic_op(tr, &op, p0, ws, v0, None)?.ok_or("LDS add")?;
                        let bt = tr.t.bool_;
                        let carry = if op == "add" {
                            let sum = e(tr.b.i_add(u, None, o0, v0))?;
                            e(tr.b.u_less_than(bt, None, sum, o0))?
                        } else {
                            e(tr.b.u_less_than(bt, None, o0, v0))?
                        };
                        let (one, z) = (tr.u(1), tr.u(0));
                        let c = e(tr.b.select(u, None, carry, one, z))?;
                        let v1c = e(tr.b.i_add(u, None, v1, c))?;
                        let o1 = atomic_op(tr, &op, p1, ws, v1c, None)?.ok_or("LDS add")?;
                        (o0, o1)
                    }
                    _ => {
                        let o0 = atomic_op(tr, &op, p0, ws, v0, None)?.ok_or("LDS bitwise atomic")?;
                        let o1 = atomic_op(tr, &op, p1, ws, v1, None)?.ok_or("LDS bitwise atomic")?;
                        (o0, o1)
                    }
                };
                if rtn {
                    tr.set_vreg_raw(vd, o0)?;
                    tr.set_vreg_raw(vd + 1, o1)?;
                }
                Ok(())
            })?;
        }
        n if lds_x2_locked(n).is_some() => {
            let op = lds_x2_locked(n).unwrap_or_default();
            let rtn = n.contains("_rtn_");
            tr.guarded(act, &mut |tr| {
                let a = add(tr, addr, off16)?;
                let i = e(tr.b.shift_right_logical(u, None, a, two))?;
                let v = [tr.vreg(d0)?, tr.vreg(d0 + 1)?];
                // ds_cmpst: data0 = compare value, data1 = new value.
                let (v, cmp) = if op == "cmpswap" { ([tr.vreg(d1)?, tr.vreg(d1 + 1)?], Some(v)) } else { (v, None) };
                let (o0, o1) = atomics::lds_locked_x2(tr, op, i, v, cmp)?.ok_or("LDS 64-bit atomic")?;
                if rtn {
                    tr.set_vreg_raw(vd, o0)?;
                    tr.set_vreg_raw(vd + 1, o1)?;
                }
                Ok(())
            })?;
        }
        "ds_append" | "ds_consume" => {
            // LDS append / consume: the counter is the dword at M0 + offset (compilers put the
            // counter's LDS address in M0, LLVM's DS_APPEND). The pre-op value returned, as GDS.
            let append = name == "ds_append";
            let m0 = tr.sreg(crate::OP_M0 as u32)?;
            let a = add(tr, m0, off16)?;
            let p = elem(tr, a)?;
            if tr.wave_masks {
                return wave_append(tr, append, p, vd, act);
            }
            tr.guarded(act, &mut |tr| {
                let one = tr.u(1);
                let old = atomic_op(tr, if append { "add" } else { "sub" }, p, spirv::Scope::Workgroup, one, None)?.ok_or("LDS append")?;
                tr.set_vreg_raw(vd, old)
            })?;
        }
        _ => tr.warn(format!("{:#x}: unsupported {name}", ins.pc)),
    }
    Ok(())
}

/// 64-bit LDS atomics that need both dwords at once (`atomics::lds_locked_x2`), by the operation's
/// name there.
pub(super) fn lds_x2_locked(name: &str) -> Option<&'static str> {
    Some(match name {
        "ds_min_u64" | "ds_min_rtn_u64" => "umin",
        "ds_max_u64" | "ds_max_rtn_u64" => "umax",
        "ds_min_i64" | "ds_min_rtn_i64" => "smin",
        "ds_max_i64" | "ds_max_rtn_i64" => "smax",
        "ds_wrxchg_rtn_b64" => "swap",
        "ds_cmpst_b64" | "ds_cmpst_rtn_b64" => "cmpswap",
        _ => return None,
    })
}
