//! Runs of loads from one base address, which look their pages up once.
//!
//! A program reads a structure field by field: `global_load`s (or `s_load`s) at constant offsets
//! from registers that do not change in between. Within [`PAGE`] bytes the fields lie on two
//! pages at most, so the first load of such a run looks up the pages of its lowest and highest
//! dword ([`Span`]), and every load takes its address from them. (A lookup for each load was most
//! of what STAR WARS Galactic Racer's costliest programs ran, 2026-12-17.)

use super::*;
use crate::{HashMap, OP_EXEC_HI, OP_EXEC_LO};

const PAGE: u32 = 1 << crate::translate::PT_PAGE_SHIFT;
/// The most instructions between two loads of a run: a run's addresses stay in registers.
const REACH: usize = 128;

/// `DS_PAGE_RUNS=0`: each load looks its own address up.
fn on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_PAGE_RUNS").ok().as_deref() != Some("0"))
}

/// `DS_BUF_RUNS`, bits (both since 2026-12-28; 0: neither). 1: the vector loads through one V# that
/// is only known when the program runs, at constant offsets from the same index and offset registers, look their pages up once
/// ([`Base::Buf`]). Without it each dword of each load looks its own address up, and each
/// instruction the V#'s base as well: a record of four fields was seventeen lookups in GTA VI's
/// shading programs, which run to 80,000 instructions for the title's 16,000. 2: the same for
/// scalar loads through such a V# ([`Base::Sbuf`]), each of which looked up twice.
pub(in crate::translate) fn buf_runs() -> u32 {
    #[cfg(test)]
    if let Some(v) = BUF_RUNS_TEST.with(|c| c.get()) {
        return v;
    }
    let set = crate::translate::tr_set_now();
    if set & crate::translate::tr_set::GIVEN != 0 {
        return set / crate::translate::tr_set::BUF_RUNS & 3;
    }
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_BUF_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
}

#[cfg(test)]
thread_local! {
    /// [`buf_runs`] for the tests of this thread.
    pub(in crate::translate) static BUF_RUNS_TEST: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// A load's place in its run: the run's id, its lowest offset from the base registers and its
/// length in bytes, and where in it the load's first dword lies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::translate) struct Member {
    pub run: u32,
    pub min: i32,
    pub bytes: u32,
    pub at: u32,
}

/// The registers a load takes its base address from.
#[derive(Clone, Copy, PartialEq)]
enum Base {
    /// VADDR's pair.
    Lane(u16),
    /// SADDR's pair plus VADDR's offset.
    Both(u16, u16),
    /// An s_load's base pair.
    Scalar(u16),
    /// A buffer load's V# registers, its address registers (index, offset) as it has them, and its
    /// scalar offset.
    Buf { rsrc: u16, vaddr: u16, idxen: bool, offen: bool, soff: u16 },
    /// A scalar buffer load's V# registers and its scalar offset.
    Sbuf { sbase: u16, soff: u16 },
}

impl Base {
    /// A load's base, and the bytes it may read as offsets from it: from its constant offset on,
    /// up to an end (None: no member of a run). `rt`: whether a buffer load reads through the page
    /// table ([`run_load`]).
    fn of(ins: &Inst, rt: &dyn Fn(&Inst) -> bool) -> Option<(Base, i32, i32)> {
        let name = ins.name()?;
        if matches!(ins.enc, Enc::Mubuf | Enc::Mtbuf) {
            if !rt(ins) {
                return None;
            }
            // (What `mem_access` asks for, from the dword the address lies in: whole dwords; else
            // two dwords for bytes and halves, a format's 16 bytes at most and each dword of them
            // by bytes, from an address up to three bytes into its dword.)
            let kind = name.trim_start_matches('t').strip_prefix("buffer_load_")?;
            let bound = match kind {
                "dword" => 4,
                "dwordx2" => 8,
                "dwordx3" => 12,
                "dwordx4" => 16,
                k if k.starts_with("format_") => 24 + 3,
                _ => 8 + 3,
            };
            let base = Base::Buf { rsrc: ins.buf_srsrc(), vaddr: ins.buf_vaddr(), idxen: ins.buf_idxen(), offen: ins.buf_offen(), soff: ins.buf_soffset() };
            let off = ins.buf_offset() as i32;
            return Some((base, off, off + bound));
        }
        let (base, off, n) = if ins.enc == Enc::Global {
            let n = match name {
                "global_load_dword" => 1,
                "global_load_dwordx2" => 2,
                "global_load_dwordx3" => 3,
                "global_load_dwordx4" => 4,
                _ => return None,
            };
            let sa = ins.flat_saddr();
            (if sa < crate::OP_NULL { Base::Both(sa, ins.flat_addr()) } else { Base::Lane(ins.flat_addr()) }, ins.flat_offset(), n)
        } else if ins.enc == Enc::Smem && name.starts_with("s_load_dword") && ins.smem_soffset() == crate::OP_NULL {
            (Base::Scalar(ins.smem_sbase()), ins.smem_offset(), smem_dwords(name))
        } else if ins.enc == Enc::Smem && name.starts_with("s_buffer_load_dword") && rt(ins) {
            (Base::Sbuf { sbase: ins.smem_sbase(), soff: ins.smem_soffset() }, ins.smem_offset(), smem_dwords(name))
        } else {
            return None;
        };
        // (The address loses its low bits after the offset is added: whole dwords apart only.)
        (off % 4 == 0).then_some((base, off, off + 4 * n as i32))
    }

    /// Whether `ins` may change the base (or, for loads by lane, which lanes take part).
    fn ends(self, ins: &Inst) -> bool {
        let name = ins.base_name().unwrap_or("");
        if name.is_empty() || name.contains("movrel") || name.contains("swap") {
            return true;
        }
        let memory = matches!(ins.enc, Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Global | Enc::Flat | Enc::Scratch | Enc::Ds);
        let lane = |v: u16| {
            // (A fifth register: the residency word of a load that asks for it.)
            crate::translate::vgpr_def(ins, v).is_some() || memory && ins.vdst() + 4 == v
        };
        let scalar = |s: u16| crate::translate::writes_sgpr(ins, s);
        let exec = || scalar(OP_EXEC_LO) || scalar(OP_EXEC_HI);
        match self {
            Base::Lane(v) => lane(v) || lane(v + 1) || exec(),
            Base::Both(s, v) => scalar(s) || scalar(s + 1) || lane(v) || exec(),
            Base::Scalar(s) => scalar(s) || scalar(s + 1),
            Base::Sbuf { sbase, soff } => (0..4).any(|k| scalar(sbase + k)) || scalar(soff),
            Base::Buf { rsrc, vaddr, idxen, offen, soff } => {
                (0..4).any(|k| scalar(rsrc + k)) || scalar(soff) || (idxen || offen) && lane(vaddr) || idxen && offen && lane(vaddr + 1) || exec()
            }
        }
    }
}

/// The runs of two loads or more among a block's instructions, by each load's pc. (A buffer load
/// is a run alone too: its dwords share the lookup, and the run's reports where the table maps
/// nothing, in place of a lookup of the V#'s base.)
pub(in crate::translate) fn page_runs<'a>(block: impl Iterator<Item = &'a Inst>, rt: &dyn Fn(&Inst) -> bool) -> HashMap<u32, Member> {
    let mut out = HashMap::default();
    if !on() {
        return out;
    }
    let block: Vec<&Inst> = block.collect();
    for (i, first) in block.iter().enumerate() {
        if out.contains_key(&first.pc) {
            continue;
        }
        let Some((base, off, end)) = Base::of(first, rt) else { continue };
        let buf = matches!(base, Base::Buf { .. });
        let (mut lo, mut hi) = (off, end);
        let mut members = vec![(first.pc, off)];
        let mut last = i;
        if !base.ends(first) {
            for (k, ins) in block.iter().enumerate().skip(i + 1) {
                if k - last > REACH {
                    break;
                }
                // (A buffer's loads whole dwords apart: its address may lie inside a dword, and
                // each load begins with the dword its own lies in.)
                if let Some((_, o, end)) = Base::of(ins, rt).filter(|m| m.0 == base && (m.1 - off) % 4 == 0) {
                    let (l, h) = (lo.min(o), hi.max(end));
                    if (h - l) as u32 <= PAGE && !out.contains_key(&ins.pc) {
                        (lo, hi, last) = (l, h, k);
                        members.push((ins.pc, o));
                    }
                }
                if base.ends(ins) {
                    break;
                }
            }
        }
        if members.len() > 1 || buf {
            for (pc, o) in members {
                out.insert(pc, Member { run: first.pc, min: lo, bytes: ((hi - lo) as u32).next_multiple_of(4), at: (o - lo) as u32 });
            }
        }
    }
    out
}

/// A run's pages, looked up: the byte `at` of the run lies at `near + at` while `low + at` is
/// short of a page, else at `far + at`. An unmapped page is the zero page, so that its loads
/// read 0.
#[derive(Clone, Copy)]
pub(in crate::translate) struct Span {
    /// The run's first byte within its page (u32).
    low: Word,
    near: Word,
    far: Word,
    /// Whether the run lies on one page.
    one: Word,
}

/// Looks up the pages of the `bytes` at guest address `a` (dword aligned, a page at most). Those
/// the table does not map are reported for the invocations `act` holds in; the second page, with
/// `need`, only where that many bytes from `a` reach it.
pub(super) fn span(tr: &mut T, a: Word, bytes: u32, act: Word, need: Option<Word>) -> R<Span> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let (dev0, ok0) = pt_translate(tr, a, None)?;
    let z = zero_page(tr)?;
    let near = e(tr.b.select(u64t, None, ok0, dev0, z))?;
    let m = tr.u64c(PAGE as u64 - 1);
    let low64 = e(tr.b.bitwise_and(u64t, None, a, m))?;
    let low = e(tr.b.u_convert(u, None, low64))?;
    let fit = tr.u(PAGE - bytes);
    let one = e(tr.b.u_less_than_equal(b, None, low, fit))?;
    let end = tr.u64c(bytes as u64 - 4);
    let last = e(tr.b.i_add(u64t, None, a, end))?;
    // (One dword lies on one page. Only with `buf_runs`: two loads of one dword were a run before.)
    if bytes == 4 && buf_runs() != 0 {
        let miss = e(tr.b.logical_not(b, None, ok0))?;
        let miss = e(tr.b.logical_and(b, None, miss, act))?;
        report_miss(tr, miss, a)?;
        return Ok(Span { low, near, far: near, one });
    }
    let v = either(tr, one, &[u64t, b], &mut |_| Ok(vec![near, ok0]), &mut |tr| {
        let (dev1, ok1) = pt_translate(tr, last, None)?;
        // `far + at` for the last dword (at = bytes - 4) is its address; on the zero page the
        // second page's first byte is the page's first.
        let there = e(tr.b.i_sub(u64t, None, dev1, end))?;
        let page = tr.u64c(PAGE as u64);
        let zl = e(tr.b.i_add(u64t, None, z, low64))?;
        let zl = e(tr.b.i_sub(u64t, None, zl, page))?;
        let far = e(tr.b.select(u64t, None, ok1, there, zl))?;
        let ok1 = match need {
            Some(need) => {
                let reach = e(tr.b.i_add(u, None, low, need))?;
                let page = tr.u(PAGE);
                let short = e(tr.b.u_less_than_equal(b, None, reach, page))?;
                e(tr.b.logical_or(b, None, ok1, short))?
            }
            None => ok1,
        };
        Ok(vec![far, ok1])
    })?;
    let all = e(tr.b.logical_and(b, None, ok0, v[1]))?;
    let miss = e(tr.b.logical_not(b, None, all))?;
    let miss = e(tr.b.logical_and(b, None, miss, act))?;
    let which = e(tr.b.select(u64t, None, ok0, last, a))?;
    report_miss(tr, miss, which)?;
    Ok(Span { low, near, far: v[0], one })
}

/// The device address of byte `rel` (u32, less than the run's length) of a run.
pub(super) fn span_byte(tr: &mut T, s: Span, rel: Word) -> R<Word> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let at = e(tr.b.i_add(u, None, s.low, rel))?;
    let page = tr.u(PAGE);
    let first = e(tr.b.u_less_than(b, None, at, page))?;
    let base = e(tr.b.select(u64t, None, first, s.near, s.far))?;
    let rel = e(tr.b.u_convert(u64t, None, rel))?;
    e(tr.b.i_add(u64t, None, base, rel))
}

/// Whether `ins` is a buffer load through a V# only known when the program runs, of the kinds
/// [`buf_runs`] gathers into runs.
pub(in crate::translate) fn run_load(tr: &T, ins: &Inst) -> bool {
    let on = buf_runs();
    if on == 0 || tr.spec.pt_linear {
        return false;
    }
    let name = ins.name().unwrap_or("");
    match ins.enc {
        Enc::Mubuf | Enc::Mtbuf if on & 1 != 0 => {
            // (Not to LDS, which restores its register, nor with a status register.)
            let (lds, tfe) = (ins.enc == Enc::Mubuf && bits(ins.w0, 16, 1) != 0, bits(ins.w1, 23, 1) != 0);
            name.trim_start_matches('t').starts_with("buffer_load_") && !lds && !tfe && tr.plan.inst_res.get(&ins.pc).is_some_and(|&(r, _)| gpu_resolved(tr, r))
        }
        // (`smem_inner`: its V# in the registers alone, `gpu_sbuf`, or a resource read so.)
        Enc::Smem if on & 2 != 0 => name.starts_with("s_buffer_load_dword") && tr.plan.inst_res.get(&ins.pc).is_none_or(|&(r, _)| gpu_resolved(tr, r)),
        _ => false,
    }
}

/// Where a run of `bytes` from offset `off0` in a V#'s range begins, and whether its offsets wrap
/// around 4 GiB (offsets are 32 bits: a structure read from a negative one on). Such a run is of
/// the V#'s first bytes, which its loads past the wrap mean. Those before it mean bytes just under
/// 4 GiB from the V#'s base; they read 0, as any unmapped memory.
fn unwrapped(tr: &mut T, off0: Word, bytes: u32) -> R<(Word, Word)> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let (last, z) = (tr.u(0u32.wrapping_sub(bytes)), tr.u(0));
    let wraps = e(tr.b.u_greater_than(b, None, off0, last))?;
    Ok((e(tr.b.select(u, None, wraps, z, off0))?, wraps))
}

/// The `n` dwords of a scalar buffer load in a run ([`Base::Sbuf`]; None: it is in none). `base`:
/// its V#'s guest address, `off` the load's offset from it (whole dwords).
pub(super) fn sbuf_run(tr: &mut T, ins: &Inst, n: u32, base: Word, off: Word) -> R<Option<Vec<Word>>> {
    let Some(&m) = tr.page_runs.get(&ins.pc) else { return Ok(None) };
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    // (Whole dwords apart, and the registers the same for every load of the run: so is this.)
    let d = tr.u((m.min - ins.smem_offset()) as u32);
    let off0 = e(tr.b.i_add(u, None, off, d))?;
    let (_, wraps) = unwrapped(tr, off0, m.bytes)?;
    let act = tr.bool_c(true);
    let vals = run_dwords(tr, ins.pc, n, act, &mut |tr, _| {
        // (A load's place in the run is a constant: one that wraps begins below the V#'s base.)
        let o = e(tr.b.u_convert(u64t, None, off0))?;
        let a = e(tr.b.i_add(u64t, None, base, o))?;
        let below = tr.u64c((1u64 << 32).wrapping_neg());
        let below = e(tr.b.i_add(u64t, None, a, below))?;
        e(tr.b.select(u64t, None, wraps, below, a))
    })?;
    let Some(vals) = vals else { return Ok(None) };
    let before = e(tr.b.u_greater_than_equal(b, None, off, off0))?;
    let before = e(tr.b.logical_and(b, None, wraps, before))?;
    let z = tr.u(0);
    vals.into_iter().map(|v| e(tr.b.select(u, None, before, z, v))).collect::<R<Vec<_>>>().map(Some)
}

/// A buffer load in a run ([`Base::Buf`]): the pages of its run, looked up at the run's first
/// load, for the instruction's accesses ([`T::rt_span`]: the pages, the offset in the V#'s range
/// the run begins at, its length). `addr`: the load's own byte offset in the range, `v` its V#.
pub(super) fn buf_span(tr: &mut T, ins: &Inst, v: crate::translate::RtVsharp, addr: Word) -> R<()> {
    let Some(&m) = tr.page_runs.get(&ins.pc) else { return Ok(()) };
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    // (The registers are the same for every load of the run: so is this.)
    let d = tr.u((m.min - ins.buf_offset() as i32) as u32);
    let off0 = e(tr.b.i_add(u, None, addr, d))?;
    let dw = tr.u(!3);
    let off0 = e(tr.b.bitwise_and(u, None, off0, dw))?;
    let (off0, _) = unwrapped(tr, off0, m.bytes)?;
    let s = match tr.page_spans.get(&m.run) {
        Some(&s) => s,
        None => {
            let o = e(tr.b.u_convert(u64t, None, off0))?;
            let a = e(tr.b.i_add(u64t, None, v.base, o))?;
            // (Reported where the run's first dword lies in the V#'s range.)
            let act = tr.active()?;
            let four = tr.u(4);
            let fits = e(tr.b.u_greater_than_equal(b, None, v.range, four))?;
            let lim = e(tr.b.i_sub(u, None, v.range, four))?;
            let le = e(tr.b.u_less_than_equal(b, None, off0, lim))?;
            let act = e(tr.b.logical_and(b, None, act, fits))?;
            let act = e(tr.b.logical_and(b, None, act, le))?;
            let s = span(tr, a, m.bytes, act, None)?;
            tr.page_spans.insert(m.run, s);
            s
        }
    };
    tr.rt_span = Some((s, off0, m.bytes));
    Ok(())
}

/// The `n` dwords from byte `at` of a run.
pub(super) fn span_dwords(tr: &mut T, s: Span, at: u32, n: u32) -> R<Vec<Word>> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let read = |tr: &mut T, dev: Word| -> R<Word> {
        let p = tr.guest_access_ptr(u, dev)?;
        let (ma, ops) = aligned(4);
        e(tr.b.load(u, None, p, vol(tr, ma), ops))
    };
    let split = &mut |tr: &mut T| -> R<Vec<Word>> {
        (0..n)
            .map(|j| {
                let k = at + 4 * j;
                // (low + k < PAGE)
                let room = tr.u(PAGE - k);
                let first = e(tr.b.u_less_than(b, None, s.low, room))?;
                let base = e(tr.b.select(u64t, None, first, s.near, s.far))?;
                let k = tr.u64c(k as u64);
                let dev = e(tr.b.i_add(u64t, None, base, k))?;
                let dev = checked_address(tr, dev)?;
                read(tr, dev)
            })
            .collect()
    };
    if n == 1 {
        return split(tr);
    }
    // (One page: the dwords side by side, which the driver joins into one load.)
    either(
        tr,
        s.one,
        &vec![u; n as usize],
        &mut |tr| {
            let k = tr.u64c(at as u64);
            let base = e(tr.b.i_add(u64t, None, s.near, k))?;
            let base = checked_address(tr, base)?;
            (0..n)
                .map(|j| {
                    let k = tr.u64c(4 * j as u64);
                    let dev = if j == 0 { base } else { e(tr.b.i_add(u64t, None, base, k))? };
                    read(tr, dev)
                })
                .collect()
        },
        split,
    )
}

/// The `n` dwords the load at `pc` reads if it is in a run (None: it is not). `address` gives the
/// guest address `min` bytes from the load's base registers, `act` the invocations taking part.
pub(super) fn run_dwords(tr: &mut T, pc: u32, n: u32, act: Word, address: &mut dyn FnMut(&mut T, i32) -> R<Word>) -> R<Option<Vec<Word>>> {
    let Some(&m) = tr.page_runs.get(&pc) else { return Ok(None) };
    let s = match tr.page_spans.get(&m.run) {
        Some(&s) => s,
        None => {
            let a = address(tr, m.min)?;
            let dw = tr.u64c(!3);
            let a = e(tr.b.bitwise_and(tr.t.u64, None, a, dw))?;
            let s = span(tr, a, m.bytes, act, None)?;
            tr.page_spans.insert(m.run, s);
            s
        }
    };
    span_dwords(tr, s, m.at, n).map(Some)
}
