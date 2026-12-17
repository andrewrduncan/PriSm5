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
}

impl Base {
    /// A dword load's base, constant offset and dwords (None: no member of a run).
    fn of(ins: &Inst) -> Option<(Base, i32, u32)> {
        let name = ins.name()?;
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
        } else {
            return None;
        };
        // (The address loses its low bits after the offset is added: whole dwords apart only.)
        (off % 4 == 0).then_some((base, off, n))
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
        }
    }
}

/// The runs of two loads or more among a block's instructions, by each load's pc.
pub(in crate::translate) fn page_runs<'a>(block: impl Iterator<Item = &'a Inst>) -> HashMap<u32, Member> {
    let mut out = HashMap::default();
    if !on() {
        return out;
    }
    let block: Vec<&Inst> = block.collect();
    for (i, first) in block.iter().enumerate() {
        if out.contains_key(&first.pc) {
            continue;
        }
        let Some((base, off, n)) = Base::of(first) else { continue };
        let (mut lo, mut hi) = (off, off + 4 * n as i32);
        let mut members = vec![(first.pc, off)];
        let mut last = i;
        if !base.ends(first) {
            for (k, ins) in block.iter().enumerate().skip(i + 1) {
                if k - last > REACH {
                    break;
                }
                if let Some((_, o, n)) = Base::of(ins).filter(|m| m.0 == base) {
                    let (l, h) = (lo.min(o), hi.max(o + 4 * n as i32));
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
        if members.len() > 1 {
            for (pc, o) in members {
                out.insert(pc, Member { run: first.pc, min: lo, bytes: (hi - lo) as u32, at: (o - lo) as u32 });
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
/// the table does not map are reported for the invocations `act` holds in.
pub(super) fn span(tr: &mut T, a: Word, bytes: u32, act: Word) -> R<Span> {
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
    let v = either(tr, one, &[u64t, b], &mut |_| Ok(vec![near, ok0]), &mut |tr| {
        let (dev1, ok1) = pt_translate(tr, last, None)?;
        // `far + at` for the last dword (at = bytes - 4) is its address; on the zero page the
        // second page's first byte is the page's first.
        let there = e(tr.b.i_sub(u64t, None, dev1, end))?;
        let page = tr.u64c(PAGE as u64);
        let zl = e(tr.b.i_add(u64t, None, z, low64))?;
        let zl = e(tr.b.i_sub(u64t, None, zl, page))?;
        let far = e(tr.b.select(u64t, None, ok1, there, zl))?;
        Ok(vec![far, ok1])
    })?;
    let all = e(tr.b.logical_and(b, None, ok0, v[1]))?;
    let miss = e(tr.b.logical_not(b, None, all))?;
    let miss = e(tr.b.logical_and(b, None, miss, act))?;
    let which = e(tr.b.select(u64t, None, ok0, last, a))?;
    report_miss(tr, miss, which)?;
    Ok(Span { low, near, far: v[0], one })
}

/// The `n` dwords from byte `at` of a run.
pub(super) fn span_dwords(tr: &mut T, s: Span, at: u32, n: u32) -> R<Vec<Word>> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let pty = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
    let read = |tr: &mut T, dev: Word| -> R<Word> {
        let p = e(tr.b.convert_u_to_ptr(pty, None, dev))?;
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
            let s = span(tr, a, m.bytes, act)?;
            tr.page_spans.insert(m.run, s);
            s
        }
    };
    span_dwords(tr, s, m.at, n).map(Some)
}
