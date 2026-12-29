//! Register spills to LDS of a compute program that uses LDS for nothing else.
//!
//! A compiler out of VGPRs keeps values in LDS by lane: `ds_write_addtid_b32` and
//! `ds_read_addtid_b32` address M0 + offset + lane x 4, so each lane has a dword of its own in a
//! slot of the wave's width. Taken as shared memory, each access after a write waited for the
//! wave's other lanes (`T::lds_order`), 42 times in one of Galactic Racer's programs of 32
//! threads. Where every access is one of these at a known place, no lane can see another's
//! dword: the slots are the lane's private variables, as they already are in vertex and pixel
//! programs, which have no LDS.

use crate::translate::{SPILL_SLOTS, writes_sgpr};
use crate::uniform::Cfg;
use crate::{Enc, HashMap, Inst, OP_LITERAL, OP_M0};

/// What M0 holds at a place in the program.
#[derive(Clone, Copy, PartialEq, Eq)]
enum M0 {
    /// Not reached yet.
    None,
    Const(u32),
    Unknown,
}

impl M0 {
    fn join(self, o: M0) -> M0 {
        match (self, o) {
            (M0::None, x) | (x, M0::None) => x,
            (a, b) if a == b => a,
            _ => M0::Unknown,
        }
    }

    fn after(self, i: &Inst) -> M0 {
        if !writes_sgpr(i, OP_M0) {
            return self;
        }
        match i.name() {
            Some("s_mov_b32") if i.sdst() == OP_M0 => match i.ssrc0() {
                c @ 128..=192 => M0::Const(u32::from(c) - 128),
                OP_LITERAL => i.lit.map_or(M0::Unknown, M0::Const),
                _ => M0::Unknown,
            },
            // (The form compilers write.)
            Some("s_movk_i32") if i.sdst() == OP_M0 => M0::Const(i.w0 as u16 as i16 as u32),
            _ => M0::Unknown,
        }
    }
}

/// The slot of each LDS access of `code` (by pc), where all of them are lane spills no other lane
/// can reach; empty where one may not be. `lds_bytes`: the program's LDS. For a workgroup of one
/// wave only (the caller's to see to): waves that share a workgroup share the slots.
pub(crate) fn slots(code: &[Inst], wave64: bool, lds_bytes: u32) -> HashMap<u32, u32> {
    let none = HashMap::default;
    let stride = if wave64 { 256 } else { 128 };
    let addtid = |i: &Inst| i.enc == Enc::Ds && !i.ds_gds() && matches!(i.name(), Some("ds_write_addtid_b32" | "ds_read_addtid_b32"));
    if !code.iter().any(addtid) {
        return none();
    }
    // (Lane exchanges touch no memory. FLAT may reach LDS through its aperture, and a buffer load
    // may write there.)
    let lds = |i: &Inst| match i.enc {
        Enc::Ds => !i.ds_gds() && !matches!(i.name(), Some("ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32")),
        Enc::Flat => true,
        Enc::Mubuf => i.w0 >> 16 & 1 != 0,
        _ => false,
    };
    if code.iter().any(|i| lds(i) && !addtid(i)) {
        return none();
    }
    let cfg = Cfg::new(code);
    let (nb, exit) = (cfg.starts.len(), cfg.exit());
    let mut at = vec![M0::None; nb];
    at[0] = M0::Unknown;
    let mut work = vec![0];
    while let Some(b) = work.pop() {
        let out = code[cfg.starts[b]..cfg.end(b)].iter().fold(at[b], |m, i| m.after(i));
        for &s in &cfg.succ[b] {
            if s != exit {
                let m = at[s].join(out);
                if m != at[s] {
                    at[s] = m;
                    work.push(s);
                }
            }
        }
    }
    // Every slot must start the same distance into its stride: then the dwords of two lanes, less
    // than a stride apart within a slot, never meet.
    let (mut out, mut phase) = (none(), None);
    for b in 0..nb {
        let mut m = at[b];
        for i in &code[cfg.starts[b]..cfg.end(b)] {
            if addtid(i) {
                let M0::Const(base) = m else { return none() };
                let a = base.wrapping_add(i.w0 & 0xFFFF);
                if a % 4 != 0 || *phase.get_or_insert(a % stride) != a % stride || a / stride >= SPILL_SLOTS || a + stride > lds_bytes {
                    return none();
                }
                out.insert(i.pc, a / stride);
            }
            m = m.after(i);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{Asm, Src::*};

    fn found(wave64: bool, f: impl FnOnce(&mut Asm)) -> Vec<u32> {
        let mut a = Asm::new();
        f(&mut a);
        a.end();
        let mut s: Vec<(u32, u32)> = slots(&crate::decode_program(&a.words()).unwrap(), wave64, 1024).into_iter().collect();
        s.sort_unstable();
        s.into_iter().map(|(_, slot)| slot).collect()
    }

    fn write(a: &mut Asm, off: u16) {
        a.ds("ds_write_addtid_b32", 0, 0, 2, 0, off);
    }

    fn read(a: &mut Asm, off: u16) {
        a.ds("ds_read_addtid_b32", 4, 0, 0, 0, off);
    }

    #[test]
    fn spills_at_known_places_are_the_lanes_own() {
        let two = |a: &mut Asm| {
            a.sop1("s_mov_b32", OP_M0, I(16));
            write(a, 16);
            write(a, 16 + 256);
            // M0 lent to something else and set again.
            a.sop1("s_mov_b32", OP_M0, S(3));
            a.sopk("s_movk_i32", OP_M0, 16);
            read(a, 16);
        };
        assert_eq!(found(false, two), [0, 2, 0]);
        assert_eq!(found(true, two), [0, 1, 0]);
        // M0 set on both sides of a branch: the same value, or two.
        let sides = |other: i32| {
            move |a: &mut Asm| {
                a.sop1("s_mov_b32", OP_M0, I(0));
                a.sopp("s_cbranch_scc1", 1);
                a.sop1("s_mov_b32", OP_M0, I(other));
                write(a, 128);
            }
        };
        assert_eq!(found(false, sides(0)), [1]);
        assert_eq!(found(false, sides(32)), []);
    }

    #[test]
    fn lds_another_lane_may_reach_stays_memory() {
        let with = |f: fn(&mut Asm)| {
            found(false, move |a| {
                a.sop1("s_mov_b32", OP_M0, I(0));
                write(a, 128);
                f(a);
                read(a, 128);
            })
        };
        assert_eq!(with(|_| ()), [1, 1]);
        // An access at an address of the lane's.
        assert_eq!(with(|a| a.ds("ds_read_b32", 5, 1, 0, 0, 0)), []);
        // M0 not known.
        assert_eq!(with(|a| a.sop1("s_mov_b32", OP_M0, S(3))), []);
        // A slot that overlaps another: lane 1's dword there is lane 0's here.
        assert_eq!(with(|a| write(a, 132)), []);
        // A slot past the program's LDS.
        assert_eq!(with(|a| write(a, 1024)), []);
        // M0 never set.
        assert_eq!(found(false, |a| write(a, 0)), []);
        // Slots of 32 lanes in a wave of 64: the upper half's first dword is the next slot's.
        assert_eq!(
            found(true, |a| {
                a.sop1("s_mov_b32", OP_M0, I(0));
                write(a, 0);
                write(a, 128);
            }),
            []
        );
    }
}
