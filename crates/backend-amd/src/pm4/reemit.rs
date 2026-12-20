//! Guest register state -> host register writes for one draw (DESIGN.md §9.2).
//!
//! The guest state is the draw's nonzero context, SH and UCONFIG registers (what the capture's
//! register sets hold). Each goes through [`regmap::convert`]. The host IB starts with
//! [`clear_state`] and then the graphics preamble, so a register the guest leaves at zero keeps the
//! host's golden or preamble value. Host-owned registers whose guest values mean nothing on the
//! host (CU masks, instruction prefetch, parameter-cache allocation) come from [`HOST_GFX1151`]. The
//! caller then overlays what the backend owns: program addresses and resources from the lift,
//! user data, rings, and render targets and depth redirected to host-layout shadows.

use super::regmap::{self, Unknown};
use super::Ib;
use std::collections::BTreeMap;

/// Host-owned registers RADV writes for an NGG + PS pipeline on gfx11.5 whose guest counterparts
/// (CU masks, gfx10.3 field layouts, the PS5 OS's parameter-cache setup) do not carry over:
/// RSRC4_PS (INST_PREF_SIZE 3), RSRC4_GS (CU_EN, INST_PREF_SIZE), RSRC3_GS (CU mask, wave limit),
/// GE_PC_ALLOC (late-alloc parameter-cache lines; the guest never writes it).
pub const HOST_GFX1151: [(u32, u32); 4] = [(0xb004, 0x0003_0000), (0xb204, 0x06e4_0001), (0xb21c, 0x003f_fffd), (0x30980, 0x0000_03ff)];

/// CLEAR_STATE: every context register to the kernel's golden value. Goes before the preamble.
pub fn clear_state(ib: &mut Ib) {
    ib.w.extend_from_slice(&[super::pkt3(0x12, 0), 0]);
}

/// The host register state for one draw, by byte address.
#[derive(Default, Clone, Debug)]
pub struct State {
    pub regs: BTreeMap<u32, u32>,
}

/// What the conversion did with the guest registers.
#[derive(Default, Debug)]
pub struct Report {
    pub written: usize,
    pub dropped: usize,
    /// Compute SH registers (0xB800..0xBFFF) in the guest set: the compute side's, not the draw's.
    pub compute: usize,
    /// (guest address, guest value, lost bits): guest fields the host register lacks.
    pub lost: Vec<(u32, u32, u32)>,
    /// Guest registers the map does not know (address, value).
    pub unknown: Vec<(u32, u32)>,
}

impl State {
    /// The host state of a guest register set (nonzero registers by byte address).
    pub fn from_guest(guest: impl IntoIterator<Item = (u32, u32)>) -> (Self, Report) {
        let mut s = State::default();
        let mut r = Report::default();
        for (a, v) in guest {
            if (0xb800..0xc000).contains(&a) {
                r.compute += 1;
                continue;
            }
            match regmap::convert(a, v) {
                Ok(Some(w)) => {
                    if w.lost != 0 {
                        r.lost.push((a, v, w.lost));
                    }
                    s.regs.insert(w.addr, w.value);
                    r.written += 1;
                }
                Ok(None) => r.dropped += 1,
                Err(Unknown(a)) => r.unknown.push((a, v)),
            }
        }
        for (a, v) in HOST_GFX1151 {
            s.regs.insert(a, v);
        }
        (s, r)
    }

    pub fn set(&mut self, addr: u32, vals: &[u32]) {
        for (i, &v) in vals.iter().enumerate() {
            self.regs.insert(addr + 4 * i as u32, v);
        }
    }

    /// Every register in address runs: SET_CONTEXT_REG, SET_SH_REG (gfx) and SET_UCONFIG_REG,
    /// with VGT_PRIMITIVE_TYPE through SET_UCONFIG_REG_INDEX (index 1) as gfx9+ requires.
    pub fn emit(&self, ib: &mut Ib) {
        let mut run: Vec<u32> = Vec::new();
        let mut start = 0u32;
        let flush = |ib: &mut Ib, start: u32, run: &mut Vec<u32>| {
            if run.is_empty() {
                return;
            }
            match start {
                0x28000..=0x28fff => ib.ctx(start, run),
                0xb000..=0xbfff => ib.sh_gfx(start, run),
                0x30000..=0x3ffff => ib.uconfig(start, run),
                _ => panic!("reemit: register {start:#x} outside the context, SH and UCONFIG spaces"),
            }
            run.clear();
        };
        let space = |a: u32| match a {
            0x28000..=0x28fff => 0,
            0xb000..=0xbfff => 1,
            _ => 2,
        };
        for (&a, &v) in &self.regs {
            if a == 0x30908 {
                flush(ib, start, &mut run);
                ib.uconfig_index(a, 1, v);
                continue;
            }
            if run.is_empty() || a != start + 4 * run.len() as u32 || space(a) != space(start) {
                flush(ib, start, &mut run);
                start = a;
            }
            run.push(v);
        }
        flush(ib, start, &mut run);
    }
}

/// Parses register set `id` of a DS_CAPTURE_REGS `regsets-<flip>.txt` (`regset <id> (...)` then
/// `  <addr> <value>` lines).
pub fn parse_regset(text: &str, id: usize) -> Option<Vec<(u32, u32)>> {
    let mut on = false;
    let mut found = false;
    let mut out = Vec::new();
    for l in text.lines() {
        if let Some(rest) = l.strip_prefix("regset ") {
            on = rest.split_whitespace().next().and_then(|s| s.parse::<usize>().ok()) == Some(id);
            found |= on;
            continue;
        }
        if on {
            let mut it = l.split_whitespace();
            let (Some(a), Some(v)) = (it.next(), it.next()) else { continue };
            let p = |s: &str| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok();
            out.push((p(a)?, p(v)?));
        }
    }
    found.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regset_to_runs() {
        let text = "regset 0 (3 registers)\n  0x28b54 0x02002000\n  0x3096c 0x00008040\n  0x0b830 0x03088812\nregset 1 (1 registers)\n  0x28a44 0x10020040\n  0x30908 0x00000004\n";
        let g = parse_regset(text, 0).unwrap();
        let (s, r) = State::from_guest(g);
        assert_eq!(s.regs[&0x28b54], 0x02012010);
        assert_eq!(s.regs[&0x3096c], 0x1f808040);
        assert_eq!((r.written, r.dropped, r.compute, r.unknown.len()), (2, 0, 1, 0));
        assert!(!s.regs.contains_key(&0xb830));
        let (s1, r1) = State::from_guest(parse_regset(text, 1).unwrap());
        assert_eq!(r1.dropped, 1);
        let mut ib = Ib::new(false);
        s1.emit(&mut ib);
        // The host SH registers (two runs), GE_PC_ALLOC, then VGT_PRIMITIVE_TYPE indexed.
        assert_eq!(ib.w[0], super::super::pkt3(0x76, 1)); // SET_SH_REG
        assert!(ib.w.windows(3).any(|w| w == [super::super::pkt3(0x7a, 1), ((0x30908 - 0x30000) / 4) | (1 << 28), 4]));
        assert!(parse_regset(text, 7).is_none());
    }
}
