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

/// Unknown guest registers a native draw may drop: (address, why). 0x283ac/0x283b0 are written
/// by every DeS and Ghost of Yotei register set (0xff00ff00, 0x10000); Mesa does not know them,
/// and draw 8917 is exact with them dropped (G3b).
const UNKNOWN_DROPPABLE: [(u32, &str); 2] = [(0x283ac, "observed in every DeS/Yotei set, G3b exact without"), (0x283b0, "as 0x283ac")];

/// PA_CL_OBJPRIM_ID_CNTL (gfx10.1, gone in gfx10.3 and gfx11; Ghost of Yotei writes 1 = OBJ_ID_SEL)
/// only picks where the object ID comes from. It is dropped when nothing consumes the ID: the
/// converted state has neither PA_CL_VS_OUT_CNTL.USE_VTX_SHD_OBJPRIM_ID nor
/// VGT_DRAW_PAYLOAD_CNTL.OBJPRIM_ID_EN, and no user clip plane is enabled (PA_CL_CLIP_CNTL.UCP_ENA_0..5).
/// Whether `Report::admit` of `State::from_guest` is the same whatever guest register `addr`
/// holds, zero (absent) included: it converts by a plain copy or move with no lost bits, no
/// semantic override in `regmap::convert`, and its host register is not one that admission reads
/// (`objprim_id_unused`). Callers caching admission verdicts may leave such registers out of
/// their key. Compute-space registers (counted, never converted) qualify as well.
pub fn admission_ignores(addr: u32) -> bool {
    if (0xb800..0xc000).contains(&addr) {
        return true;
    }
    if matches!(addr, 0x28b54 | 0x3096c) {
        return false;
    }
    match super::regmap::lookup(addr) {
        Some(super::regmap::Map::Copy) => !OBJPRIM_REGS.contains(&addr),
        Some(super::regmap::Map::Moved(host)) => !OBJPRIM_REGS.contains(&host),
        _ => false,
    }
}

const OBJPRIM_REGS: [u32; 3] = [0x2881c, 0x28a98, 0x28810];

/// `State::from_guest` plus `Report::admit`, memoized. The key leaves out registers that
/// admission ignores and whose host register no other guest register and no host default
/// writes; their writes are applied to a copy of the cached state afterwards. The result equals
/// the uncached conversion (`state_cache_matches_from_guest`).
#[derive(Default)]
pub struct StateCache {
    /// Digest of the keyed registers -> (that exact keyed sequence, its converted state). A hit
    /// compares the retained sequence; the digest alone is not identity.
    map: std::collections::HashMap<u64, (Vec<(u32, u32)>, Result<State, String>)>,
}

/// Patch target per guest byte address 0xB000..0x40000 (index (addr - 0xB000) / 4): 0 = not
/// patchable (keyed), 1 = compute register (ignored by the conversion), else the host address.
fn patch_targets() -> &'static [u32] {
    static T: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        use super::regmap::Map;
        let mut writers: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for &(a, m) in super::regmap::table() {
            let host = match m {
                Map::Copy => Some(a),
                Map::Moved(h) | Map::Fields { host: h, .. } => Some(h),
                Map::Drop => None,
            };
            if let Some(h) = host {
                *writers.entry(h).or_default() += 1;
            }
        }
        (0..(0x40000 - 0xB000) / 4)
            .map(|i| {
                let a = 0xB000 + 4 * i;
                if (0xb800..0xc000).contains(&a) {
                    return 1;
                }
                if !admission_ignores(a) {
                    return 0;
                }
                let host = match super::regmap::lookup(a) {
                    Some(Map::Copy) => a,
                    Some(Map::Moved(h)) => h,
                    _ => return 0,
                };
                let unique = writers.get(&host) == Some(&1) && !HOST_GFX1151.iter().any(|&(h, _)| h == host);
                if unique { host } else { 0 }
            })
            .collect()
    })
}

impl StateCache {
    pub fn convert(&mut self, guest: &[(u32, u32)]) -> Result<State, String> {
        use std::hash::{Hash, Hasher};
        let targets = patch_targets();
        // An unaligned address is never patched: it takes the full keyed conversion.
        let target = |a: u32| if a % 4 != 0 { 0 } else { a.checked_sub(0xB000).and_then(|o| targets.get(o as usize / 4)).copied().unwrap_or(0) };
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let mut keyed: Vec<(u32, u32)> = Vec::with_capacity(guest.len());
        let mut patches: Vec<(u32, u32)> = Vec::new();
        for &(a, v) in guest {
            match target(a) {
                0 => {
                    (a, v).hash(&mut h);
                    keyed.push((a, v));
                }
                1 => {}
                host => patches.push((host, v)),
            }
        }
        let key = h.finish();
        if self.map.len() >= 4096 {
            self.map.clear();
        }
        let hit = self.map.get(&key).filter(|(seq, _)| *seq == keyed).map(|(_, state)| state.clone());
        let base = match hit {
            Some(state) => state,
            None => {
                let (s, r) = State::from_guest(keyed.iter().copied());
                let state = r.admit(&s).map(|()| s);
                self.map.insert(key, (keyed, state.clone()));
                state
            }
        };
        let mut s = base?;
        for (host, v) in patches {
            s.regs.insert(host, v);
        }
        Ok(s)
    }
}

fn objprim_id_unused(r: impl Fn(u32) -> u32) -> bool {
    r(0x2881c) & 1 << 26 == 0 && r(0x28a98) & 1 == 0 && r(0x28810) & 0x3f == 0
}

/// Whether lost bits of guest register `a` are harmless for a native draw: performance hints, or
/// fields State::overlay replaces (colour-target DCC, CMASK and FMASK), or state the host takes
/// from another register (VGT_GS_ONCHIP_CNTL: GE_MAX_OUTPUT_PER_SUBGROUP).
fn lost_ok(a: u32, lost: u32) -> bool {
    match a {
        0x28038 => true,                          // DB_DFSM_CONTROL: punchout/POPS-DFSM hints
        0x28424 => lost & !0x0000_00ff == 0,      // CB_DCC_CONTROL overwrite-combiner hints
        0x28830 => lost == 1 << 5,                // PA_SU_SMALL_PRIM_FILTER_CNTL bit 5 (guest-only hint)
        0x28a44 => true,                          // VGT_GS_ONCHIP_CNTL
        0x28c70..=0x28e1c => true,                // CB_COLORn_*: DCC, CMASK, FMASK (replaced by overlay)
        0x28ee0..=0x28efc => true,                // CB_COLORn_ATTRIB3 FMASK/CMASK/level (replaced)
        0x3096c => true,                          // GE_CNTL (semantic converter)
        _ => false,
    }
}

impl Report {
    /// Whether the converted state may run natively: every unknown register is on the droppable
    /// list and every lost field is harmless; otherwise the reason (the draw stays translated).
    /// (Dropped registers are table decisions and need no check here; DB_SHADER_CONTROL's
    /// EXEC_IF_OVERLAPPED, for one, is refused through its lost bits.)
    pub fn admit(&self, host: &State) -> Result<(), String> {
        self.admit_with_reader(|addr| host.regs.get(&addr).copied().unwrap_or(0))
    }

    pub(super) fn admit_with_reader(&self, read: impl Fn(u32) -> u32 + Copy) -> Result<(), String> {
        let droppable = |a: u32| UNKNOWN_DROPPABLE.iter().any(|(u, _)| *u == a) || (a == 0x28834 && objprim_id_unused(read));
        if let Some(&(a, v)) = self.unknown.iter().find(|(a, _)| !droppable(*a)) {
            return Err(format!("unknown guest register {a:#x} = {v:#x}"));
        }
        if let Some(&(a, v, lost)) = self.lost.iter().find(|&&(a, _, lost)| !lost_ok(a, lost)) {
            return Err(format!("guest register {a:#x} = {v:#x} sets fields the host lacks ({lost:#x})"));
        }
        Ok(())
    }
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
                // AGC public type 0xF6D8A76E, UCONFIG[0x383]. Mesa gfx103 and
                // gfx115 have no mapping for it. Leave the host at its own
                // defaults only for the exact guest reset value.
                Err(Unknown(0x30e0c)) if v == 0x4000_0040 => r.dropped += 1,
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

/// A lifted program as the backend places it: code address, resources, user data.
#[derive(Clone, Debug)]
pub struct Program {
    pub va: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub user: Vec<u32>,
}

/// A colour target in host memory: base address and CB_COLORn_ATTRIB3 (swizzle mode, 2D). Size,
/// format and number type stay the guest's (ATTRIB2 and INFO from the guest state).
#[derive(Clone, Copy, Debug)]
pub struct ColorTarget {
    pub va: u64,
    pub attrib3: u32,
}

/// A depth (and stencil) target in host memory as RADV lays out an exported depth image:
/// 64KB_Z_X (swizzle mode 24), no HTILE, the stencil plane (if any) after the depth plane.
#[derive(Clone, Copy, Debug)]
pub struct DepthTarget {
    pub va: u64,
    pub stencil_va: Option<u64>,
    /// DB_Z_INFO.FORMAT: 1 Z_16, 3 Z_32_FLOAT.
    pub z_format: u32,
    pub width: u32,
    pub height: u32,
    /// SW_MODE of both planes (a mode the host implements: the draw target guard checks).
    pub sw_mode: u32,
}

/// CB_COLORn_ATTRIB3 for an image with AMD DRM format modifier `m` (drm_fourcc.h AMD_FMT_MOD):
/// vendor 2, TILE_VERSION gfx11 (4), COLOR_SW_MODE = TILE, RESOURCE_TYPE 2D. None for other vendors
/// or versions and for DCC modifiers (not supported yet).
pub fn attrib3_from_modifier(m: u64) -> Option<u32> {
    if m == 0 {
        return Some(1 << 24); // DRM_FORMAT_MOD_LINEAR
    }
    let (vendor, version, tile, dcc) = (m >> 56, m & 0xff, (m >> 8) & 0x1f, (m >> 13) & 1);
    (vendor == 2 && version == 4 && dcc == 0).then_some((tile as u32) << 14 | 1 << 24)
}

impl State {
    /// The backend-owned part of a native draw over the converted guest state: the NGG (ES) and
    /// pixel programs, colour targets (`None`: that target off), no depth or stencil. The guest's
    /// compute SH registers were never taken; its DCC and CMASK settings are replaced.
    pub fn overlay(&mut self, es: &Program, ps: &Program, targets: &[Option<ColorTarget>; 8]) {
        self.set(0xb320, &[(es.va >> 8) as u32]); // SPI_SHADER_PGM_LO_ES (HI from the preamble's code window)
        self.set(0xb228, &[es.rsrc1, es.rsrc2]);
        self.set(0xb230, &es.user);
        self.set(0xb020, &[(ps.va >> 8) as u32, (ps.va >> 40) as u32 & 0xff, ps.rsrc1, ps.rsrc2]);
        self.set(0xb030, &ps.user);
        for (i, t) in targets.iter().enumerate() {
            let r = 0x3c * i as u32;
            match t {
                Some(t) => {
                    self.set(0x28c60 + r, &[(t.va >> 8) as u32]); // CB_COLORn_BASE
                    self.set(0x28e40 + 4 * i as u32, &[(t.va >> 40) as u32 & 0xff]); // BASE_EXT
                    self.set(0x28c94 + r, &[0]); // DCC_BASE
                    self.set(0x28ea0 + 4 * i as u32, &[0]); // DCC_BASE_EXT
                    self.set(0x28c6c + r, &[0]); // VIEW
                    self.set(0x28c74 + r, &[0]); // ATTRIB
                    self.set(0x28c78 + r, &[0x448]); // FDCC_CONTROL as RADV sets it without DCC
                    self.set(0x28ee0 + 4 * i as u32, &[t.attrib3]);
                }
                None => self.set(0x28c70 + r, &[0]), // INFO: target off
            }
        }
        self.set(0x28040, &[0, 0]); // DB_Z_INFO, DB_STENCIL_INFO: no depth or stencil
    }

    /// A depth target over the overlay's "no depth": Z/stencil info with the target's swizzle
    /// mode and no HTILE (TILE_SURFACE_ENABLE off, TILE_STENCIL_DISABLE on), read and write
    /// bases, size, view 0, no HTILE base.
    pub fn depth(&mut self, t: &DepthTarget) {
        let sw_z_x: u32 = (t.sw_mode & 31) << 4;
        let z = t.va;
        let st = t.stencil_va.unwrap_or(0);
        let stencil_info = if t.stencil_va.is_some() { 1 | sw_z_x | 1 << 29 } else { 0 };
        self.set(0x28040, &[t.z_format | sw_z_x, stencil_info]);
        self.set(0x28048, &[(z >> 8) as u32, (st >> 8) as u32, (z >> 8) as u32, (st >> 8) as u32]); // Z/STENCIL READ, WRITE
        self.set(0x28068, &[(z >> 40) as u32, (st >> 40) as u32, (z >> 40) as u32, (st >> 40) as u32]); // ..._HI
        self.set(0x2801c, &[(t.width - 1) | (t.height - 1) << 16]); // DB_DEPTH_SIZE_XY
        self.set(0x28008, &[0]); // DB_DEPTH_VIEW
        self.set(0x28014, &[0]); // DB_HTILE_DATA_BASE
        self.set(0x28078, &[0]);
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
    fn state_cache_matches_from_guest() {
        // Pseudo-random register sets over the whole table plus user data, many sharing their
        // keyed part, so both cache misses and patched hits are compared with the plain path.
        let table: Vec<u32> = super::super::regmap::table().iter().map(|&(a, _)| a).collect();
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut cache = StateCache::default();
        let (mut hits, mut errs) = (0, 0);
        for round in 0..400 {
            let mut guest: Vec<(u32, u32)> = Vec::new();
            let fixed = round % 8;
            for j in 0..60 {
                let a = table[(next() as usize) % table.len()];
                // Half the values repeat across rounds of a group, half vary.
                let v = if j % 2 == 0 { (a ^ fixed as u32).wrapping_mul(0x9e37_79b9) } else { next() as u32 };
                guest.push((a, v));
            }
            guest.sort_by_key(|&(a, _)| a);
            guest.dedup_by_key(|&mut (a, _)| a);
            let before = cache.map.len();
            let cached = cache.convert(&guest);
            hits += (cache.map.len() == before) as u32;
            let (s, r) = State::from_guest(guest.iter().copied());
            let plain = r.admit(&s).map(|()| s);
            match (cached, plain) {
                (Ok(a), Ok(b)) => assert_eq!(a.regs, b.regs, "round {round}"),
                (Err(a), Err(b)) => {
                    errs += 1;
                    assert_eq!(a, b, "round {round}")
                }
                (a, b) => panic!("round {round}: cached {:?} plain {:?}", a.map(|s| s.regs.len()), b.map(|s| s.regs.len())),
            }
        }
        assert!(errs < 400, "every set refused: the comparison never saw a state");
        let _ = hits;
        // A user-data-only change hits and patches.
        let mut c = StateCache::default();
        let a = c.convert(&[(0x28b54, 0x2002000), (0xB030, 1)]).unwrap();
        let b = c.convert(&[(0x28b54, 0x2002000), (0xB030, 2)]).unwrap();
        assert_eq!(c.map.len(), 1);
        assert_eq!((a.regs[&0xB030], b.regs[&0xB030]), (1, 2));
    }

    #[test]
    fn state_cache_hit_requires_the_exact_keyed_sequence() {
        let guest = [(0x28b54u32, 0x2002000u32), (0xB030, 1)];
        let mut c = StateCache::default();
        let expect = c.convert(&guest).unwrap();
        // Forge a digest collision: same digest, another keyed sequence, a wrong state.
        let (&digest, _) = c.map.iter().next().unwrap();
        let mut forged = State::default();
        forged.regs.insert(0x28b54, 0xdead_beef);
        c.map.insert(digest, (vec![(0x28b54, 0x1234)], Ok(forged)));
        let got = c.convert(&guest).unwrap();
        assert_eq!(got.regs, expect.regs, "a digest-only hit would have returned the forged state");
        assert_eq!(c.map[&digest].0, vec![(0x28b54, 0x2002000)], "the entry is replaced with the exact sequence");
        // An unaligned address is keyed (full conversion), never indexed as a patch target.
        let mut c = StateCache::default();
        let unaligned = c.convert(&[(0xB031, 7)]);
        let (s, r) = State::from_guest([(0xB031u32, 7u32)]);
        assert_eq!(unaligned.map(|s| s.regs), r.admit(&s).map(|()| s.regs));
        assert_eq!(c.map.values().next().unwrap().0, vec![(0xB031, 7)]);
    }

    #[test]
    fn admission_ignores_registers_whose_value_never_changes_the_verdict() {
        // A base state the objprim check reads as "used", so admission really depends on it.
        let base = [(0x2881cu32, 1u32 << 26)];
        let verdict = |extra: Option<(u32, u32)>| {
            let (s, r) = State::from_guest(base.iter().copied().chain(extra));
            (r.admit(&s), r.unknown.clone(), r.lost.clone())
        };
        let reference = verdict(None);
        let mut ignored = 0;
        for a in (0xB000..0x40000u32).step_by(4) {
            if !admission_ignores(a) {
                continue;
            }
            ignored += 1;
            for v in [1, 0x8000_0000, 0xdead_beef, u32::MAX] {
                assert_eq!(verdict(Some((a, v))), reference, "register {a:#x} = {v:#x}");
            }
        }
        assert!(ignored > 100, "{ignored}");
        // SPI_SHADER_USER_DATA_PS_0 is ignored; VGT_SHADER_STAGES_EN and PA_CL_VS_OUT_CNTL are not.
        assert!(admission_ignores(0xB030));
        assert!(!admission_ignores(0x28b54) && !admission_ignores(0x2881c));
    }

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

    #[test]
    fn agc_uconfig_383_only_omits_the_public_default() {
        let def = guest_gpu::agc_defaults::PUBLIC.iter().find(|d| d.id == 0xF6D8_A76E).unwrap();
        assert_eq!(def.table(), 2);
        assert_eq!(def.regs, &[(0x383, 0x4000_0040)]);
        let (index, value) = def.regs[0];
        let addr = 0x30000 + 4 * index;
        let base = [(0x30908, 4)];
        let (expected, _) = State::from_guest(base);
        let draw = [base[0], (addr, value)];
        let (state, report) = State::from_guest(draw);
        assert_eq!(report.dropped, 1);
        assert_eq!(report.admit(&state), Ok(()));
        assert_eq!(state.regs, expected.regs);
        assert!(!admission_ignores(addr));

        let mut cache = StateCache::default();
        assert_eq!(cache.convert(&draw).unwrap().regs, expected.regs);
        for bit in 0..32 {
            let changed = [base[0], (addr, value ^ (1 << bit))];
            assert!(cache.convert(&changed).unwrap_err().contains("unknown guest register 0x30e0c"));
        }
        assert!(cache.convert(&[(addr - 4, value)]).unwrap_err().contains("unknown guest register"));
        assert_eq!(cache.convert(&draw).unwrap().regs, expected.regs);
    }

    #[test]
    fn admission() {
        // Draw 8917's set is admitted (its lost and unknown registers are all on the lists).
        let (s, r) = State::from_guest([(0x28c70, 0x1004_0730), (0x283ac, 0xff00_ff00), (0x28830, 0x21), (0x3096c, 0x8040)]);
        assert_eq!(r.admit(&s), Ok(()));
        // POPS overlap (DB_SHADER_CONTROL.EXEC_IF_OVERLAPPED) and an unknown register refuse.
        let (s, r) = State::from_guest([(0x2880c, 0x0002_0600)]);
        assert!(r.admit(&s).unwrap_err().contains("0x2880c"));
        let (s, r) = State::from_guest([(0xb648, 1)]);
        assert!(r.admit(&s).unwrap_err().contains("unknown"));
        // Yotei's object-ID select is dropped while nothing consumes the ID, refused when a user
        // clip plane is on.
        let (s, r) = State::from_guest([(0x28834, 1), (0x28810, 0x0108_0000)]);
        assert_eq!(r.admit(&s), Ok(()));
        let (s, r) = State::from_guest([(0x28834, 1), (0x28810, 0x0108_0001)]);
        assert!(r.admit(&s).is_err());
    }

    #[test]
    fn modifier_attrib3_and_overlay() {
        // G3c's RGBA16F modifier: gfx11, 64KB_R_X, no DCC.
        assert_eq!(attrib3_from_modifier(0x0200_0000_1860_1b04), Some(27 << 14 | 1 << 24));
        assert_eq!(attrib3_from_modifier(0), Some(1 << 24));
        assert_eq!(attrib3_from_modifier(0x0200_0000_1860_3b04), None); // DCC
        let mut s = State::default();
        let p = Program { va: 0x1_2345_6700, rsrc1: 1, rsrc2: 2, user: vec![7, 8] };
        let mut t = [None; 8];
        t[0] = Some(ColorTarget { va: 0x80_0000_0000, attrib3: 1 << 24 });
        s.overlay(&p, &p, &t);
        assert_eq!(s.regs[&0x28c60], 0x8000_0000);
        assert_eq!(s.regs[&0x28e40], 0);
        assert_eq!(s.regs[&0x28cac], 0); // CB_COLOR1_INFO off
        assert_eq!((s.regs[&0xb020], s.regs[&0xb024], s.regs[&0xb234]), (0x0123_4567, 0, 8));
    }
}
