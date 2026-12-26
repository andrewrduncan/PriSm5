//! The low two bits of buffer addresses, proved from the program's code (forward, over its
//! blocks).
//!
//! A buffer dword access at an address that is not a multiple of 4 reads or writes the bytes at
//! that address (the console's unaligned access mode): the translation must not drop the low
//! bits. A check in every lane costs a branch and two load roads at every dword access, so this
//! proves what it can:
//! - known 00: the access is aligned, and translates as a plain dword access;
//! - known non-zero (as an address `| 1`): every lane is unaligned, and takes the byte road
//!   without a check;
//! - unknown: the lane checks.
//!
//! Each register holds (known bits, value) of its low two bits. Constants are known; shifts left
//! by 2 or more give 00; and/or/xor, add/sub, mul and the fused forms (add3, lshl_add, lshl_or,
//! and_or, or3, mad_u32_u24) follow from their operands; v_cndmask and joins of blocks meet;
//! everything else (bfe, shifts right, loads, ...) leaves what it writes unknown. Under a partial
//! EXEC a VALU write keeps the old value in the lanes that are off, so it meets with the old
//! value; EXEC counts as full from the start until it is written, and again when it is put back
//! from a register saved while full (s_mov_b64 / s_or_b64 exec with it).
//!
//! The address's other parts: the instruction's offset (a constant), SOFFSET (an operand), the
//! VGPR offset (OFFEN) and the index times the V#'s stride (IDXEN: known only when the index's
//! low bits are 00). The V#'s base is taken as a multiple of 4: today's translation assumes it
//! for every dword access already (a base with low bits set would need its own check, uniform
//! per draw; none is known).

use crate::{Enc, Ext, Inst, HashMap, HashSet};

/// The low two bits of a value: `k` the bits known, `v` their values (bits outside `k` zero).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Low {
    pub k: u8,
    pub v: u8,
}

pub const UNKNOWN: Low = Low { k: 0, v: 0 };

impl Low {
    pub fn known(x: u32) -> Low {
        Low { k: 3, v: (x & 3) as u8 }
    }
    /// The bits both may hold: known where both know the same value.
    fn meet(self, o: Low) -> Low {
        let k = self.k & o.k & !(self.v ^ o.v);
        Low { k, v: self.v & k }
    }
    /// The known run from bit 0 (what an addition keeps: a carry from an unknown bit spoils the
    /// bits above it).
    fn run(self) -> u8 {
        match self.k & 3 {
            3 => 3,
            1 => 1,
            _ => 0,
        }
    }
    fn add(self, o: Low) -> Low {
        let r = self.run() & o.run();
        Low { k: r, v: self.v.wrapping_add(o.v) & r }
    }
    fn sub(self, o: Low) -> Low {
        let r = self.run() & o.run();
        Low { k: r, v: self.v.wrapping_sub(o.v) & r }
    }
    fn and(self, o: Low) -> Low {
        let zero = (self.k & !self.v) | (o.k & !o.v);
        let one = self.k & self.v & o.k & o.v;
        Low { k: (zero | one) & 3, v: one & 3 }
    }
    fn or(self, o: Low) -> Low {
        let one = (self.k & self.v) | (o.k & o.v);
        let zero = self.k & !self.v & o.k & !o.v;
        Low { k: (zero | one) & 3, v: one & 3 }
    }
    fn xor(self, o: Low) -> Low {
        let k = self.k & o.k;
        Low { k, v: (self.v ^ o.v) & k }
    }
    /// Shifted left by `s` (a known amount; None: unknown).
    fn shl(self, s: Option<u32>) -> Low {
        match s.map(|s| s & 31) {
            Some(0) => self,
            Some(1) => Low { k: 1 | ((self.k & 1) << 1), v: (self.v & 1) << 1 },
            Some(_) => Low { k: 3, v: 0 },
            None => UNKNOWN,
        }
    }
    /// The number of low bits known to be zero.
    fn zeros(self) -> u32 {
        let z = self.k & !self.v;
        if z & 3 == 3 {
            2
        } else {
            (z & 1) as u32
        }
    }
    fn mul(self, o: Low) -> Low {
        if self.zeros() + o.zeros() >= 2 {
            return Low { k: 3, v: 0 };
        }
        let r = self.run() & o.run();
        // (An even factor makes the product even.)
        let even = if self.zeros() + o.zeros() >= 1 { 1 } else { 0 };
        Low { k: r | even, v: self.v.wrapping_mul(o.v) & r }
    }
    pub fn aligned(self) -> bool {
        self.k == 3 && self.v == 0
    }
    /// Known not to be a multiple of 4.
    pub fn unaligned(self) -> bool {
        self.k & self.v != 0
    }
}

/// What a buffer dword access's address is known to be.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Align {
    Aligned,
    Unaligned,
    Unknown,
}

/// Registers: operand codes 0..=255 (SGPRs, VCC, M0, EXEC, constants unused), VGPRs at 256.
const N: usize = 512;
const EXEC: u16 = crate::OP_EXEC_LO;

#[derive(Clone, PartialEq)]
struct State {
    r: Vec<Low>,
    /// EXEC holds every lane the program started with.
    full: bool,
    /// Registers holding EXEC saved while it was full.
    saved: HashSet<u16>,
}

impl State {
    fn start() -> State {
        State { r: vec![UNKNOWN; N], full: true, saved: HashSet::default() }
    }
    fn meet(&mut self, o: &State) -> bool {
        let mut changed = false;
        for (a, b) in self.r.iter_mut().zip(&o.r) {
            let m = a.meet(*b);
            changed |= m != *a;
            *a = m;
        }
        let full = self.full && o.full;
        changed |= full != self.full;
        self.full = full;
        let before = self.saved.len();
        self.saved.retain(|s| o.saved.contains(s));
        changed |= self.saved.len() != before;
        changed
    }
    /// The low bits of source operand `op` (9-bit: VGPRs at 256).
    fn src(&self, ins: &Inst, op: u16) -> Low {
        match op {
            0..=127 => self.r[op as usize],
            128..=208 => Low::known(match op {
                128..=192 => (op - 128) as u32,
                _ => (-((op - 192) as i32)) as u32,
            }),
            255 => ins.lit.map(Low::known).unwrap_or(UNKNOWN),
            256..=511 => self.r[op as usize],
            _ => UNKNOWN,
        }
    }
    /// A known shift amount in `op`.
    fn amount(&self, ins: &Inst, op: u16) -> Option<u32> {
        match op {
            128..=192 => Some((op - 128) as u32),
            255 => ins.lit,
            _ => None,
        }
    }
    fn set_s(&mut self, d: u16, x: Low) {
        if (d as usize) < 128 {
            self.r[d as usize] = x;
            self.saved.remove(&d);
        }
    }
    /// A VALU write of VGPR `d`: with lanes off it keeps their old value.
    fn set_v(&mut self, d: u16, x: Low) {
        let i = 256 + d as usize;
        if i < N {
            self.r[i] = if self.full { x } else { self.r[i].meet(x) };
        }
    }
    fn forget_v(&mut self, r: std::ops::Range<u16>) {
        for d in r {
            if let Some(x) = self.r.get_mut(256 + d as usize) {
                *x = UNKNOWN;
            }
        }
    }
    fn forget_s(&mut self, d: u16, n: u16) {
        for k in d..d + n {
            self.set_s(k, UNKNOWN);
        }
    }
    /// EXEC written by a scalar instruction to `d` (a pair when `wide`).
    fn exec_written(&mut self, ins: &Inst, name: &str) {
        let s0 = ins.ssrc0();
        let s1 = if ins.enc == Enc::Sop2 { ins.ssrc1() } else { 0 };
        self.full = match name {
            "s_mov_b64" => s0 == 193 || self.saved.contains(&s0),
            "s_or_b64" => (s0 == EXEC && self.saved.contains(&s1)) || (s1 == EXEC && self.saved.contains(&s0)) || s0 == 193 || s1 == 193,
            _ => false,
        };
    }
}

/// The value of a VALU instruction's result, from its sources' low bits.
fn valu(st: &State, ins: &Inst, name: &str) -> Option<Low> {
    let s = |i: usize| st.src(ins, ins.src(i));
    let amt = |i: usize| st.amount(ins, ins.src(i));
    Some(match name {
        "v_mov_b32" => s(0),
        "v_lshlrev_b32" => s(1).shl(amt(0)),
        "v_lshl_b32" => s(0).shl(amt(1)),
        "v_and_b32" => s(0).and(s(1)),
        "v_or_b32" => s(0).or(s(1)),
        "v_xor_b32" => s(0).xor(s(1)),
        "v_add_u32" | "v_add_nc_u32" | "v_add_co_u32" | "v_add_i32" => s(0).add(s(1)),
        "v_sub_u32" | "v_sub_nc_u32" | "v_sub_co_u32" => s(0).sub(s(1)),
        "v_subrev_u32" | "v_subrev_nc_u32" | "v_subrev_co_u32" => s(1).sub(s(0)),
        "v_mul_u32_u24" | "v_mul_i32_i24" | "v_mul_lo_u32" | "v_mul_lo_i32" => s(0).mul(s(1)),
        "v_mad_u32_u24" | "v_mad_i32_i24" => s(0).mul(s(1)).add(s(2)),
        "v_add3_u32" => s(0).add(s(1)).add(s(2)),
        "v_lshl_add_u32" => s(0).shl(amt(1)).add(s(2)),
        "v_add_lshl_u32" => s(0).add(s(1)).shl(amt(2)),
        "v_lshl_or_b32" => s(0).shl(amt(1)).or(s(2)),
        "v_and_or_b32" => s(0).and(s(1)).or(s(2)),
        "v_or3_b32" => s(0).or(s(1)).or(s(2)),
        "v_cndmask_b32" => s(0).meet(s(1)),
        _ => return None,
    })
}

/// The value of a SOP1/SOP2/SOPK instruction's 32-bit result.
fn salu(st: &State, ins: &Inst, name: &str) -> Option<Low> {
    let a = st.src(ins, ins.ssrc0());
    let b = || st.src(ins, ins.ssrc1());
    let amt = || st.amount(ins, ins.ssrc1());
    Some(match name {
        "s_mov_b32" => a,
        "s_movk_i32" => Low::known(ins.simm16() as i16 as i32 as u32),
        "s_cmov_b32" => a.meet(st.r[ins.sdst() as usize]),
        "s_cmovk_i32" => Low::known(ins.simm16() as i16 as i32 as u32).meet(st.r[ins.sdst() as usize]),
        "s_addk_i32" => st.r[ins.sdst() as usize].add(Low::known(ins.simm16() as i16 as i32 as u32)),
        "s_mulk_i32" => st.r[ins.sdst() as usize].mul(Low::known(ins.simm16() as i16 as i32 as u32)),
        "s_add_u32" | "s_add_i32" => a.add(b()),
        "s_sub_u32" | "s_sub_i32" => a.sub(b()),
        "s_mul_i32" => a.mul(b()),
        "s_and_b32" => a.and(b()),
        "s_or_b32" => a.or(b()),
        "s_xor_b32" => a.xor(b()),
        "s_lshl_b32" => a.shl(amt()),
        "s_lshl1_add_u32" => a.shl(Some(1)).add(b()),
        "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => a.shl(Some(2)).add(b()),
        "s_cselect_b32" => a.meet(b()),
        _ => return None,
    })
}

/// One instruction's effect.
fn step(st: &mut State, ins: &Inst) {
    let name = ins.base_name().unwrap_or("");
    match ins.enc {
        Enc::Sop1 | Enc::Sop2 | Enc::Sopk => {
            let d = ins.sdst();
            if name == "s_mov_b64" && ins.ssrc0() < 128 && d < 128 {
                // (A register pair copied: EXEC saved, or a 64-bit value.)
                let s0 = ins.ssrc0();
                let (lo, hi) = (st.r[s0 as usize], st.r[s0 as usize + 1]);
                let saving = s0 == EXEC && st.full;
                if d == EXEC {
                    st.exec_written(ins, name);
                }
                st.set_s(d, lo);
                st.set_s(d + 1, hi);
                if saving {
                    st.saved.insert(d);
                }
                return;
            }
            let wide = name.ends_with("64") && !name.starts_with("s_bcnt") && !name.starts_with("s_ff") && !name.starts_with("s_flbit") || name == "s_getpc_b64" || name.starts_with("s_swappc");
            // EXEC saved while full (s_and_saveexec and its kind: the destination takes the old
            // EXEC).
            let saves = name.contains("saveexec") && st.full;
            if name.contains("saveexec") || name.contains("wrexec") || d == EXEC || d == EXEC + 1 && wide {
                st.exec_written(ins, name);
            }
            let x = if wide { None } else { salu(st, ins, name) };
            match x {
                Some(x) => st.set_s(d, x),
                None => st.forget_s(d, if wide { 2 } else { 1 }),
            }
            if saves {
                st.saved.insert(d);
            }
        }
        Enc::Sopc | Enc::Sopp => {}
        Enc::Smem => {
            // (Loads write up to 16 SGPRs; stores and the others none that matter here.)
            if !name.contains("store") && !name.contains("dcache") && !name.contains("memtime") {
                st.forget_s(ins.sdst(), 16);
            } else if name.contains("memtime") || name.contains("memrealtime") {
                st.forget_s(ins.sdst(), 2);
            }
        }
        Enc::Vopc => {
            st.forget_s(crate::OP_VCC_LO, 2);
            if let Some(x) = ins.sdwa_sdst() {
                st.forget_s(x, 2);
            }
            if name.starts_with("v_cmpx") {
                st.full = false;
            }
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vintrp => {
            // SGPR writes first: compares, lane reads, carries.
            if name.starts_with("v_cmp") {
                let d = if ins.enc == Enc::Vop3 { ins.vdst() } else { crate::OP_VCC_LO };
                st.forget_s(d, 2);
                if name.starts_with("v_cmpx") {
                    st.full = false;
                }
                return;
            }
            if matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") {
                // (Every lane's low bits are known alike, so the lane read keeps them.)
                let x = if name == "v_readfirstlane_b32" { st.src(ins, ins.src(0)) } else { UNKNOWN };
                st.set_s(ins.vdst(), x);
                return;
            }
            if ins.is_vop3b() {
                st.forget_s(ins.vop3_sdst(), 2);
            } else if ins.enc == Enc::Vop2 && (name.contains("_co_") || name.ends_with("_co_u32") || name.starts_with("v_addc") || name.starts_with("v_subb") || name.starts_with("v_cndmask")) {
                // (VOP2 carries write VCC; v_cndmask reads it.)
                if !name.starts_with("v_cndmask") {
                    st.forget_s(crate::OP_VCC_LO, 2);
                }
            }
            if let Some(x) = ins.sdwa_sdst() {
                st.forget_s(x, 2);
            }
            if name == "v_writelane_b32" {
                // (One lane written: the others keep theirs.)
                let i = 256 + ins.vdst() as usize;
                if i < N {
                    st.r[i] = st.r[i].meet(st.src(ins, ins.src(0)));
                }
                return;
            }
            let plain = ins.ext == Ext::None && (ins.enc != Enc::Vop3 || ins.vop3_omod() == 0 && !ins.vop3_clamp() && ins.vop3_neg() == 0 && (ins.is_vop3b() || ins.vop3_abs() == 0) && ins.vop3_opsel() == 0);
            let defs = crate::translate::vgpr_defs(ins).map(|(r, _)| r).unwrap_or(0..0);
            match plain.then(|| valu(st, ins, name)).flatten() {
                Some(x) if defs.len() == 1 => st.set_v(defs.start, x),
                _ => {
                    // (Unknown results: with lanes off the register is unknown all the same.)
                    st.forget_v(defs);
                }
            }
        }
        _ => {
            // Memory: the VGPRs a load may write. (No VMEM, DS or export writes an SGPR.)
            if let Some((r, _)) = crate::translate::vgpr_defs(ins) {
                st.forget_v(r);
            }
        }
    }
}

/// Whether `ins` is a buffer access the translation may form from dwords: buffer_load_dword*,
/// buffer_store_dword*, and the formatted stores (buffer_store_format_*, tbuffer_store_format_*).
pub fn is_dword_access(ins: &Inst) -> bool {
    let n = ins.base_name().unwrap_or("");
    match ins.enc {
        Enc::Mubuf => n.starts_with("buffer_load_dword") || n.starts_with("buffer_store_dword") || n.starts_with("buffer_store_format_"),
        Enc::Mtbuf => n.starts_with("tbuffer_store_format_"),
        _ => false,
    }
}

/// The address's low bits of a MUBUF/MTBUF access in state `st` (the V# base taken as a
/// multiple of 4).
fn address(st: &State, ins: &Inst) -> Low {
    let mut a = Low::known(ins.buf_offset());
    let mut v = 256 + ins.buf_vaddr();
    if ins.buf_idxen() {
        // index * stride: 00 when the index is (the stride's low bits are the V#'s, unknown).
        let i = st.r[v as usize];
        a = a.add(if i.aligned() { Low::known(0) } else { UNKNOWN });
        v += 1;
    }
    if ins.buf_offen() {
        a = a.add(st.r[v as usize]);
    }
    a.add(st.src(ins, ins.buf_soffset()))
}

/// Per buffer dword access (by pc): whether its address is proved aligned, proved unaligned, or
/// neither. (The code as `crate::translate` takes it: linked, in pc order.)
pub fn analyze(code: &[Inst]) -> HashMap<u32, Align> {
    let mut out = HashMap::default();
    if !code.iter().any(is_dword_access) {
        return out;
    }
    let cfg = crate::uniform::Cfg::new(code);
    let nb = cfg.starts.len();
    let exit = cfg.exit();
    let mut entry: Vec<Option<State>> = vec![None; nb];
    entry[0] = Some(State::start());
    let mut changed = true;
    while changed {
        changed = false;
        for b in 0..nb {
            let Some(mut st) = entry[b].clone() else { continue };
            for ins in &code[cfg.starts[b]..cfg.end(b)] {
                step(&mut st, ins);
            }
            for &s in &cfg.succ[b] {
                if s == exit {
                    continue;
                }
                match &mut entry[s] {
                    None => {
                        entry[s] = Some(st.clone());
                        changed = true;
                    }
                    Some(old) => changed |= old.meet(&st),
                }
            }
        }
    }
    for b in 0..nb {
        // (A block nothing reaches: its accesses stay unknown, checked.)
        let Some(mut st) = entry[b].clone() else { continue };
        for ins in &code[cfg.starts[b]..cfg.end(b)] {
            if is_dword_access(ins) {
                let a = address(&st, ins);
                out.insert(ins.pc, if a.aligned() { Align::Aligned } else if a.unaligned() { Align::Unaligned } else { Align::Unknown });
            }
            step(&mut st, ins);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{Asm, Src::*};

    fn classes(a: &Asm) -> Vec<Align> {
        let code = crate::decode_program(&a.words()).unwrap();
        let m = analyze(&code);
        let mut v: Vec<(u32, Align)> = m.into_iter().collect();
        v.sort_by_key(|x| x.0);
        v.into_iter().map(|x| x.1).collect()
    }

    #[test]
    fn shifted_lane_offsets_are_aligned_an_or_with_one_is_not_and_a_field_is_unknown() {
        let mut a = Asm::new();
        a.vop2("v_lshlrev_b32", 1, I(2), 0); // v1 = v0 << 2: 00
        a.mubuf("buffer_load_dword", 2, 1, 0, I(0), 8, true, false);
        a.vop2("v_or_b32", 3, I(1), 1); // v3 = v1 | 1: 01
        a.mubuf("buffer_load_dword", 4, 3, 0, I(0), 20, true, false);
        a.vop2("v_lshrrev_b32", 5, I(3), 0); // v5 = v0 >> 3: unknown
        a.mubuf("buffer_store_dword", 2, 5, 0, I(0), 0, true, false);
        a.mubuf("buffer_load_dwordx2", 6, 1, 0, S(20), 0, true, false); // soffset s20 unknown
        a.end();
        assert_eq!(classes(&a), [Align::Aligned, Align::Unaligned, Align::Unknown, Align::Unknown]);
    }

    #[test]
    fn a_write_under_a_partial_exec_meets_the_old_value() {
        let mut a = Asm::new();
        a.vop2("v_lshlrev_b32", 1, I(2), 0); // v1: 00 in every lane
        a.vopc("v_cmp_eq_u32", I(0), 0);
        a.sop1("s_and_saveexec_b64", 20, S(crate::OP_VCC_LO));
        a.vop2("v_or_b32", 1, I(1), 1); // the lanes on: 01; the others keep 00
        a.sop2("s_or_b64", crate::OP_EXEC_LO, S(crate::OP_EXEC_LO), S(20));
        a.mubuf("buffer_load_dword", 2, 1, 0, I(0), 0, true, false);
        a.vop2("v_lshlrev_b32", 1, I(2), 0); // EXEC put back: a full write again
        a.mubuf("buffer_load_dword", 2, 1, 0, I(0), 0, true, false);
        a.end();
        assert_eq!(classes(&a), [Align::Unknown, Align::Aligned]);
    }

    #[test]
    fn the_values_of_a_branch_meet_where_it_joins() {
        let mut a = Asm::new();
        a.vop2("v_lshlrev_b32", 1, I(4), 0); // v1: 00
        a.sopc("s_cmp_eq_u32", S(0), I(0));
        a.sopp("s_cbranch_scc1", 1); // over the add
        a.vop2("v_add_u32", 1, I(2), 1); // v1 + 2: 10
        a.mubuf("buffer_load_dword", 2, 1, 0, I(0), 4, true, false);
        a.end();
        assert_eq!(classes(&a), [Align::Unknown]);
    }

    /// The program's SPIR-V with unaligned buffer accesses on or off.
    fn spirv(a: &Asm, on: bool) -> Vec<u32> {
        let code = crate::decode_program(&a.words()).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = crate::translate::tests::cs_spec([32, 1, 1]);
        spec.user_sgprs = 8;
        spec.wave64 = false;
        crate::translate::UNALIGNED_BUFFERS_HERE.with(|c| c.set(Some(on)));
        let out = crate::translate::translate(&code, &plan, &spec).unwrap().spirv;
        crate::translate::UNALIGNED_BUFFERS_HERE.with(|c| c.set(None));
        out
    }

    #[test]
    fn proved_aligned_accesses_translate_as_before_word_for_word() {
        let mut a = Asm::new();
        a.vop2("v_lshlrev_b32", 1, I(2), 0);
        a.mubuf("buffer_load_dword", 2, 1, 0, I(0), 8, true, false);
        a.mubuf("buffer_load_dwordx2", 3, 1, 0, I(0), 16, true, false);
        a.mubuf("buffer_load_dwordx4", 5, 1, 0, I(0), 32, true, false);
        a.sopp("s_waitcnt", 0);
        a.mubuf("buffer_store_dword", 2, 1, 4, I(0), 0, true, false);
        a.mubuf("buffer_store_dwordx2", 3, 1, 4, I(0), 64, true, false);
        a.end();
        assert_eq!(classes(&a), [Align::Aligned; 5]);
        assert_eq!(spirv(&a, true), spirv(&a, false));
        // (And one not proved does differ: the check is there.)
        let mut b = Asm::new();
        b.vop2("v_lshlrev_b32", 1, I(1), 0);
        b.mubuf("buffer_load_dword", 2, 1, 0, I(0), 8, true, false);
        b.sopp("s_waitcnt", 0);
        b.mubuf("buffer_store_dword", 2, 1, 4, I(0), 0, true, false);
        b.end();
        assert_ne!(spirv(&b, true), spirv(&b, false));
    }

    #[test]
    fn low_bit_rules() {
        let k = Low::known;
        assert_eq!(k(1).add(k(3)), k(0));
        assert_eq!(k(2).mul(UNKNOWN), Low { k: 1, v: 0 });
        assert_eq!(k(0).mul(UNKNOWN), k(0));
        assert_eq!(UNKNOWN.shl(Some(2)), k(0));
        assert_eq!(UNKNOWN.shl(Some(1)), Low { k: 1, v: 0 });
        assert_eq!(UNKNOWN.or(k(1)), Low { k: 1, v: 1 });
        assert!(UNKNOWN.or(k(1)).unaligned());
        assert_eq!(UNKNOWN.and(k(0xfffffffc)), k(0));
        assert_eq!(k(1).meet(k(3)), Low { k: 1, v: 1 });
    }
}
