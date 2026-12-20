//! Fixes of the shared translator found by the native renderer's line of work (branch `native`,
//! its NATIVE-FINDINGS.md), taken into main as that line wrote them. The native line's own
//! `native.rs` holds these beside its binding model.

use super::{e, R, T};
use crate::Inst;
use rspirv::spirv::Word;

fn exec_consts_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("DS_EXEC_CONSTS").ok().as_deref() == Some("0"))
}

/// The constant [`exec_constant_slice`] slices at each lane, if `ins` writes
/// one into EXEC, by a move or as a bit field (`s_bfm_b64 exec, 32, 32`: the
/// upper half of a wave64, where a scan adds the lower half's total): (low,
/// high dword, 64-bit write). 0 and all lanes are the same in every lane and
/// are left to the plain instruction, where the write is of the whole mask: in a wave of 64 a
/// 32-bit write is of one half, the other half's lanes keep theirs (`s_mov_b32 exec_hi, 0`
/// turns off the upper lanes alone; review C33: the plain instruction turned off every lane
/// for `exec_lo, 0` and none for `exec_hi, 0`).
fn sliced_constant(ins: &Inst, wave64: bool) -> Option<(u32, u32, bool)> {
    if exec_consts_off() || !matches!(ins.sdst(), crate::OP_EXEC_LO | crate::OP_EXEC_HI) {
        return None;
    }
    // (As the translator widens 64-bit operands: inline integers sign-extended, literals zero-extended.)
    let constant = |s: u16| -> Option<(u32, u32)> {
        match s {
            128 => Some((0, 0)),
            129..=192 => Some(((s - 128) as u32, 0)),
            193..=208 => Some(((-((s - 192) as i32)) as u32, u32::MAX)),
            crate::OP_LITERAL => Some((ins.lit?, 0)),
            _ => None,
        }
    };
    let (lo, hi) = match (ins.enc, ins.name()?) {
        (crate::Enc::Sop1, "s_mov_b64" | "s_mov_b32") => constant(ins.ssrc0())?,
        (crate::Enc::Sop2, n @ ("s_bfm_b64" | "s_bfm_b32")) => {
            let k = if n == "s_bfm_b64" { 63 } else { 31 };
            let (size, at) = (constant(ins.ssrc0())?.0 & k, constant(ins.ssrc1())?.0 & k);
            let m = ((1u64 << size) - 1) << at;
            (m as u32, if k == 63 { (m >> 32) as u32 } else { 0 })
        }
        _ => return None,
    };
    let name = ins.name()?;
    let wide = name.ends_with("_b64");
    if (wide && ((lo == 0 && hi == 0) || (lo == u32::MAX && hi == u32::MAX))) || (!wide && !wave64 && (lo == 0 || lo == u32::MAX)) {
        return None;
    }
    Some((lo, hi, wide))
}

/// For the per-invocation analyses (`active::known_active`): `ins` writes a
/// constant into EXEC that [`exec_constant_slice`] slices, so this lane's
/// bit is not known after it.
pub(crate) fn slices_exec_constant(ins: &Inst, wave64: bool) -> bool {
    sliced_constant(ins, wave64).is_some()
}

/// Per lane (EXEC holding this lane's bit in bit 0, outside wave-mask mode),
/// `s_mov_b64 exec, <constant>` (or a constant bit field) gives each lane its own bit of the
/// hardware-layout constant (bit L for lane L) and `s_mov_b32 exec_lo|hi,
/// <constant>` the lanes of that half theirs, the other half keeping its
/// own: the lanes the constant leaves out stop executing, as on the
/// hardware. Before, the constant's bit 0 stood for every lane: 7 of the
/// game's compute programs translated per lane (its auto-exposure, three of
/// its GI probes' and the virtual geometry's instance counter) ran their
/// lane-0 step on every lane, the instance counter adding its wave's sum 64
/// times (the native line's finding of 2026-11-26 night). True when it
/// translated the instruction. (`DS_EXEC_CONSTS=0`: off, as before.)
pub(crate) fn exec_constant_slice(tr: &mut T, ins: &Inst, _name: &str) -> R<bool> {
    if tr.own_bit.is_some() {
        return Ok(false);
    }
    let Some((lo, hi, wide)) = sliced_constant(ins, tr.spec.wave64) else { return Ok(false) };
    let d = ins.sdst();
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let lane = tr.lane()?;
    let (k32, k31, one) = (tr.u(32), tr.u(31), tr.u(1));
    let in_hi = e(tr.b.u_greater_than_equal(bt, None, lane, k32))?;
    let sh = e(tr.b.bitwise_and(u, None, lane, k31))?;
    let bit_of = |tr: &mut T, word: u32| -> R<Word> {
        let w = tr.u(word);
        let x = e(tr.b.shift_right_logical(u, None, w, sh))?;
        e(tr.b.bitwise_and(u, None, x, one))
    };
    let new_bit = if wide {
        let bl = bit_of(tr, lo)?;
        let bh = bit_of(tr, hi)?;
        e(tr.b.select(u, None, in_hi, bh, bl))?
    } else {
        let b = bit_of(tr, lo)?;
        let old = tr.sreg(crate::OP_EXEC_LO as u32)?;
        let old_bit = e(tr.b.bitwise_and(u, None, old, one))?;
        let mine = if d == crate::OP_EXEC_LO { e(tr.b.logical_not(bt, None, in_hi))? } else { in_hi };
        e(tr.b.select(u, None, mine, b, old_bit))?
    };
    tr.set_sreg(crate::OP_EXEC_LO as u32, new_bit)?;
    let z = tr.u(0);
    tr.set_sreg(crate::OP_EXEC_HI as u32, z)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::sliced_constant;

    /// EXEC written with a constant field of lanes is sliced like a constant move; a field of
    /// every lane, of a size only the run knows, or for another register is not.
    #[test]
    fn constant_lane_fields_are_sliced() {
        let one = |w: u32| crate::decode_program(&[w, 0xBF81_0000]).unwrap()[0];
        let bfm64 = |dst: u32, size: u32, at: u32| {
            let op = crate::tables::SOP2.iter().find(|(_, n)| *n == "s_bfm_b64").unwrap().0 as u32;
            one(0x8000_0000 | op << 23 | dst << 16 | at << 8 | size)
        };
        assert_eq!(bfm64(126, 160, 160).name(), Some("s_bfm_b64"));
        assert_eq!(sliced_constant(&bfm64(126, 160, 160), true), Some((0, u32::MAX, true)));
        assert_eq!(sliced_constant(&bfm64(126, 132, 128), true), Some((15, 0, true)));
        assert_eq!(sliced_constant(&bfm64(126, 3, 128), true), None);
        assert_eq!(sliced_constant(&bfm64(106, 160, 160), true), None);
    }

    /// A 32-bit move of no lane or of all into one half of EXEC is the whole mask of a wave of
    /// 32 (left to the plain instruction) and one half's lanes of a wave of 64 (sliced).
    #[test]
    fn a_half_of_a_wave_of_64_is_sliced() {
        use crate::asm::{Asm, Src::*};
        let mov = |dst: u16, v: i32, wide: bool| {
            let mut a = Asm::new();
            a.sop1(if wide { "s_mov_b64" } else { "s_mov_b32" }, dst, I(v));
            a.end();
            crate::decode_program(&a.words()).unwrap()[0]
        };
        for (dst, v) in [(crate::OP_EXEC_LO, 0), (crate::OP_EXEC_LO, -1), (crate::OP_EXEC_HI, 0), (crate::OP_EXEC_HI, -1)] {
            assert_eq!(sliced_constant(&mov(dst, v, false), false), None);
            assert_eq!(sliced_constant(&mov(dst, v, false), true), Some((v as u32, if v < 0 { u32::MAX } else { 0 }, false)));
        }
        assert_eq!(sliced_constant(&mov(crate::OP_EXEC_LO, 0, true), true), None);
        assert_eq!(sliced_constant(&mov(crate::OP_EXEC_LO, -1, true), true), None);
    }
}
