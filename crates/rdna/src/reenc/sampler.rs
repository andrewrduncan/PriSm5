//! Shader-side sampler descriptor conversion for the native AMD backend.
//!
//! Field layouts and LOD precision follow Mesa's gfx10/11/12-rsrc.json and
//! ac_build_sampler_descriptor. The original guest S# is kept in its registers.

use super::{take_sgprs, Refusal};
use crate::{Enc, Inst, OP_VCC_LO};
use crate::asm::{Asm, Src::{Code, I, L, S}};

/// Hardware generation whose descriptor layout the re-encoded shader consumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeGfx {
    Gfx11,
    Gfx12,
}

/// A sampled image instruction whose sampler layout has been proved by the caller.
#[derive(Clone, Copy, Debug)]
pub struct SamplerUse {
    pub pc: u32,
    pub host: NativeGfx,
}

fn sampler_user(i: &Inst) -> bool {
    i.enc == Enc::Mimg && i.base_name().is_some_and(|name| {
        name.starts_with("image_sample") || name.starts_with("image_gather") || name.starts_with("image_get_lod")
    })
}

/// Select sampler conversions from proved descriptor snapshots indexed by Plan resources.
/// The caller establishes the required flags hold at every dynamic use and, for custom border
/// colours, either the same palette index is valid on the host or the program falls back.
pub fn plain_sampler_uses(
    code: &[Inst], plan: &crate::analysis::Plan, descriptors: &[Option<[u32; 4]>],
    host: NativeGfx, same_border_palette: bool,
) -> Result<Vec<SamplerUse>, Refusal> {
    let mut uses = Vec::new();
    for i in code.iter().filter(|i| sampler_user(i)) {
        let Some(resource) = plan.inst_res.get(&i.pc).and_then(|&(_, sampler)| sampler) else {
            return Err(Refusal(format!("{:#x}: image sampler has no descriptor provenance", i.pc)));
        };
        let Some(r) = plan.resources.get(resource) else {
            return Err(Refusal(format!("{:#x}: sampler index is outside the plan", i.pc)));
        };
        if r.kind != crate::analysis::ResKind::Sampler || r.runtime || r.picked || plan.approximate_samplers.contains(&resource) {
            return Err(Refusal(format!("{:#x}: S# is not a single provable sampler", i.pc)));
        }
        let Some(words) = descriptors.get(resource).and_then(|words| *words) else {
            let kinds: Vec<&str> = r.dwords.iter().map(|p| match p {
                crate::analysis::Prov::Unknown => "unknown",
                crate::analysis::Prov::User(_) => "user",
                crate::analysis::Prov::Const(_) => "const",
                crate::analysis::Prov::Mem(..) => "mem",
                crate::analysis::Prov::PtrLo(..) | crate::analysis::Prov::PtrHi(..) => "ptr",
                crate::analysis::Prov::Table(..) => "table",
                crate::analysis::Prov::Expr(_) => "expr",
                crate::analysis::Prov::Record(_) => "record",
            }).collect();
            return Err(Refusal(format!("{:#x}: S# has no valid descriptor snapshot (words: {})", i.pc, kinds.join(" "))));
        };
        if words[2] & ((1 << 28) | (1 << 30)) != 0 {
            return Err(Refusal(format!("{:#x}: sampler preclamp or PRT blend needs host semantics", i.pc)));
        }
        if words[3] >> 30 == 3 && !same_border_palette {
            return Err(Refusal(format!("{:#x}: sampler custom border palette is not mapped", i.pc)));
        }
        uses.push(SamplerUse { pc: i.pc, host });
    }
    Ok(uses)
}

/// Emit the scalar copy and conversion. SCC is restored before the sampling instruction.
pub(super) fn sampler_prefix(
    source: u16, mut free: u128, host: NativeGfx, pc: u32,
) -> Result<(Vec<u32>, u16), Refusal> {
    if source + 4 > OP_VCC_LO {
        return Err(Refusal(format!("{pc:#x}: S# exceeds general-purpose SGPRs")));
    }
    let unavailable = || Refusal(format!("{pc:#x}: no scalar scratch registers for S# shim"));
    let desc = take_sgprs(&mut free, 4, 4).ok_or_else(unavailable)?;
    let saved_scc = take_sgprs(&mut free, 1, 1).ok_or_else(unavailable)?;
    let temp = take_sgprs(&mut free, 1, 1).ok_or_else(unavailable)?;
    let mut a = Asm::new();
    // The high two bits are also RDNA's inline -2.0 constant (0xc0000000).
    // Use its canonical encoding so LLVM disassembly preserves instruction sizes.
    let border_type_mask = Code(245);
    a.sop2("s_cselect_b32", saved_scc, I(1), I(0));
    a.sop1("s_mov_b64", desc, S(source));
    a.sop1("s_mov_b64", desc + 2, S(source + 2));

    match host {
        NativeGfx::Gfx11 => {
            // Border pointer moved from low 12 bits to [29:18]. Border type is unchanged.
            a.sop2("s_bfe_u32", temp, S(desc + 3), L(12 << 16));
            a.sop2("s_lshl_b32", temp, S(temp), I(18));
            a.sop2("s_and_b32", desc + 3, S(desc + 3), border_type_mask);
            a.sop2("s_or_b32", desc + 3, S(desc + 3), S(temp));
        }
        NativeGfx::Gfx12 => {
            let perf_mip = take_sgprs(&mut free, 1, 1).ok_or_else(unavailable)?;
            // MIN/MAX_LOD have the same 8 fractional bits, with one extra integer bit.
            // PERF_MIP moves from word1 to two bits in each of word2 and word3.
            a.sop2("s_bfe_u32", perf_mip, S(desc + 1), L((4 << 16) | 24));
            a.sop2("s_bfe_u32", temp, S(desc + 1), L((12 << 16) | 12));
            a.sop2("s_lshl_b32", temp, S(temp), I(13));
            a.sop2("s_and_b32", desc + 1, S(desc + 1), L(0xf000_0fff));
            a.sop2("s_or_b32", desc + 1, S(desc + 1), S(temp));
            a.sop2("s_lshl_b32", temp, S(perf_mip), I(30));
            a.sop2("s_and_b32", desc + 2, S(desc + 2), L(0x2fff_ffff));
            a.sop2("s_or_b32", desc + 2, S(desc + 2), S(temp));
            a.sop2("s_bfe_u32", temp, S(desc + 3), L(12 << 16));
            a.sop2("s_lshl_b32", temp, S(temp), I(18));
            a.sop2("s_and_b32", desc + 3, S(desc + 3), border_type_mask);
            a.sop2("s_or_b32", desc + 3, S(desc + 3), S(temp));
            a.sop2("s_lshr_b32", perf_mip, S(perf_mip), I(2));
            a.sop2("s_or_b32", desc + 3, S(desc + 3), S(perf_mip));
        }
    }
    a.sopc("s_cmp_lg_u32", S(saved_scc), I(0));
    Ok((a.words(), desc))
}

pub(super) fn sampler_shim(i: &Inst, raw: &[u32], use_info: SamplerUse, free: u128) -> Result<Vec<u32>, Refusal> {
    if !sampler_user(i) || raw.len() < 2 {
        return Err(Refusal(format!("{:#x}: instruction has no sampler to convert", i.pc)));
    }
    let (mut out, desc) = sampler_prefix(i.mimg_ssamp(), free, use_info.host, i.pc)?;
    // SSAMP is bits 25:21 in word1. Preserve the other fields and any NSA words.
    out.push(raw[0]);
    out.push((raw[1] & !(0x1f << 21)) | (desc as u32 / 4) << 21);
    out.extend_from_slice(&raw[2..]);
    Ok(out)
}
