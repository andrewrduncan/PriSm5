//! Copy a proved linear 2D guest image view to the gfx11/12 descriptor layout.
//!
//! Address and image storage are shared with the guest only when the memory owner
//! has established layout equivalence. Tiled/metadata-backed images need a host
//! layout view or a shadow and are deliberately excluded by this first conversion.

use super::{dynamic_resource_format, host_vsharp_format, sampler, take_sgprs, NativeGfx, Refusal, SamplerUse};
use crate::{Enc, Inst, OP_VCC_LO};
use crate::asm::{Asm, Src::{I, L, S}};

/// A selected image access to a proved, linear, uncompressed 2D view.
#[derive(Clone, Copy, Debug)]
pub struct TsharpUse {
    pub pc: u32,
    pub guest_format: u16,
    pub host: NativeGfx,
    /// On gfx12, preserve the guest's 256-byte row alignment using a custom pitch.
    /// The caller proves plain single-level, non-array, linear storage and that
    /// all dynamic formats have this uncompressed texel byte size. Otherwise the
    /// caller proves that the host's default storage layout matches the backing.
    pub guest_pitch_bpe: Option<u8>,
    /// Load the host's T# instead of converting the guest's: (first SGPR of the pair holding
    /// the table's address, which the program never touches; byte offset in the table).
    pub table: Option<(u16, u32)>,
}

fn host_image_format(guest: u16) -> Option<u32> {
    // Mesa gfx10/11-rsrc.json: ordinary typed formats, small sRGB formats and BC1-7.
    // Other image-specific formats need additional layout/packing proofs.
    match guest {
        1..=77 => host_vsharp_format(guest as u8),
        128..=130 => Some(guest as u32 - 64),
        169..=182 => Some(guest as u32 - 60),
        _ => None,
    }
}

/// Native-owned memory (the standalone native backend, overhaul): only the host GPU writes and
/// reads guest images, so the guest's swizzle mode, array/pitch and compression fields pass
/// through unchanged and stay self-consistent. Images the guest CPU wrote in a swizzle the two
/// generations lay out differently will look wrong; that is accepted for now.
static NATIVE_OWNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_native_owned(on: bool) {
    NATIVE_OWNED.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn native_owned() -> bool {
    NATIVE_OWNED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The guest T# TYPE for each MIMG dimension the conversion takes: 1D, 2D, 3D, cube, 1D array,
/// 2D array (MSAA needs FMASK and stays out).
pub(crate) fn dim_type(dim: u32) -> Option<u32> {
    (dim <= 5).then_some(8 + dim)
}

/// Whether the host implements a gfx10 SW_MODE value as the same mode. gfx11 dropped the
/// standard (_S) and the non-XOR render/Z forms; it keeps linear, the display (_D) forms and
/// the XOR render/Z forms (Mesa addrlib gfx11 swizzle mode table). gfx12 renumbers its modes.
///
/// The XOR modes (16..=27) are implemented but not with the guest's address equation: the
/// guest tiled with gfx10.1 non-RB+ patterns and its own pipe count, the host hashes with
/// RB+ patterns and its own GB_ADDR_CONFIG (block-scrambled samples, R2 21:11). They pass
/// through only with DS_NATIVE_XOR_IN_PLACE=1 (A/B tests); otherwise they take shadows.
///
/// Memory the host itself wrote through an XOR-mode view (native render targets, storage
/// images: `mark_host_tiled`) holds the host's equation, so it is read in place too.
pub fn host_swizzle_mode(host: NativeGfx, mode: u32) -> bool {
    static XOR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let xor = *XOR.get_or_init(|| std::env::var("DS_NATIVE_XOR_IN_PLACE").as_deref() == Ok("1"));
    host == NativeGfx::Gfx11 && (matches!(mode, 0 | 2 | 6 | 10) || xor && matches!(mode, 18 | 22 | 24 | 26 | 27))
}

/// Whether gfx11 implements a gfx10 SW_MODE value at all (the hang guard: _S and the non-XOR
/// render/Z modes are undefined there), whatever equation it uses.
pub fn host_implements_swizzle_mode(host: NativeGfx, mode: u32) -> bool {
    host == NativeGfx::Gfx11 && matches!(mode, 0 | 2 | 6 | 10 | 18 | 22 | 24 | 26 | 27)
}

static HOST_TILED: std::sync::RwLock<Option<crate::HashSet<(u64, u32)>>> = std::sync::RwLock::new(None);

/// Guest surfaces (byte ranges) whose latest contents are in a written native shadow not yet
/// written back: views based in them are read through that shadow, never in place.
static SHADOWED: std::sync::RwLock<Vec<(u64, u64)>> = std::sync::RwLock::new(Vec::new());

/// A written shadow now holds `[start, end)`'s latest contents.
pub fn mark_shadowed(start: u64, end: u64) {
    let mut set = SHADOWED.write().unwrap();
    if !set.contains(&(start, end)) {
        set.push((start, end));
    }
}

/// `[start, end)`'s shadow went back to (or was dropped for) the guest's bytes.
pub fn unmark_shadowed(start: u64, end: u64) {
    SHADOWED.write().unwrap().retain(|&r| r != (start, end));
}

/// Whether a view based at `base` must read a written shadow (`mark_shadowed`).
/// The written-shadow ranges that hold `base`.
pub fn shadowed_ranges(base: u64) -> Vec<(u64, u64)> {
    SHADOWED.read().unwrap().iter().copied().filter(|&(start, end)| (start..end).contains(&base)).collect()
}

pub fn shadowed(base: u64) -> bool {
    SHADOWED.read().unwrap().iter().any(|&(start, end)| (start..end).contains(&base))
}

/// Whether a written shadow holds newer bytes than guest memory somewhere in `[start, end)`.
pub fn shadowed_overlap(start: u64, end: u64) -> bool {
    SHADOWED.read().unwrap().iter().any(|&(a, b)| a < end && start < b)
}

/// Record that the host wrote the surface at `base` in swizzle `mode` (its own equation).
pub fn mark_host_tiled(base: u64, mode: u32) {
    if !(16..=27).contains(&mode) || host_tiled(base, mode) {
        return;
    }
    HOST_TILED.write().unwrap().get_or_insert_with(Default::default).insert((base, mode));
}

/// The host CPU or a kernel wrote `[start, start + size)` in the guest's layout: surfaces
/// based there no longer hold the host's equation.
pub fn unmark_host_tiled(start: u64, size: u64) {
    if let Some(set) = HOST_TILED.write().unwrap().as_mut() {
        set.retain(|&(base, _)| !(start..start.saturating_add(size)).contains(&base));
    }
}

/// Whether the host wrote the surface at `base` in `mode` (see `mark_host_tiled`).
pub fn host_tiled(base: u64, mode: u32) -> bool {
    HOST_TILED.read().unwrap().as_ref().is_some_and(|set| set.contains(&(base, mode)))
}

fn plain_view(words: &[u32; 8]) -> bool {
    !(words[3] & (31 << 20) != 0 || words[5] & (0xff00_000f) != 0 || words[6] & (0x0030_7fff) != 0)
}

/// Sufficient evidence of refusal even after a successful write-back.
/// Give the view every possible host-tiling proof and ignore shadow state.
pub(super) fn impossible_in_place(host: NativeGfx, words: &[u32; 8]) -> bool {
    let sw = (words[3] >> 20) & 31;
    !plain_view(words) && !host_swizzle_mode(host, sw) && !host_implements_swizzle_mode(host, sw)
}

/// Whether the guest view `words` can be used in place (its guest-encoded T# converted, its
/// memory as it is). Native-owned: only in a swizzle mode with the guest's own equation, or
/// one the host itself wrote (or is writing) in, never a write through a compressed view
/// (metadata the host lays out differently: the 929dfc95 hang class); the rest go through
/// native shadows (backend-amd image table).
pub fn in_place_view(host: NativeGfx, words: &[u32; 8], writes: bool) -> bool {
    if shadowed(tsharp_base(words)) {
        return false;
    }
    let plain = plain_view(words);
    let compressed = words[6] & 0x0030_0000 != 0;
    let sw = (words[3] >> 20) & 31;
    let same_equation = host_swizzle_mode(host, sw) ||
        host_implements_swizzle_mode(host, sw) && (writes || host_tiled(tsharp_base(words), sw));
    // (A compressed write in place is safe native-owned: the T# shim strips COMPRESSION_EN
    // for every converted use, so no metadata is touched; through a shadow instead, a surface
    // a native draw wrote in the host's equation was detiled in the guest's: evo run 7.)
    let _ = compressed;
    plain || native_owned() && same_equation
}

/// The gfx11 T# for the guest view `words`, as the T# shim converts it with a static format
/// (`image_prefix`), for host descriptor tables. None: the format has no host equivalent.
pub fn gfx11_host_tsharp(words: &[u32; 8]) -> Option<[u32; 8]> {
    let format = host_image_format(((words[1] >> 20) & 0x1ff) as u16)?;
    let mut d = *words;
    if native_owned() {
        d[6] &= !0x00f0_0000;
    }
    let min_lod = (words[1] >> 8) & 0xfff;
    let max_mip = (words[5] >> 4) & 0xf;
    d[1] = (d[1] & 0xc000_00ff) | format << 20 | max_mip << 16;
    d[2] &= 0x7fff_ffff;
    d[5] = (d[5] & 0x00ff_ff0f) | min_lod.wrapping_shl(27);
    d[6] = (d[6] & 0xffff_fc00) | min_lod >> 5;
    Some(d)
}

pub fn tsharp_base(words: &[u32; 8]) -> u64 {
    (u64::from(words[0]) | u64::from(words[1] & 0xff) << 32) << 8
}

/// The 32-bit integer image atomics both generations encode alike (by name: the bridge maps
/// opcodes). gfx11 renamed inc/dec, and float atomics need a float-format proof: not admitted.
fn integer_atomic(name: &str) -> bool {
    matches!(name, "image_atomic_swap" | "image_atomic_cmpswap" | "image_atomic_add" | "image_atomic_sub"
        | "image_atomic_smin" | "image_atomic_umin" | "image_atomic_smax" | "image_atomic_umax"
        | "image_atomic_and" | "image_atomic_or" | "image_atomic_xor")
}

pub(super) fn image_user(i: &Inst) -> bool {
    i.enc == Enc::Mimg && dim_type(i.mimg_dim()).is_some() && i.base_name().is_some_and(|name| {
        name.starts_with("image_load") || name.starts_with("image_store") ||
        name.starts_with("image_sample") || name.starts_with("image_gather4") ||
        matches!(name, "image_get_lod" | "image_get_resinfo") || integer_atomic(name)
    })
}

/// Why `linear_image_uses` refuses this image instruction's form whatever its descriptor.
pub(crate) fn image_form_refusal(i: &Inst) -> Option<String> {
    (i.enc == Enc::Mimg && !i.base_name().is_some_and(|name| name.starts_with("image_bvh")) && !image_user(i))
        .then(|| format!("{:#x}: unsupported image instruction", i.pc))
}

/// Prove each selected T# from the Plan's resource snapshot. The memory owner must
/// also prove the linear host storage layout at the guest VA, including mip pitch.
/// This does not admit descriptor tables or views that can be picked dynamically.
pub fn linear_image_uses(
    code: &[Inst], plan: &crate::analysis::Plan, descriptors: &[Option<[u32; 8]>], host: NativeGfx,
) -> Result<Vec<TsharpUse>, Refusal> {
    let mut uses = Vec::new();
    for i in code.iter().filter(|i| i.enc == Enc::Mimg) {
        if i.base_name().is_some_and(|name| name.starts_with("image_bvh")) {
            continue;
        }
        if !image_user(i) {
            return Err(Refusal(format!("{:#x}: unsupported image instruction", i.pc)));
        }
        let Some(&(resource, _)) = plan.inst_res.get(&i.pc) else {
            return Err(Refusal(format!("{:#x}: image has no descriptor provenance", i.pc)));
        };
        let Some(r) = plan.resources.get(resource) else {
            return Err(Refusal(format!("{:#x}: image resource is outside the plan", i.pc)));
        };
        if r.kind != crate::analysis::ResKind::Image || r.runtime || r.picked {
            return Err(Refusal(format!("{:#x}: T# is not a single provable view", i.pc)));
        }
        let Some(words) = descriptors.get(resource).and_then(|words| *words) else {
            return Err(Refusal(format!("{:#x}: T# has no valid descriptor snapshot", i.pc)));
        };
        // GFX11 keeps the guest's TYPE (word3) and DEPTH/BASE_ARRAY (word4) where gfx10 has them
        // (`image_prefix` copies both): 1D, 2D, 3D, cube and the arrays convert alike. GFX12
        // moved them: plain 2D only there, for now.
        let ty = words[3] >> 28;
        let shaped = match host {
            NativeGfx::Gfx11 => (8..=13).contains(&ty),
            NativeGfx::Gfx12 => ty == 9 && i.mimg_dim() == 1 && words[4] == 0,
        };
        if !shaped {
            return Err(Refusal(format!("{:#x}: T# type {ty} with dimension {} is not converted for {host:?}", i.pc, i.mimg_dim())));
        }
        // SW_MODE=linear, no PRT or LOD counter,
        // cache overrides, sample pattern, or write/read compression.
        let plain = plain_view(&words);
        let writes = i.base_name().is_some_and(|n| n.starts_with("image_store") || n.starts_with("image_atomic"));
        let compressed = words[6] & 0x0030_0000 != 0;
        let sw = (words[3] >> 20) & 31;
        if !in_place_view(host, &words, writes) {
            return Err(Refusal(format!("{:#x}: T# requires a nontrivial host image layout (type {} sw {} {}{})", i.pc,
                words[3] >> 28, (words[3] >> 20) & 31, if compressed { "compressed " } else { "" }, if writes { "written" } else { "read" })));
        }
        if !plain && writes {
            mark_host_tiled(tsharp_base(&words), sw);
        }
        let guest_format = ((words[1] >> 20) & 0x1ff) as u16;
        if host_image_format(guest_format).is_none() {
            return Err(Refusal(format!("{:#x}: T# format {guest_format} has no admitted host equivalent", i.pc)));
        }
        if i.base_name().is_some_and(integer_atomic) && !matches!(guest_format, 20 | 21) {
            return Err(Refusal(format!("{:#x}: atomic image format is not R32_UINT/SINT", i.pc)));
        }
        let mut guest_pitch_bpe = None;
        if host == NativeGfx::Gfx12 && words[3] & 0x000f_f000 == 0 && words[5] & 0xf0 == 0 {
            if let Some(format) = crate::format::gfx10(guest_format) {
                let width = ((words[2] & 0xfff) << 2 | words[1] >> 30) + 1;
                let height = ((words[2] >> 14) & 0x3fff) + 1;
                let block = if format.block { 4 } else { 1 };
                let row_bytes = width.div_ceil(block) * format.bytes();
                if height > block && row_bytes.next_multiple_of(128) != row_bytes.next_multiple_of(256) {
                    if format.block || !matches!(format.bytes(), 1 | 2 | 4 | 8 | 16) {
                        return Err(Refusal(format!("{:#x}: unequal linear image pitches need a host layout view", i.pc)));
                    }
                    guest_pitch_bpe = Some(format.bytes() as u8);
                }
            }
        }
        uses.push(TsharpUse { pc: i.pc, guest_format, host, guest_pitch_bpe, table: None });
    }
    Ok(uses)
}

/// Copy the image descriptor and convert the displaced fields. The base, size,
/// mip levels and selectors remain in the shader's original dynamic values.
pub(super) fn image_prefix(
    source: u16, mut free: u128, use_info: TsharpUse, dynamic_formats: bool,
) -> Result<(Vec<u32>, u16), Refusal> {
    let pc = use_info.pc;
    if source + 8 > OP_VCC_LO {
        return Err(Refusal(format!("{pc:#x}: T# exceeds general-purpose SGPRs")));
    }
    if let Some(bpe) = use_info.guest_pitch_bpe {
        let matches_format = crate::format::gfx10(use_info.guest_format)
            .is_some_and(|format| !format.block && format.bytes() == bpe as u32);
        if use_info.host != NativeGfx::Gfx12 || !matches!(bpe, 1 | 2 | 4 | 8 | 16) ||
            (!matches_format && !(dynamic_formats && use_info.guest_format == 0)) {
            return Err(Refusal(format!("{pc:#x}: unsupported custom image pitch class")));
        }
    }
    let static_format = if dynamic_formats { None } else {
        Some(host_image_format(use_info.guest_format).ok_or_else(|| Refusal(format!("{pc:#x}: unsupported image format")))?)
    };
    let unavailable = || Refusal(format!("{pc:#x}: no scalar scratch registers for T# shim"));
    let desc = take_sgprs(&mut free, 8, 4).ok_or_else(unavailable)?;
    let saved_scc = take_sgprs(&mut free, 1, 1).ok_or_else(unavailable)?;
    let mut a = Asm::new();
    a.sop2("s_cselect_b32", saved_scc, I(1), I(0));
    for offset in (0..8).step_by(2) {
        a.sop1("s_mov_b64", desc + offset, S(source + offset));
    }
    // Native-owned: render targets and storage are written without DCC, so reads ignore the
    // metadata too (word 6's compression flags; gfx11 COMPRESSION_EN is bit 21).
    if native_owned() && use_info.host == NativeGfx::Gfx11 {
        a.sop2("s_and_b32", desc + 6, S(desc + 6), L(!0x00f0_0000u32));
    }
    let shift = match use_info.host { NativeGfx::Gfx11 => 20, NativeGfx::Gfx12 => 17 };
    let format = if let Some(format) = static_format {
        L(format << shift)
    } else {
        let mut format_free = free;
        let host = dynamic_resource_format(&mut a, desc + 1, &mut format_free, true).ok_or_else(unavailable)?;
        a.sop2("s_lshl_b32", host, S(host), I(shift));
        // Only the mapped value is live after the format selection.
        free &= !(1u128 << host);
        S(host)
    };
    let min_lod = take_sgprs(&mut free, 1, 1).ok_or_else(unavailable)?;
    let temp = take_sgprs(&mut free, 1, 1).ok_or_else(unavailable)?;
    // Both hosts move word1 MIN_LOD into words5/6 and word5 MAX_MIP into word1.
    a.sop2("s_bfe_u32", min_lod, S(desc + 1), L((12 << 16) | 8));
    a.sop2("s_bfe_u32", temp, S(desc + 5), L((4 << 16) | 4));
    a.sop2("s_and_b32", desc + 1, S(desc + 1), L(0xc000_00ff));
    match use_info.host {
        NativeGfx::Gfx11 => {
            a.sop2("s_lshl_b32", temp, S(temp), I(16));
            a.sop2("s_or_b32", desc + 1, S(desc + 1), format);
            a.sop2("s_or_b32", desc + 1, S(desc + 1), S(temp));
            a.sop2("s_and_b32", desc + 2, S(desc + 2), L(0x7fff_ffff));
            a.sop2("s_lshl_b32", temp, S(min_lod), I(27));
            a.sop2("s_and_b32", desc + 5, S(desc + 5), L(0x00ff_ff0f));
            a.sop2("s_or_b32", desc + 5, S(desc + 5), S(temp));
            a.sop2("s_lshr_b32", min_lod, S(min_lod), I(5));
            a.sop2("s_and_b32", desc + 6, S(desc + 6), L(0xffff_fc00));
            a.sop2("s_or_b32", desc + 6, S(desc + 6), S(min_lod));
        }
        NativeGfx::Gfx12 => {
            a.sop2("s_lshl_b32", temp, S(temp), I(12));
            a.sop2("s_or_b32", desc + 1, S(desc + 1), format);
            a.sop2("s_or_b32", desc + 1, S(desc + 1), S(temp));
            // BASE_LEVEL moved from word3 into word1, and LAST_LEVEL moved down one bit.
            a.sop2("s_bfe_u32", temp, S(source + 3), L((4 << 16) | 12));
            a.sop2("s_lshl_b32", temp, S(temp), I(25));
            a.sop2("s_or_b32", desc + 1, S(desc + 1), S(temp));
            a.sop2("s_and_b32", desc + 2, S(desc + 2), L(0x0fff_cfff));
            a.sop2("s_bfe_u32", temp, S(source + 3), L((4 << 16) | 16));
            a.sop2("s_lshl_b32", temp, S(temp), I(15));
            a.sop2("s_and_b32", desc + 3, S(desc + 3), L(0xfff0_0fff));
            a.sop2("s_or_b32", desc + 3, S(desc + 3), S(temp));
            // MIN_LOD_WARN moved three bits lower, MIN_LOD is now split 6+7 bits.
            a.sop2("s_bfe_u32", temp, S(source + 5), L((12 << 16) | 8));
            a.sop2("s_lshl_b32", temp, S(temp), I(5));
            a.sop2("s_and_b32", desc + 5, S(desc + 5), L(0x00f0_0000));
            a.sop2("s_or_b32", desc + 5, S(desc + 5), S(temp));
            a.sop2("s_lshl_b32", temp, S(min_lod), I(26));
            a.sop2("s_or_b32", desc + 5, S(desc + 5), S(temp));
            a.sop2("s_lshr_b32", min_lod, S(min_lod), I(6));
            // No compression or metadata addresses. Maximum uncompressed block 256B.
            a.sop2("s_or_b32", desc + 6, S(min_lod), L(1 << 15));
            a.sop1("s_mov_b32", desc + 7, I(0));
            if let Some(bpe) = use_info.guest_pitch_bpe {
                // Guest WIDTH-1 spans word1[31:30] and word2[11:0]. For a
                // power-of-two texel size, rounding the width up to 256 bytes
                // then subtracting one is an OR with alignment-in-texels-1.
                // gfx12 stores the custom pitch minus one in word4[15:0].
                a.sop2("s_bfe_u32", temp, S(source + 2), L(0x000c_0000));
                a.sop2("s_lshl_b32", temp, S(temp), I(2));
                a.sop2("s_lshr_b32", desc + 4, S(source + 1), I(30));
                a.sop2("s_or_b32", desc + 4, S(desc + 4), S(temp));
                a.sop2("s_or_b32", desc + 4, S(desc + 4), I(256 / bpe as i32 - 1));
            }
        }
    }
    a.sopc("s_cmp_lg_u32", S(saved_scc), I(0));
    Ok((a.words(), desc))
}

/// The image instruction with its T# loaded from a table of host descriptors. Changes no SCC.
fn image_table_load((pointer, offset): (u16, u32), pc: u32, free: &mut u128) -> Result<(Vec<u32>, u16), Refusal> {
    if pointer % 2 != 0 || offset % 32 != 0 || offset > 0xf_ffff {
        return Err(Refusal(format!("{pc:#x}: host image table address is not encodable")));
    }
    let desc = take_sgprs(free, 8, 4).ok_or_else(|| Refusal(format!("{pc:#x}: no scalar scratch registers for T# table load")))?;
    let mut a = Asm::new();
    // s_load_dwordx8 desc, [pointer], offset (SOFFSET null).
    a.raw(&[0xf400_0000 | 3 << 18 | u32::from(desc) << 6 | u32::from(pointer) >> 1, 0xfa00_0000 | offset]);
    a.sopp("s_waitcnt", 0xc07f); // LGKMCNT 0
    Ok((a.words(), desc))
}

pub(super) fn image_shim(i: &Inst, raw: &[u32], use_info: TsharpUse, samp: Option<SamplerUse>, free: u128, dynamic_formats: bool) -> Result<Vec<u32>, Refusal> {
    if !image_user(i) || raw.len() < 2 {
        return Err(Refusal(format!("{:#x}: instruction has no admitted image to convert", i.pc)));
    }
    if i.base_name().is_some_and(integer_atomic) && !matches!(use_info.guest_format, 20 | 21) {
        return Err(Refusal(format!("{:#x}: atomic image format is not R32_UINT", i.pc)));
    }
    if samp.is_some_and(|s| s.host != use_info.host) {
        return Err(Refusal(format!("{:#x}: T# and S# host generations differ", i.pc)));
    }
    let mut left = free;
    let (mut out, desc) = match use_info.table {
        Some(at) => image_table_load(at, i.pc, &mut left)?,
        None => image_prefix(i.mimg_srsrc(), free, use_info, dynamic_formats && !i.base_name().is_some_and(integer_atomic))?,
    };
    let mut raw = raw.to_vec();
    raw[1] = (raw[1] & !(0x1f << 16)) | (desc as u32 / 4) << 16;
    if let Some(use_info) = samp {
        // The sampler copy may reuse the T# prefix's temporary registers, but not
        // the converted octet that the MIMG still needs.
        out.extend(sampler::sampler_shim(i, &raw, use_info, free & !(0xffu128 << desc))?);
    } else {
        out.extend(raw);
    }
    Ok(out)
}

#[cfg(test)]
mod shadowed_tests {
    use super::*;

    #[test]
    fn a_written_shadow_takes_its_readers_off_the_in_place_path() {
        // A plain linear 2D view, in place until a written shadow holds its bytes.
        let words = [0x0123_4500u32, 0xc380_0000, 0x00ff_c0ff, 0x9000_0fac, 0, 0, 0, 0];
        let base = tsharp_base(&words);
        assert!(in_place_view(NativeGfx::Gfx11, &words, false));
        mark_shadowed(base, base + 0x40_0000);
        assert!(shadowed(base) && !in_place_view(NativeGfx::Gfx11, &words, false));
        unmark_shadowed(base, base + 0x40_0000);
        assert!(!shadowed(base) && in_place_view(NativeGfx::Gfx11, &words, false));
    }
}
