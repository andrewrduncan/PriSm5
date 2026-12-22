//! Standalone shader program preparation for the native runtime. Descriptor
//! proof remains with the memory owner, which can establish what is valid at
//! every dynamic use. This module shares the existing common-stage admission
//! and rewrite paths used by the E2 diagnostics.

use super::{common_subset_with_image_uses, linear_image_uses, listing, listing_decoder_id, plain_sampler_uses, plain_vsharp_uses, NativeGfx, Opts, Refusal, Stats};
use crate::{analysis, Inst};
use std::borrow::Cow;

#[derive(Clone, Copy, Debug)]
pub struct ComputeLaunch {
    pub code_base: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub wave: u8,
    pub host: NativeGfx,
}

/// The plan's resource indices are the indices used by descriptor snapshots.
/// Hold the original code, execution mode, and analysis together so snapshots
/// cannot accidentally be applied to a different program's plan.
pub struct ComputePlan<'a> {
    words: Cow<'a, [u32]>,
    code: Vec<Inst>,
    launch: ComputeLaunch,
    plan: analysis::Plan,
}

impl<'a> ComputePlan<'a> {
    pub fn new(words: &'a [u32], launch: ComputeLaunch) -> Result<Self, Refusal> {
        Self::from_words(Cow::Borrowed(words), launch)
    }

    fn from_words(words: Cow<'a, [u32]>, launch: ComputeLaunch) -> Result<Self, Refusal> {
        if !matches!(launch.wave, 32 | 64) || launch.rsrc2 & 1 != 0 || (launch.rsrc2 >> 11) & 3 == 3 {
            return Err(Refusal("unsupported compute entry ABI".into()));
        }
        let code = crate::decode_words(&words).map_err(|e| Refusal(format!("decode: {}", e.0)))?;
        if code.iter().any(crate::pcflow::is_pc_op) {
            return Err(Refusal("native linked call preparation requires a linked-set proof".into()));
        }
        let user = ((launch.rsrc2 >> 1) & 31) as u16;
        let plan = analysis::analyze(&code, user, 0);
        Ok(Self { words, code, launch, plan })
    }

    /// A direct image use that cannot be converted in place on this
    /// host, independently of address ownership, residency or shadow state.
    pub fn impossible_image_layout(&self, images: &[Option<[u32; 8]>]) -> bool {
        self.code.iter().filter(|i| super::image::image_user(i)).any(|i| {
            let Some(&(slot, _)) = self.plan.inst_res.get(&i.pc) else { return false };
            let Some(r) = self.plan.resources.get(slot) else { return false };
            r.kind == analysis::ResKind::Image && !r.runtime && !r.picked
                && images.get(slot).and_then(Option::as_ref)
                    .is_some_and(|words| super::image::impossible_in_place(self.launch.host, words))
        })
    }

    /// On a GFX12 host: the pc of a scalar buffer load whose offset the V# lowering cannot
    /// prove aligned. Every `s_buffer_*` instruction goes through `scalar_buffer_use`, so a
    /// preparation of this code refuses whatever its descriptors (in place or image table).
    /// It depends on the code alone: a refusal known before any descriptor work or flush.
    pub fn gfx12_scalar_offset_veto(&self) -> Option<u32> {
        if self.launch.host != NativeGfx::Gfx12 {
            return None;
        }
        self.code.iter()
            .find(|i| i.base_name().is_some_and(|n| n.starts_with("s_buffer_load_dword"))
                && !super::gfx12_scalar_offset_supported(&self.code, i))
            .map(|i| i.pc)
    }

    pub fn resources(&self) -> &analysis::Plan {
        &self.plan
    }

    /// Exact original code used by this plan, for validation against a current
    /// guest-code snapshot before using the cached analysis.
    pub fn words(&self) -> &[u32] {
        &self.words
    }
}

impl ComputePlan<'static> {
    /// Retain the code and its analysis in a runtime program cache, without
    /// borrowing a temporary guest snapshot or analyzing again on each hit.
    pub fn from_owned(words: Vec<u32>, launch: ComputeLaunch) -> Result<Self, Refusal> {
        Self::from_words(Cow::Owned(words), launch)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum GraphicsStage {
    Pixel,
    Primitive,
}

#[derive(Clone, Copy, Debug)]
pub struct GraphicsLaunch {
    pub code_base: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub wave: u8,
    pub host: NativeGfx,
    pub stage: GraphicsStage,
}

/// Keep the graphics entry layout and resource provenance bound to the shader.
/// The merged primitive stage has eight system SGPRs before its user data.
pub struct GraphicsPlan<'a> {
    words: &'a [u32],
    code: Vec<Inst>,
    launch: GraphicsLaunch,
    plan: analysis::Plan,
    user: u16,
}

impl<'a> GraphicsPlan<'a> {
    pub fn new(words: &'a [u32], launch: GraphicsLaunch) -> Result<Self, Refusal> {
        let user = (((launch.rsrc2 >> 1) & 31) | ((launch.rsrc2 >> 27) & 1) << 5) as u16;
        if !matches!(launch.wave, 32 | 64) || launch.rsrc2 & 1 != 0 || launch.rsrc2 >> 28 != 0 || user > 32 {
            return Err(Refusal("unsupported graphics entry allocation".into()));
        }
        let code = crate::decode_words(words).map_err(|e| Refusal(format!("decode: {}", e.0)))?;
        if code.iter().any(crate::pcflow::is_pc_op) {
            return Err(Refusal("native linked graphics preparation requires a linked-set proof".into()));
        }
        let user_base = match launch.stage { GraphicsStage::Pixel => 0, GraphicsStage::Primitive => 8 };
        let plan = analysis::analyze(&code, user, user_base);
        Ok(Self { words, code, launch, plan, user })
    }

    pub fn resources(&self) -> &analysis::Plan {
        &self.plan
    }

    pub fn user_sgprs(&self) -> u16 {
        self.user
    }

    /// Pixel memory side effects must execute even when depth or stencil rejects output.
    /// Its code and analysis for descriptor classes (`GraphicsClassPlan`).
    pub fn class_plan(&self) -> GraphicsClassPlan {
        GraphicsClassPlan { code: self.code.clone(), plan: self.plan.clone(), host: self.launch.host }
    }

    pub fn pixel_writes_memory(&self) -> bool {
        matches!(self.launch.stage, GraphicsStage::Pixel) && crate::translate::writes_memory(&self.code)
    }
}

/// Snapshots in Plan resource order, with the required layout and lifetime
/// proofs supplied by the caller. The image backing at its guest VA must have
/// the host linear layout, and every use must retain the admitted descriptor
/// class (including after GPU writes). Dynamic formats require the stronger
/// proof described by the corresponding Opts; each selected layout is still
/// checked by the existing admission functions.
#[derive(Clone, Copy, Default)]
pub struct DescriptorSnapshots<'a> {
    pub buffers: &'a [Option<[u32; 4]>],
    pub samplers: &'a [Option<[u32; 4]>],
    pub images: &'a [Option<[u32; 8]>],
    pub same_border_palette: bool,
    pub bvh_layout_proved: bool,
    pub dynamic_vsharp_formats: bool,
    pub dynamic_image_formats: bool,
}

pub enum Descriptors<'a> {
    Guest(DescriptorSnapshots<'a>),
    /// E2 diagnostic fixtures for which the caller has already proved and
    /// installed the host descriptors. This is not an implicit fallback for
    /// absent guest descriptor proofs.
    HostPatched,
}

pub type ComputeDescriptors<'a> = Descriptors<'a>;

pub struct Prepared {
    pub common_words: Vec<u32>,
    pub listing: String,
    pub stats: Stats,
    pub decoder_id: &'static str,
}

/// On gfx11 the verified scalar loads use the guest V#'s unchanged base,
/// stride and record count. The original scalar descriptor can be used in
/// place when the caller has proved a plain aligned layout and nonnegative
/// immediate. GFX12 uses a separate per-use descriptor for proved aligned
/// layouts, including a closed byte-stride-one view with dword-aligned extent.
fn scalar_buffer_use(host: NativeGfx, plan: &analysis::Plan, code: &[Inst], i: &Inst, proof: &DescriptorSnapshots<'_>) -> Result<Option<super::VsharpUse>, Refusal> {
    let refuse = |reason| Refusal(format!("{:#x}: guest scalar buffer layout is unproved ({reason})", i.pc));
    if !i.base_name().is_some_and(|n| n.starts_with("s_buffer_load_dword")) || i.w1 & (1 << 20) != 0 {
        return Err(refuse("scalar instruction or control"));
    }
    let &(index, _) = plan.inst_res.get(&i.pc).ok_or_else(|| refuse("unresolved resource"))?;
    let resource = plan.resources.get(index).ok_or_else(|| refuse("missing resource"))?;
    let words = proof.buffers.get(index).and_then(|w| *w).ok_or_else(|| refuse("missing descriptor snapshot"))?;
    if resource.kind != analysis::ResKind::Buffer || resource.runtime || resource.picked {
        return Err(refuse("dynamic or non-buffer resource"));
    }
    if words[1] & 0xc000_0000 != 0 || words[0] & 3 != 0 || words[3] & ((1 << 23) | (3 << 30)) != 0 {
        return Err(refuse("descriptor type, alignment or swizzle"));
    }
    // GFX12 repurposes reserved guest fields as stride scale and compression.
    // Convert a separate descriptor at the use; preserve live guest words.
    if host == NativeGfx::Gfx12 {
        let stride = (words[1] >> 16) & 0x3fff;
        // RDNA4 scalar buffers require dword-aligned stride and byte extent.
        // A byte-stride guest descriptor needs a separate bounds conversion.
        let byte_stride = stride == 1;
        if (!byte_stride && stride % 4 != 0) || ((stride == 0 || byte_stride) && words[2] % 4 != 0)
            || (byte_stride && resource.open)
        {
            return Err(refuse("stride or extent"));
        }
        // (A register offset not proved aligned: the shim clears its two low bits, as the
        // guest's scalar loads ignore them.)
        if !super::gfx12_scalar_offset_supported(code, i) {
            return Err(refuse("unaligned or register offset"));
        }
        if i.smem_sbase() % 4 != 0 || i.smem_sbase() + 4 > crate::OP_VCC_LO {
            return Err(refuse("descriptor SGPR alignment or range"));
        }
        return Ok(Some(super::VsharpUse { pc: i.pc, guest_format: None, scalar_byte_stride: byte_stride }));
    }
    Ok(None)
}

/// Prepare a standalone compute program in-process. The caller must include
/// the launch mode, guest address, descriptor class proofs, common words,
/// decoder ID and ACO build identity in its native store identity.
pub fn prepare(program: &ComputePlan<'_>, descriptors: ComputeDescriptors<'_>) -> Result<Prepared, Refusal> {
    let launch = program.launch;
    let user = (launch.rsrc2 >> 1) & 31;
    let system = ((launch.rsrc2 >> 7) & 7).count_ones() + u32::from(launch.rsrc2 & (1 << 10) != 0);
    let reserved = (1u128 << (user + system)) - 1;
    prepare_common(program.words(), &program.code, &program.plan, launch.code_base, launch.rsrc1, launch.wave, launch.host, reserved, descriptors, false, false)
}

/// Graphics preparation uses the same descriptor proof and common rewrite as
/// compute, with the graphics user/system register layout reserved. Hardware
/// stage input remapping and draw state remain the backend's responsibility.
pub fn prepare_graphics(program: &GraphicsPlan<'_>, descriptors: Descriptors<'_>) -> Result<Prepared, Refusal> {
    prepare_graphics_impl(program, descriptors, false)
}

/// Prepare the proven GFX12 vertex-only passthrough ABI. The draw owner must
/// establish that the host preallocates the vertices and primitives, forwards
/// the packed primitive in v0 and places the vertex ID in v3. The guest body
/// is checked for other incoming VGPR or allocation-message M0 dependencies.
/// This is deliberately separate from general NGG preparation.
pub fn prepare_gfx12_preallocated_passthrough(program: &GraphicsPlan<'_>, descriptors: Descriptors<'_>) -> Result<Prepared, Refusal> {
    prepare_gfx12_passthrough_impl(program, descriptors, Gfx12InstanceInput::Unused)
}

/// As for preallocated passthrough, with the additional draw-time proof that
/// the original guest draw invokes exactly one instance at instance zero.
/// The caller must supply the resolved draw's real arguments, including any
/// start-instance offset. `start_instance_slot` comes from the guest shader
/// metadata, and `user_data` is the final guest user-data snapshot emitted
/// for the native draw. This mode requires no host instance-input VGPR.
pub fn prepare_gfx12_preallocated_single_instance(program: &GraphicsPlan<'_>, descriptors: Descriptors<'_>, instance_count: u32, first_instance: u32, start_instance_slot: Option<u16>, user_data: &[u32]) -> Result<Prepared, Refusal> {
    if instance_count != 1 || first_instance != 0 {
        return Err(Refusal("GFX12 single-instance passthrough requires one instance at zero".into()));
    }
    if start_instance_slot.is_some_and(|slot| slot >= program.user_sgprs() || user_data.get(slot as usize) != Some(&first_instance)) {
        return Err(Refusal("GFX12 passthrough guest start-instance user slot is unproved".into()));
    }
    prepare_gfx12_passthrough_impl(program, descriptors, Gfx12InstanceInput::Zero)
}

/// Resolved guest draw and final native packet values for the calibrated GFX12
/// raw instance-ID input. `start_instance_slot` is the guest shader metadata
/// index, relative to its user data. `user_data` is the actual emitted data.
#[derive(Clone, Copy, Debug)]
pub struct Gfx12InstanceProof<'a> {
    pub instance_count: u32,
    pub first_instance: u32,
    pub start_instance_slot: Option<u16>,
    pub user_data: &'a [u32],
    pub host_instance_count: u32,
    pub host_first_instance: u32,
    pub host_es_vgpr_comp_cnt: u8,
}

/// The GFX12 stock instanced-vertex calibration established the physical v4
/// instance ID is zero-based; the guest adds its start from a user SGPR.
/// The native draw keeps the packet start zero and supplies the actual guest
/// slot, preventing a second addition. Caller also proves preallocation.
pub fn prepare_gfx12_preallocated_instanced(program: &GraphicsPlan<'_>, descriptors: Descriptors<'_>, proof: Gfx12InstanceProof<'_>) -> Result<Prepared, Refusal> {
    if proof.instance_count == 0 || proof.host_instance_count != proof.instance_count || proof.host_first_instance != 0 || proof.host_es_vgpr_comp_cnt != 1 {
        return Err(Refusal("GFX12 hardware instance input packet or VGPR allocation is unproved".into()));
    }
    match proof.start_instance_slot {
        Some(slot) if slot < program.user_sgprs() && proof.user_data.get(slot as usize) == Some(&proof.first_instance) => {},
        None if proof.first_instance == 0 => {},
        _ => return Err(Refusal("GFX12 passthrough guest start-instance user slot is unproved".into())),
    }
    prepare_gfx12_passthrough_impl(program, descriptors, Gfx12InstanceInput::Hardware)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Gfx12InstanceInput {
    Unused,
    Zero,
    Hardware,
}

fn prepare_gfx12_passthrough_impl(program: &GraphicsPlan<'_>, descriptors: Descriptors<'_>, instance: Gfx12InstanceInput) -> Result<Prepared, Refusal> {
    if program.launch.host != NativeGfx::Gfx12 || program.launch.wave != 64 || !matches!(program.launch.stage, GraphicsStage::Primitive) {
        return Err(Refusal("preallocated passthrough requires GFX12 wave64 NGG".into()));
    }
    let prepared = prepare_graphics(program, descriptors)?;
    finish_gfx12_passthrough(program, prepared, instance)
}

/// User data starts at s8 of a merged stage; 28 words leave room for the attribute ring's V#.
const MERGED_USER_DATA: u16 = 8;

/// Where a primitive shader's image table address goes: the user data word it is given in, and
/// the SGPR pair the program reads it from.
fn table_pointer_pairs(code: &[crate::Inst], user: u16) -> Result<(u16, u16), Refusal> {
    const FIRST: u16 = MERGED_USER_DATA;
    let read = code.iter().fold(0, |mask, i| mask | super::scalar_reads(i));
    let named = |r: u16| read >> r & 1 != 0 || code.iter().any(|i| crate::translate::may_write_sgpr(i, r));
    let free = |s: u16| !named(s) && !named(s + 1);
    let first = user.next_multiple_of(2);
    if first > 26 {
        return Err(Refusal("no user SGPR pair left for the primitive shader's image table".into()));
    }
    // A pair in user data that the program never names; else the first one after the guest's
    // user data whose entry value it never reads, copied at once to a high pair the program never names. (A merged stage's
    // hardware SGPRs are s0..s7, so nothing else arrives there; the pair must hold nothing the
    // guest reads: on every path its first access to either register is a write.)
    Ok(match (first..=26).step_by(2).find(|&s| free(FIRST + s)) {
        Some(slot) => (slot, FIRST + slot),
        None => {
            let unread = super::unread_at_entry(code)?;
            let slot = (first..=26).step_by(2).find(|&s| unread >> (FIRST + s) & 3 == 3)
                .ok_or_else(|| Refusal("the primitive shader may read every SGPR pair its image table could arrive in".into()))?;
            (slot, (40..=104).step_by(2).find(|&s| free(s))
                .ok_or_else(|| Refusal("no SGPR pair the primitive shader leaves alone for its image table".into()))?)
        }
    })
}

/// The single-instance passthrough with every image read through a table of host T#s: a
/// vertex shader's volumes, arrays and tiled views have no in-place form on GFX12. The table's
/// address arrives in a user SGPR pair the guest program never names, after its own user data,
/// so an ordinary scalar load reaches it anywhere in the body. `table_user_sgpr` and
/// `host_user_sgprs` count from the first user SGPR; the attribute ring follows them.
pub fn prepare_gfx12_single_instance_host_images(program: &GraphicsPlan<'_>, descriptors: DescriptorSnapshots<'_>, resources: &[bool]) -> Result<PreparedHostImages, Refusal> {
    let launch = program.launch;
    if launch.host != NativeGfx::Gfx12 || !matches!(launch.stage, GraphicsStage::Primitive) {
        return Err(Refusal("primitive host image table requires GFX12 NGG".into()));
    }
    if program.plan.resources.iter().any(|r| r.written) {
        return Err(Refusal("primitive host image table does not admit storage writes".into()));
    }
    const FIRST: u16 = MERGED_USER_DATA;
    let (slot, pointer) = table_pointer_pairs(&program.code, program.user)?;
    let host_user = slot + 2;
    let (offsets, table_slots) = host_image_table_offsets(&program.code, &program.plan, resources, &[])?;
    let mut uses = descriptor_uses(&program.code, &program.plan, &descriptors, launch.host, true)?;
    uses.images = program.code.iter().filter(|i| i.enc == crate::Enc::Mimg).zip(offsets).map(|(i, offset)| super::TsharpUse {
        pc: i.pc, guest_format: 0, host: launch.host, guest_pitch_bpe: None, table: Some((pointer, offset as u32)),
    }).collect();
    let reserved = (1u128 << 32.max(u32::from(FIRST + host_user.next_multiple_of(4)) + 4)) - 1 | 3u128 << pointer;
    let opts = Opts {
        code_base: Some(launch.code_base),
        float_mode: Some(((launch.rsrc1 >> 12) & 255) as u8),
        guest_vgprs: Some((((launch.rsrc1 & 63) + 1) * 4).min(256) as u16),
        guest_wave: Some(launch.wave),
        dynamic_vsharp_formats: descriptors.dynamic_vsharp_formats,
        ..Opts::default()
    };
    let (common_words, stats) = common_subset_with_image_uses(program.words, &opts, &uses.buffers, &uses.samplers, &uses.images, reserved)?;
    let listing = listing(&common_words, launch.code_base, launch.wave)?;
    let mut prepared = finish_gfx12_passthrough(program, Prepared { common_words, listing, stats, decoder_id: listing_decoder_id()? }, Gfx12InstanceInput::Zero)?;
    if pointer != FIRST + slot {
        // (The first instruction of all: before the prologue, every branch and every wait.)
        prepared.listing.insert_str(0, &format!("  s_mov_b64 s[{pointer}:{}], s[{}:{}]\n", pointer + 1, FIRST + slot, FIRST + slot + 1));
    }
    Ok(PreparedHostImages { prepared, table_user_sgpr: slot, host_user_sgprs: host_user, table_slots })
}

fn finish_gfx12_passthrough(program: &GraphicsPlan<'_>, mut prepared: Prepared, instance: Gfx12InstanceInput) -> Result<Prepared, Refusal> {
    prepared.listing = gfx12_preallocated_passthrough_listing(&prepared.listing, instance)?;
    let mut common = crate::decode_words(&prepared.common_words).map_err(|e| Refusal(format!("decode: {}", e.0)))?;
    // The listing intentionally omits these non-executing hints. Count the
    // same instructions so the body starts after the matched vertex mask.
    common.retain(|i| !matches!(i.base_name(), Some("s_inst_prefetch" | "s_code_end")));
    let body = common.get(GFX12_PASSTHROUGH_PROLOGUE.len()..).ok_or_else(|| Refusal("missing GFX12 passthrough body".into()))?;
    prove_gfx12_passthrough_body(body, instance)
        .map_err(|e| Refusal(format!("{} (primitive shader {:#x})", e.0, program.launch.code_base)))?;
    Ok(prepared)
}

// Match the complete straight-line guest prologue. In particular no branch
// may enter between the two EXEC masks or into the removed allocation setup.
const GFX12_PASSTHROUGH_PROLOGUE: &[&str] = &[
        "s_bfe_u32 vcc_hi, s3, 0x80008",
        "s_and_b32 s0, s3, 0xff",
        "s_lshl_b32 vcc_lo, vcc_hi, 12",
        "s_or_b32 m0, s0, vcc_lo",
        "s_nop 0",
        "s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)",
        "s_sub_i32 vcc_lo, 64, vcc_hi",
        "s_lshr_b64 exec, -1, vcc_lo",
        "exp prim v0, off, off, off done",
        "s_sub_i32 vcc_lo, 64, s0",
        "s_waitcnt expcnt(0)",
        "s_lshr_b64 exec, -1, vcc_lo",
    ];

fn gfx12_preallocated_passthrough_listing(listing: &str, instance: Gfx12InstanceInput) -> Result<String, Refusal> {
    let mut lines = listing.lines();
    for expected in GFX12_PASSTHROUGH_PROLOGUE {
        if lines.next().map(str::trim) != Some(*expected) {
            return Err(Refusal("unproved GFX12 passthrough allocation and EXEC prologue".into()));
        }
    }
    let mut output = String::new();
    use std::fmt::Write;
    for line in GFX12_PASSTHROUGH_PROLOGUE[..2].iter().chain(&GFX12_PASSTHROUGH_PROLOGUE[6..]) {
        writeln!(output, "  {line}").unwrap();
    }
    // The incoming hardware EXEC is not known to cover every vertex. Copy
    // only after the guest establishes the vertex mask, before its first use.
    output.push_str("  v_mov_b32_e32 v5, v3\n");
    match instance {
        Gfx12InstanceInput::Unused => {},
        Gfx12InstanceInput::Zero => output.push_str("  v_mov_b32_e32 v8, 0\n"),
        Gfx12InstanceInput::Hardware => output.push_str("  v_mov_b32_e32 v8, v4\n"),
    }
    for line in lines {
        if line.contains("MSG_GS_ALLOC_REQ") {
            return Err(Refusal("multiple NGG allocation messages".into()));
        }
        writeln!(output, "{line}").unwrap();
    }
    Ok(output)
}

// Each bit means every vertex in that set has the VGPR defined on
// every incoming path. An empty set satisfies all bits. Both sets are
// relative to the original vertex EXEC, never the whole hardware wave.
#[derive(Clone, Copy)]
struct VertexFacts {
    active: u16,
    inactive: u16,
    m0_defined: bool,
    full: bool,
    saved: Option<u16>,
    // One inner EXEC snapshot. It is a subset of the vertex mask, never
    // sufficient to initialize an entry VGPR or authorize an export.
    inner: Option<u16>,
}

impl VertexFacts {
    fn join(self, other: Self) -> Self {
        Self {
            active: self.active & other.active,
            inactive: self.inactive & other.inactive,
            m0_defined: self.m0_defined && other.m0_defined,
            full: self.full && other.full,
            saved: self.saved.filter(|&r| other.saved == Some(r)),
            inner: self.inner.filter(|&r| other.inner == Some(r)),
        }
    }
}

// Only forward branches inside the body, all reconverging before exports.
// A single address-order pass therefore sees every predecessor at each join.
fn prove_gfx12_passthrough_body(body: &[Inst], instance: Gfx12InstanceInput) -> Result<(), Refusal> {
    use crate::{Enc, Ext, OP_EXEC_LO, OP_M0};
    let mut fallthrough = Some(VertexFacts {
        inactive: u16::MAX,
        active: (1 << 5) | (u16::from(instance != Gfx12InstanceInput::Unused) << 8),
        m0_defined: false, full: true, saved: None, inner: None,
    });
    let mut joins = std::collections::BTreeMap::<u32, VertexFacts>::new();
    let mut exporting = false;
    for (index, i) in body.iter().enumerate() {
        let mut facts = match (fallthrough, joins.remove(&i.pc)) {
            (Some(a), Some(b)) => a.join(b),
            (Some(a), None) | (None, Some(a)) => a,
            _ => return Err(Refusal(format!("{:#x}: unreachable GFX12 vertex instruction", i.pc))),
        };
        let name = i.base_name().ok_or_else(|| Refusal(format!("{:#x}: unknown passthrough instruction", i.pc)))?;
        let refuse = |reason| Refusal(format!("{:#x}: {reason}", i.pc));
        let branch = i.branch_target();
        if let Some(target) = branch {
            if exporting || target <= i.pc.saturating_add(4) || body[index + 1..].binary_search_by_key(&target, |op| op.pc).is_err()
                || !matches!(name, "s_branch" | "s_cbranch_execz" | "s_cbranch_execnz" | "s_cbranch_scc0" | "s_cbranch_scc1")
            {
                return Err(Refusal(format!("{:#x}: unproved control flow in GFX12 passthrough body: {name}", i.pc)));
            }
            // On the zero edge no active vertex can miss a definition
            // skipped by this branch. The inactive group is unchanged.
            let mut taken = facts;
            if name == "s_cbranch_execz" {
                taken.active = u16::MAX;
            } else if name == "s_cbranch_execnz" {
                facts.active = u16::MAX;
            }
            joins.entry(target).and_modify(|prior| *prior = prior.join(taken)).or_insert(taken);
            fallthrough = (name != "s_branch").then_some(facts);
            continue;
        }
        let mov = i.enc == Enc::Sop1 && name == "s_mov_b64";
        let from_saved = facts.saved == Some(i.ssrc0());
        let restore = mov && i.sdst() == OP_EXEC_LO && from_saved;
        let inner_restore = mov && i.sdst() == OP_EXEC_LO && facts.inner == Some(i.ssrc0());
        let pair = i.sdst() <= crate::OP_VCC_LO && i.sdst() % 2 == 0;
        // AND_SAVEEXEC stores the old mask before intersecting it. A
        // nested save must leave the full snapshot intact for later export.
        let save_and = i.enc == Enc::Sop1 && name == "s_and_saveexec_b64" && pair
            && (facts.full || facts.saved.is_some_and(|r| r != i.sdst()));
        let intersect = i.enc == Enc::Sop2 && name == "s_and_b64" && i.sdst() == OP_EXEC_LO
            && (i.ssrc0() == OP_EXEC_LO || i.ssrc1() == OP_EXEC_LO);
        let complement = i.enc == Enc::Sop2 && name == "s_andn2_b64" && i.sdst() == OP_EXEC_LO
            && from_saved && i.ssrc1() == OP_EXEC_LO;
        let narrow = name.starts_with("v_cmpx") && matches!(i.enc, Enc::Vopc | Enc::Vop3);
        let restrict = narrow || save_and || intersect || complement || inner_restore;
        let writes_exec = crate::translate::may_write_sgpr(i, OP_EXEC_LO) || crate::translate::may_write_sgpr(i, OP_EXEC_LO + 1);
        if crate::pcflow::is_pc_op(i) || name.starts_with("s_cbranch") || name.starts_with("s_sendmsg")
            || name.contains("setreg") || name.contains("movrel")
            || name.contains("readlane") || name.contains("readfirstlane") || name.contains("writelane") || name.contains("permlane")
            || i.ext != Ext::None || (writes_exec && !restore && !restrict)
            || (exporting && (writes_exec || restrict)) || (restrict && !save_and && facts.saved.is_none())
        {
            let modifier = match i.ext {
                Ext::None => "",
                Ext::Dpp16(_) => " DPP16",
                Ext::Dpp8(..) => " DPP8",
                Ext::Sdwa(_) => " SDWA",
            };
            return Err(Refusal(format!(
                "{:#x}: unproved control flow or lane operation in GFX12 passthrough body: {name}{modifier}", i.pc
            )));
        }
        if i.enc == Enc::Exp || name == "s_endpgm" {
            if !facts.full || !joins.is_empty() || name == "s_endpgm" && index + 1 != body.len() {
                return Err(refuse("GFX12 vertex paths must reconverge with full EXEC before export or exit"));
            }
            exporting = true;
        }
        if facts.saved.is_some_and(|r| crate::translate::may_write_sgpr(i, r)) {
            facts.saved = None;
        }
        if facts.inner.is_some_and(|r| crate::translate::may_write_sgpr(i, r)) {
            facts.inner = None;
        }
        if save_and {
            if facts.full {
                facts.saved = Some(i.sdst());
            } else {
                facts.inner = Some(i.sdst());
            }
        }
        // Programs can move the snapshot through VCC between two guarded
        // regions. Follow only exact pair copies. The old copy is forgotten
        // and any subsequent write to either half invalidates the new one.
        if mov && pair && (from_saved || facts.full && i.ssrc0() == OP_EXEC_LO) {
            facts.saved = Some(i.sdst());
        }
        // EXP has no M0 operand. The shared conservative scalar-read helper
        // covers explicit M0 sources as well as DS and other implicit users.
        if !facts.m0_defined && i.enc != Enc::Exp && crate::wavered::reads_sgpr(i, OP_M0) {
            return Err(refuse("GFX12 passthrough reads allocation M0"));
        }
        if i.sdst() == OP_M0 && (matches!(name, "s_mov_b32" | "s_movk_i32") || i.enc == Enc::Sop2 && !name.ends_with("64")) {
            facts.m0_defined = true;
        }
        // Only count proved full-dword writes. More complex VALU and
        // partial memory results can use already-defined registers, but do
        // not establish an unknown entry VGPR as initialized.
        let full_valu_write = matches!(i.enc, Enc::Vop1 | Enc::Vop2) && (name.ends_with("_b32")
            || name.ends_with("_f32") && !name.contains("cvt") || name.starts_with("v_cvt_f32_"))
            // The guest VOP2 add writes the complete dword; the host
            // spelling is v_add_nc_u32. Extensions were refused above.
            || i.enc == Enc::Vop2 && name == "v_add_u32"
            || i.enc == Enc::Vop3 && matches!(name, "v_cvt_f32_u32" | "v_add_u32" | "v_sub_u32" | "v_subrev_u32" | "v_mul_lo_u32"
                | "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_fma_f32" | "v_bfe_u32" | "v_bfe_i32" | "v_cndmask_b32");
        // Ordinary dword loads define their destination tuple. Keep
        // partial-width and fault-status returns out of this proof.
        let global = i.enc == Enc::Global && crate::bits(i.w1, 23, 1) == 0
            && matches!(name, "global_load_dword" | "global_load_dwordx2" | "global_load_dwordx3" | "global_load_dwordx4");
        // An image read writes one whole dword for each component of its mask.
        let image = i.enc == Enc::Mimg && i.mimg_dmask() != 0 && !i.mimg_d16() && i.mimg_tfe_lwe() == 0
            && (name == "image_load" || name.starts_with("image_sample"));
        let definite_write = full_valu_write || global || image || matches!(i.enc, Enc::Mubuf | Enc::Mtbuf)
            && matches!(name, "buffer_load_format_x" | "buffer_load_format_xy" | "buffer_load_format_xyz" | "buffer_load_format_xyzw"
                | "buffer_load_dword" | "buffer_load_dwordx2" | "buffer_load_dwordx3" | "buffer_load_dwordx4")
            && crate::bits(i.w1, 23, 1) == 0;
        for v in 0..9 {
            // Disabled export components often encode v0 as padding.
            // Compressed exports keep the conservative packed-source check.
            let (read, write) = if i.enc == Enc::Exp && !i.exp_compr() {
                ((0..4).any(|k| i.exp_en() & (1 << k) != 0 && i.exp_src(k) == v), false)
            } else {
                crate::wavered::vgpr_rw(i, v)
            };
            if read && facts.active & (1 << v) == 0 {
                return Err(Refusal(format!("{:#x}: GFX12 passthrough reads unproved entry v{v}", i.pc)));
            }
            if write && definite_write {
                facts.active |= 1 << v;
            }
        }
        // Read operands under the old mask before applying a compare.
        if restore {
            facts.active &= facts.inactive;
            facts.inactive = u16::MAX;
        } else if complement {
            std::mem::swap(&mut facts.active, &mut facts.inactive);
        } else if inner_restore {
            // We know only that the snapshot is a subset. Forget which
            // group each vertex came from, retaining whole-mask facts.
            facts.active &= facts.inactive;
            facts.inactive = facts.active;
        } else if restrict {
            // Any formerly active vertex may now join the inactive ones.
            facts.inactive &= facts.active;
        }
        if restrict || restore {
            facts.full = restore;
        }
        fallthrough = Some(facts);
    }
    if !joins.is_empty() || !fallthrough.is_some_and(|f| f.full) {
        return Err(Refusal("GFX12 vertex body does not restore EXEC".into()));
    }
    Ok(())
}

/// Diagnostic comparison to the existing Vulkan translator, which treats
/// the PS5 `_a` image sample/gather opcodes as their base forms. The hardware
/// filtering difference is unknown. The ordinary graphics path preserves the
/// opcode and refuses when the host decoder cannot interpret it.
pub fn prepare_graphics_vulkan_compatible(program: &GraphicsPlan<'_>, descriptors: Descriptors<'_>) -> Result<Prepared, Refusal> {
    prepare_graphics_impl(program, descriptors, true)
}

fn prepare_graphics_impl(program: &GraphicsPlan<'_>, descriptors: Descriptors<'_>, sample_a_base_ops: bool) -> Result<Prepared, Refusal> {
    let launch = program.launch;
    let user = u32::from(program.user);
    let reserved_count = match launch.stage {
        GraphicsStage::Pixel => 32.max(user + 8),
        GraphicsStage::Primitive => 32.max(8 + user.next_multiple_of(4) + 4),
    };
    let reserved = (1u128 << reserved_count) - 1;
    prepare_common(program.words, &program.code, &program.plan, launch.code_base, launch.rsrc1, launch.wave, launch.host, reserved, descriptors, sample_a_base_ops, false)
}

/// Proof supplied by the image owner for a per-draw table of host T#s. Each
/// true entry refers to the exact host view for that resource index, including
/// base address, layout, compression metadata and subresource. The table has
/// one 32-byte slot per resource index, including unused holes.
/// `ps_system_sgprs` is the proved number of system SGPRs after guest user data
/// that must be remapped when appending the table pointer.
pub struct HostImageTableProof<'a> {
    pub resources: &'a [bool],
    /// Exact host views additionally proved suitable for storage writes,
    /// including write-back visibility and their lifetime through completion.
    /// A resource not marked here remains read-only even if it has a table slot.
    pub writable_resources: &'a [bool],
    pub ps_system_sgprs: u8,
}

pub struct PreparedHostImages {
    pub prepared: Prepared,
    pub table_user_sgpr: u16,
    pub host_user_sgprs: u16,
    pub table_slots: usize,
}

/// Prepare static pixel image uses from a host descriptor
/// table. The caller installs the current host T#s at draw time; no host image
/// virtual address is embedded into the cached code. Buffer/sampler proofs
/// remain required. Ordinary stores require an explicit writable-view proof;
/// dynamically selected images, atomics and NGG are not admitted.
pub fn prepare_graphics_host_images(program: &GraphicsPlan<'_>, descriptors: DescriptorSnapshots<'_>, proof: HostImageTableProof<'_>) -> Result<PreparedHostImages, Refusal> {
    prepare_graphics_host_images_impl(program, descriptors, proof, false)
}

/// The calibrated GFX12 pixel entry with perspective-center barycentrics
/// and packed unsigned integer screen XY. The caller proves the host PS
/// input registers and ordinary pixel-center viewport/target semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gfx12PackedXyInputs {
    pub guest_enable: u32,
    pub guest_addr: u32,
    pub host_enable: u32,
    pub host_addr: u32,
}

/// Prepare the two captured host-image pixel programs whose guest entry has
/// float screen X/Y in v2/v3 (0x302) and whose calibrated GFX1201 physical
/// entry has packed XY in v2 (0x8002). Unpack before the first original
/// instruction, leaving perspective-center v0/v1 and scalar ABI untouched.
/// The exact adapter instructions are part of the listing and therefore the
/// persistent host program identity. No draw-time admission is implied.
pub fn prepare_gfx12_packed_xy_host_images(program: &GraphicsPlan<'_>, descriptors: DescriptorSnapshots<'_>, proof: HostImageTableProof<'_>, inputs: Gfx12PackedXyInputs) -> Result<PreparedHostImages, Refusal> {
    let launch = program.launch;
    if launch.host != NativeGfx::Gfx12 || !matches!(launch.stage, GraphicsStage::Pixel) || launch.wave != 64
        || program.user != 2 || proof.ps_system_sgprs != 1
        || inputs != (Gfx12PackedXyInputs { guest_enable: 0x302, guest_addr: 0x302, host_enable: 0x8002, host_addr: 0x8002 })
    {
        return Err(Refusal("GFX12 packed XY pixel entry is unproved".into()));
    }
    let mut result = prepare_graphics_host_images(program, descriptors, proof)?;
    result.prepared.listing = gfx12_packed_xy_listing(&result.prepared.listing)?;
    result.prepared.stats.out_insts += 6;
    Ok(result)
}

fn gfx12_packed_xy_listing(listing: &str) -> Result<String, Refusal> {
    let (header, body) = listing.split_once('\n').ok_or_else(|| Refusal("GFX12 packed XY image table header missing".into()))?;
    if header != "native_ps_image_table 2, 1" {
        return Err(Refusal("GFX12 packed XY image table header differs from calibration".into()));
    }
    // Extract Y before modifying v2. These values are unsigned pixel indices;
    // add 0.5 to recreate the guest floating-point pixel center. Inserting
    // before the first original label makes the adapter execute only on entry.
    let adapter = "  v_lshrrev_b32_e32 v3, 16, v2\n  v_and_b32_e32 v2, 0xffff, v2\n  v_cvt_f32_u32_e32 v2, v2\n  v_cvt_f32_u32_e32 v3, v3\n  v_add_f32_e32 v2, 0.5, v2\n  v_add_f32_e32 v3, 0.5, v3\n";
    Ok(format!("{header}\n{adapter}{body}"))
}

/// Explicit diagnostic matching the translated Vulkan path's existing
/// sample_a opcode normalization, with the same host view proof. This does
/// not claim the original extended sampling operation's hardware precision.
pub fn prepare_graphics_host_images_vulkan_compatible(program: &GraphicsPlan<'_>, descriptors: DescriptorSnapshots<'_>, proof: HostImageTableProof<'_>) -> Result<PreparedHostImages, Refusal> {
    prepare_graphics_host_images_impl(program, descriptors, proof, true)
}

fn prepare_graphics_host_images_impl(program: &GraphicsPlan<'_>, descriptors: DescriptorSnapshots<'_>, proof: HostImageTableProof<'_>, sample_a_base_ops: bool) -> Result<PreparedHostImages, Refusal> {
    let launch = program.launch;
    if !matches!(launch.stage, GraphicsStage::Pixel) || !(1..=8).contains(&proof.ps_system_sgprs) {
        return Err(Refusal("host image table requires proved pixel system inputs".into()));
    }
    let slot = program.user.next_multiple_of(2);
    let host_user = slot + 2;
    if host_user > 32 {
        return Err(Refusal("host image table pointer exceeds user SGPR allocation".into()));
    }
    let (offsets, table_slots) = host_image_table_offsets(&program.code, &program.plan, proof.resources, proof.writable_resources)?;
    let reserved_count = 32.max(u32::from(host_user) + u32::from(proof.ps_system_sgprs));
    let reserved = (1u128 << reserved_count) - 1;
    let prepared = with_host_table_octets(reserved, 32, reserved_count, |reserved| {
        let mut prepared = prepare_common(program.words, &program.code, &program.plan, launch.code_base, launch.rsrc1, launch.wave, launch.host, reserved, Descriptors::Guest(descriptors), sample_a_base_ops, true)?;
        let octets = annotate_host_image_table(&mut prepared, &offsets, format!("native_ps_image_table {}, {}\n", program.user, proof.ps_system_sgprs))?;
        Ok((prepared, octets))
    })?;
    Ok(PreparedHostImages { prepared, table_user_sgpr: slot, host_user_sgprs: host_user, table_slots })
}

/// Compute dispatch host image table proof. The image owner supplies the
/// exact current host view for every used resource and independently proves
/// the ownership/write-back lifetime for storage writes.
pub struct ComputeHostImageTableProof<'a> {
    pub resources: &'a [bool],
    pub writable_resources: &'a [bool],
}

pub struct PreparedComputeHostImages {
    pub prepared: Prepared,
    pub table_user_sgpr: u16,
    /// Final host COMPUTE_PGM_RSRC2 (only USER_SGPR differs from guest).
    /// Pass the ORIGINAL guest RSRC2 to ACO's compute entry ABI lowering.
    pub host_rsrc2: u32,
    pub table_slots: usize,
}

/// Static host-image uses for a standalone compute dispatch. The caller owns
/// the table and every allocation through retirement, and appends its pointer
/// to the actual host user-data snapshot at `table_user_sgpr`.
pub fn prepare_compute_host_images(program: &ComputePlan<'_>, descriptors: DescriptorSnapshots<'_>, proof: ComputeHostImageTableProof<'_>) -> Result<PreparedComputeHostImages, Refusal> {
    let launch = program.launch;
    let user = ((launch.rsrc2 >> 1) & 31) as u16;
    let slot = user.next_multiple_of(2);
    let host_user = slot + 2;
    // Compute's user-data allocation is limited to 16 SGPRs on these hosts.
    if host_user > 16 {
        return Err(Refusal("compute host image table exceeds user SGPR allocation".into()));
    }
    let tg_size = u32::from(launch.rsrc2 & (1 << 10) != 0);
    let system_count = match launch.host {
        NativeGfx::Gfx11 => ((launch.rsrc2 >> 7) & 7).count_ones() + tg_size,
        // Workgroup IDs come from TTMP on GFX12. TG_SIZE, if enabled,
        // is the only ordinary hardware system SGPR following user data.
        NativeGfx::Gfx12 => tg_size,
    };
    let (offsets, table_slots) = host_image_table_offsets(&program.code, &program.plan, proof.resources, proof.writable_resources)?;
    // The host entry's user SGPRs (with the table pointer) and system SGPRs; the shims may use
    // any other dead register (ACO picks the table's T# octets after them, from liveness).
    let reserved = (1u128 << (u32::from(host_user) + system_count)) - 1;
    let entry = u32::from(host_user) + system_count;
    let prepared = with_host_table_octets(reserved, entry.next_multiple_of(2), entry, |reserved| {
        let mut prepared = prepare_common(program.words(), &program.code, &program.plan, launch.code_base, launch.rsrc1, launch.wave, launch.host, reserved, Descriptors::Guest(descriptors), false, true)?;
        let octets = annotate_host_image_table(&mut prepared, &offsets, format!("native_cs_image_table {user}, {system_count}\n"))?;
        Ok((prepared, octets))
    })?;
    let host_rsrc2 = (launch.rsrc2 & !0x3e) | (u32::from(host_user) << 1);
    Ok(PreparedComputeHostImages { prepared, table_user_sgpr: slot, host_rsrc2, table_slots })
}

fn host_image_table_offsets(code: &[Inst], plan: &analysis::Plan, resources: &[bool], writable_resources: &[bool]) -> Result<(Vec<usize>, usize), Refusal> {
    let mut offsets = Vec::new();
    let mut table_slots = 0usize;
    for i in code.iter().filter(|i| i.enc == crate::Enc::Mimg) {
        let name = i.base_name().unwrap_or("");
        if !(name.starts_with("image_load") || name.starts_with("image_sample") || name.starts_with("image_gather4") || matches!(name, "image_get_lod" | "image_get_resinfo" | "image_store" | "image_store_mip")) {
            return Err(Refusal(format!("{:#x}: host table image instruction is not admitted ({name})", i.pc)));
        }
        let &(index, _) = plan.inst_res.get(&i.pc).ok_or_else(|| Refusal(format!("{:#x}: no host image provenance", i.pc)))?;
        let resource = plan.resources.get(index).ok_or_else(|| Refusal("host image resource is outside the plan".into()))?;
        if resource.kind != analysis::ResKind::Image || resource.runtime || resource.open || resource.picked || !resources.get(index).copied().unwrap_or(false) {
            return Err(Refusal(format!("{:#x}: host image view is unproved ({:?} runtime {} open {} picked {} listed {})", i.pc,
                resource.kind, resource.runtime, resource.open, resource.picked, resources.get(index).copied().unwrap_or(false))));
        }
        if resource.written && !writable_resources.get(index).copied().unwrap_or(false) {
            return Err(Refusal(format!("{:#x}: writable host image view is unproved", i.pc)));
        }
        let offset = index.checked_mul(32).filter(|&o| o <= 0xfffff).ok_or_else(|| Refusal("host image table offset overflow".into()))?;
        table_slots = table_slots.max(index + 1);
        offsets.push(offset);
    }
    if offsets.is_empty() {
        return Err(Refusal("host image table contains no image uses".into()));
    }
    Ok((offsets, table_slots))
}

/// `rewrite` (given the reserved SGPRs) until the octets it leaves dead at each MIMG do not all
/// overlap a pair the lift keeps for the whole program. The lift puts its table pointer in the
/// highest pair no instruction names, which can lie in the only octet dead at some MIMG: that
/// pair is then reserved, so the next rewrite borrows a block there instead.
fn with_host_table_octets(mut reserved: u128, pointer_from: u32, entry: u32, rewrite: impl Fn(u128) -> Result<(Prepared, Vec<u32>), Refusal>) -> Result<Prepared, Refusal> {
    loop {
        let (prepared, octets) = rewrite(reserved)?;
        let kept = lift_table_pairs(&prepared.listing, pointer_from, entry);
        let blocked = octets.iter().any(|mask| {
            let mut dead = (32..=98u32).step_by(4).filter(|s| mask >> (s / 4) & 1 != 0).peekable();
            dead.peek().is_some() && dead.all(|s| kept & (255 << s) != 0)
        });
        // (Nothing to add: the lift says what is missing.)
        if !blocked || kept & !reserved == 0 {
            return Ok(prepared);
        }
        reserved |= kept;
    }
}

/// The SGPR pairs the lift (`aco_lift`'s host image table) keeps for the whole of `listing`: the
/// table pointer and, with interpolation, the EXEC save. None when an octet no instruction names
/// serves every MIMG, or when no pair is free (the pointer then waits in VGPR lanes).
fn lift_table_pairs(listing: &str, pointer_from: u32, entry: u32) -> u128 {
    const REGISTERS: u32 = 106;
    let named = named_sgprs(listing);
    let interpolates = listing.lines().any(|line| line.trim_start().starts_with("v_interp_"));
    let pairs = 1 + u32::from(interpolates);
    let free = |used: u128, s: u32, count: u32| s + count <= REGISTERS && used >> s & ((1 << count) - 1) == 0;
    let mut used = named | ((1 << entry.max(32)) - 1);
    if let Some(octet) = (32..REGISTERS).step_by(4).find(|&s| free(used, s, 8)) {
        used |= 255 << octet;
        if (32..REGISTERS).step_by(2).filter(|&s| free(used, s, 2)).count() as u32 >= pairs {
            return 0;
        }
    }
    let used = named | ((1 << entry) - 1);
    (pointer_from..REGISTERS).step_by(2).rev().filter(|&s| free(used, s, 2)).take(pairs as usize).fold(0, |kept, s| kept | 3 << s)
}

/// Every SGPR an operand of `listing` names (`s7`, `s[8:11]`).
fn named_sgprs(listing: &str) -> u128 {
    let mut named = 0u128;
    for operands in listing.lines().filter_map(|line| line.trim_start().split_once(char::is_whitespace)).map(|(_, operands)| operands) {
        for word in operands.split(|c: char| c.is_whitespace() || matches!(c, ',' | '|' | '-' | '(' | ')')) {
            let Some(register) = word.strip_prefix('s') else { continue };
            let range = match register.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
                Some(range) => range.split_once(':').and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?))),
                None => register.parse::<u32>().ok().map(|r| (r, r)),
            };
            if let Some((first, last)) = range {
                (first..=last.min(127)).for_each(|r| named |= 1 << r);
            }
        }
    }
    named
}

/// Returns the octets dead at each MIMG (bit `s / 4` for `s[s:s+7]`).
fn annotate_host_image_table(prepared: &mut Prepared, offsets: &[usize], header: String) -> Result<Vec<u32>, Refusal> {
    // Common rewriting preserves MIMG order. Attach the resource offset to
    // each resulting MIMG listing; ACO turns it into a scalar T# table load.
    use std::fmt::Write;
    // Recompute scalar liveness after the common rewrites: original guest
    // masks do not account for sampler shims or temporary V# registers.
    // If this analysis refuses, the existing globally unused T# path remains.
    let common = crate::decode_words(&prepared.common_words).map_err(|e| Refusal(format!("decode: {}", e.0)))?;
    let image_pcs: Vec<_> = common.iter().filter(|i| i.enc == crate::Enc::Mimg).map(|i| i.pc).collect();
    let scratch = super::scratch_sgprs_before_with_relative(&common, &image_pcs, &crate::HashSet::default(), true, false).ok();
    let octets: Vec<u32> = image_pcs.into_iter().map(|pc| {
        let free = scratch.as_ref().and_then(|m| m.get(&pc)).copied().unwrap_or(0);
        (32..=98).step_by(4).fold(0u32, |mask, s| {
            mask | (u32::from((free >> s) & 255 == 255) << (s / 4))
        })
    }).collect();
    let mut candidates = octets.iter();
    let mut listing = header;
    let mut offsets = offsets.iter();
    for line in prepared.listing.lines() {
        if line.trim_start().starts_with("image_") {
            let offset = offsets.next().ok_or_else(|| Refusal("host image listing gained a MIMG instruction".into()))?;
            let octets = candidates.next().ok_or_else(|| Refusal("host image listing gained a scratch entry".into()))?;
            writeln!(listing, "{line} host_image_scratch:{octets:#x} host_image_table:{offset}").unwrap();
        } else {
            writeln!(listing, "{line}").unwrap();
        }
    }
    if offsets.next().is_some() || candidates.next().is_some() {
        return Err(Refusal("host image listing lost a MIMG instruction".into()));
    }
    prepared.listing = listing;
    Ok(octets)
}

/// Descriptor-dependent proof results consumed by the common rewrite. Keep
/// this in one place: a cache-class hit must pass exactly the same layout,
/// provenance and format checks as a fresh preparation.
struct DescriptorUses {
    buffers: Vec<super::VsharpUse>,
    samplers: Vec<super::SamplerUse>,
    images: Vec<super::TsharpUse>,
}

fn descriptor_uses(code: &[Inst], plan: &analysis::Plan, proof: &DescriptorSnapshots<'_>, host: NativeGfx, host_images: bool) -> Result<DescriptorUses, Refusal> {
    if !plan.errors.is_empty() {
        return Err(Refusal(format!("resource analysis: {}", plan.errors.join("; "))));
    }
    let mut buffers = plain_vsharp_uses(code, plan, proof.buffers)?;
    for i in code {
        let name = i.base_name().unwrap_or("");
        if name.starts_with("s_buffer_") {
            buffers.extend(scalar_buffer_use(host, plan, code, i, proof)?);
        }
        if name.starts_with("image_bvh") && !proof.bvh_layout_proved {
            return Err(Refusal(format!("{:#x}: BVH backing layout is unproved", i.pc)));
        }
    }
    Ok(DescriptorUses {
        buffers,
        samplers: plain_sampler_uses(code, plan, proof.samplers, host, proof.same_border_palette)?,
        images: if host_images { Vec::new() } else { linear_image_uses(code, plan, proof.images, host)? },
    })
}

/// The descriptor-dependent rewrite class for ordinary guest-backed compute.
/// A successful equal class for the same exact code and launch yields the same
/// input to the common rewrite and therefore the same prepared instructions.
/// This runs the actual descriptor admission predicates, including alignment,
/// format and layout checks, without rewriting or disassembling the program.
/// It does not establish runtime memory ownership or byte ranges: the caller
/// must still validate and recompute those from the current snapshots on a hit.
/// Use exact class equality together with code identity, launch, host and
/// decoder/bridge identity. This class is exclusively for `prepare` with
/// `Descriptors::Guest`; its reserved registers are derived from the launch
/// and sample-A normalization is off. Do not share it with graphics,
/// host-patched, or host-image-table preparation modes.
pub fn descriptor_class(program: &ComputePlan<'_>, proof: &DescriptorSnapshots<'_>) -> Result<Vec<u32>, Refusal> {
    class_of(&program.code, &program.plan, program.launch.host, proof, false)
}

/// A graphics stage's code and analysis, owned, for `GraphicsClassPlan::class`: what
/// `prepare_graphics` (and the GFX12 passthrough built on it) reads of its descriptors.
#[derive(Clone, Debug)]
pub struct GraphicsClassPlan {
    code: Vec<Inst>,
    plan: analysis::Plan,
    host: NativeGfx,
}

impl GraphicsClassPlan {
    /// As `descriptor_class` for compute: two snapshots of one class give
    /// `prepare_graphics` the same descriptor uses, so the same program (the rest of its
    /// input is the code, launch and guest registers).
    pub fn class(&self, proof: &DescriptorSnapshots<'_>) -> Result<Vec<u32>, Refusal> {
        class_of(&self.code, &self.plan, self.host, proof, false)
    }

    /// The class of `prepare_graphics_host_images` (descriptor uses through a host image
    /// table): with it the table program is the same, its views aside.
    pub fn host_image_class(&self, proof: &DescriptorSnapshots<'_>) -> Result<Vec<u32>, Refusal> {
        class_of(&self.code, &self.plan, self.host, proof, true)
    }
}

fn class_of(code: &[Inst], plan: &analysis::Plan, host: NativeGfx, proof: &DescriptorSnapshots<'_>, host_images: bool) -> Result<Vec<u32>, Refusal> {
    let uses = descriptor_uses(code, plan, proof, host, host_images)?;
    let mut class = Vec::with_capacity(8 + uses.buffers.len() * 3 + uses.samplers.len() * 2 + uses.images.len() * 4);
    let count = |n: usize| u32::try_from(n).map_err(|_| Refusal("descriptor use count exceeds class encoding".into()));
    // Encode option presence and the complete per-use rewrite parameters, with
    // explicit list lengths so different use sequences cannot share a class.
    class.extend([
        u32::from(host == NativeGfx::Gfx12),
        u32::from(proof.dynamic_vsharp_formats),
        u32::from(proof.dynamic_image_formats),
        u32::from(proof.same_border_palette),
        u32::from(proof.bvh_layout_proved),
        count(uses.buffers.len())?,
    ]);
    // Exhaustive destructuring is intentional: adding a rewrite parameter
    // must force the class encoding to be reviewed at compile time.
    for super::VsharpUse { pc, guest_format, scalar_byte_stride } in uses.buffers {
        class.extend([pc, guest_format.map_or(u32::MAX, u32::from), u32::from(scalar_byte_stride)]);
    }
    class.push(count(uses.samplers.len())?);
    for super::SamplerUse { pc, host } in uses.samplers {
        class.extend([pc, u32::from(host == NativeGfx::Gfx12)]);
    }
    class.push(count(uses.images.len())?);
    for super::TsharpUse { pc, guest_format, host, guest_pitch_bpe, table } in uses.images {
        class.extend([pc, u32::from(guest_format), u32::from(host == NativeGfx::Gfx12), guest_pitch_bpe.map_or(u32::MAX, u32::from),
            table.map_or(u32::MAX, |t| u32::from(t.0)), table.map_or(u32::MAX, |t| t.1)]);
    }
    Ok(class)
}

fn prepare_common(words: &[u32], code: &[Inst], plan: &analysis::Plan, code_base: u64, rsrc1: u32,
                  wave: u8, host: NativeGfx, reserved: u128, descriptors: Descriptors<'_>, sample_a_base_ops: bool, host_images: bool) -> Result<Prepared, Refusal> {
    let granule = if wave == 32 { 8 } else { 4 };
    let mut opts = Opts {
        code_base: Some(code_base),
        float_mode: Some(((rsrc1 >> 12) & 255) as u8),
        guest_vgprs: Some((((rsrc1 & 63) + 1) * granule).min(256) as u16),
        guest_wave: Some(wave),
        ..Opts::default()
    };
    let uses = match descriptors {
        Descriptors::HostPatched => DescriptorUses { buffers: Vec::new(), samplers: Vec::new(), images: Vec::new() },
        Descriptors::Guest(proof) => {
            let uses = descriptor_uses(code, plan, &proof, host, host_images)?;
            opts.dynamic_vsharp_formats = proof.dynamic_vsharp_formats;
            opts.dynamic_image_formats = proof.dynamic_image_formats;
            opts.host_image_table = host_images;
            uses
        }
    };
    let (mut common_words, mut stats) = common_subset_with_image_uses(words, &opts, &uses.buffers, &uses.samplers, &uses.images, reserved)?;
    if sample_a_base_ops {
        stats.sample_a_base_ops = normalize_sample_a(&mut common_words)?;
    }
    let listing = listing(&common_words, code_base, wave)?;
    Ok(Prepared { common_words, listing, stats, decoder_id: listing_decoder_id()? })
}

fn normalize_sample_a(words: &mut [u32]) -> Result<u32, Refusal> {
    let mut count = 0;
    for i in crate::decode_words(words).map_err(|e| Refusal(format!("decode: {}", e.0)))? {
        if i.enc == crate::Enc::Mimg {
            let raw_op = (((i.w0 >> 18) & 0x7f) | ((i.w0 & 1) << 7)) as u16;
            if crate::mimg_base_op(raw_op) != raw_op {
                words[i.pc as usize / 4] &= !1;
                count += 1;
            }
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_compute_plan_preserves_code_and_class() {
        use crate::asm::{Asm, Src::I};
        let mut a = Asm::new();
        a.mubuf("buffer_load_format_x", 1, 0, 0, I(0), 0, false, true);
        a.end();
        let words = a.words();
        let launch = ComputeLaunch { code_base: 0x10000, rsrc1: 0x402c0000, rsrc2: 8, wave: 64, host: NativeGfx::Gfx11 };
        let borrowed = ComputePlan::new(&words, launch).unwrap();
        let owned = ComputePlan::from_owned(words.clone(), launch).unwrap();
        assert_eq!(owned.words(), words);
        let buffers = [Some(crate::conformance::raw_buffer(0x1000, 64))];
        let proof = || DescriptorSnapshots { buffers: &buffers, ..Default::default() };
        assert_eq!(descriptor_class(&borrowed, &proof()).unwrap(), descriptor_class(&owned, &proof()).unwrap());
        let a = prepare(&borrowed, Descriptors::Guest(proof())).unwrap();
        let b = prepare(&owned, Descriptors::Guest(proof())).unwrap();
        assert_eq!(a.common_words, b.common_words);
        assert_eq!(a.listing, b.listing);
    }

    /// MAIN 05:31 / MEM 06:02: the GFX12 ES missed its placed stage whenever a V# moved. Its
    /// class stays the same and so does its passthrough preparation; a format change does not.
    #[test]
    fn a_gfx12_primitive_class_ignores_buffer_addresses_but_not_formats() {
        use crate::asm::{Asm, Src::I};
        let mut a = Asm::new();
        a.mubuf("buffer_load_format_x", 1, 0, 8, I(0), 0, false, true);
        a.end();
        let words = a.words();
        // (NGG user data starts at s8: the V# in s[8:11] is launch data.)
        let launch = GraphicsLaunch { code_base: 0x10000, rsrc1: 0, rsrc2: 0x10, wave: 64, host: NativeGfx::Gfx12, stage: GraphicsStage::Primitive };
        let plan = GraphicsPlan::new(&words, launch).unwrap();
        let classes = plan.class_plan();
        let n = plan.resources().resources.len();
        let good = vec![Some(crate::conformance::raw_buffer(0x1000, 64)); n];
        let mut moved = good.clone();
        for d in moved.iter_mut().flatten() {
            d[0] = 0x5000;
            d[1] = (d[1] & !0xffff) | 0x10;
            d[2] = 128;
        }
        let g = DescriptorSnapshots { buffers: &good, ..Default::default() };
        let m = DescriptorSnapshots { buffers: &moved, ..Default::default() };
        assert_eq!(classes.class(&g).unwrap(), classes.class(&m).unwrap());
        // (The GFX12 passthrough only rewrites prepare_graphics's output, reading no descriptor:
        // what a class must fix is prepare_graphics's.)
        let first = prepare_graphics(&plan, Descriptors::Guest(g));
        let second = prepare_graphics(&plan, Descriptors::Guest(m));
        // (R2 06:04: sharing is sound only because the placed stage reads its V#s at run time:
        // the same words for both, and no base- or extent-derived literal in them.)
        let (a, b) = (first.expect("prepared"), second.expect("prepared"));
        assert_eq!((&a.common_words, &a.listing), (&b.common_words, &b.listing));
        for baked in [0x1000u32, 0x5000, 0x10, 64, 128] {
            let literal = crate::decode_words(&a.common_words).unwrap().iter().any(|i| i.lit == Some(baked));
            assert!(!literal, "{baked:#x} is baked into the placed code");
        }
        let mut reformatted = good.clone();
        for d in reformatted.iter_mut().flatten() {
            d[3] ^= 1 << 12;
        }
        let f = DescriptorSnapshots { buffers: &reformatted, ..Default::default() };
        let g = DescriptorSnapshots { buffers: &good, ..Default::default() };
        assert!(classes.class(&f).map_or(true, |c| c != classes.class(&g).unwrap()));
    }

    #[test]
    fn descriptor_class_rechecks_admission_and_reuses_dynamic_buffer_addresses() {
        use crate::asm::{Asm, Src::I};
        let mut a = Asm::new();
        a.mubuf("buffer_load_format_x", 1, 0, 0, I(0), 0, false, true);
        a.mubuf("buffer_store_dword", 1, 0, 4, I(0), 0, true, false);
        a.end();
        let words = a.words();
        let launch = ComputeLaunch { code_base: 0x10000, rsrc1: 0x402c0000, rsrc2: 0x10, wave: 64, host: NativeGfx::Gfx11 };
        let plan = ComputePlan::new(&words, launch).unwrap();
        let good = vec![Some(crate::conformance::raw_buffer(0x1000, 64)); plan.resources().resources.len()];
        let mut moved = good.clone();
        for descriptor in moved.iter_mut().flatten() {
            descriptor[0] = 0x5000;
            descriptor[1] = (descriptor[1] & !0xffff) | 0x10;
            descriptor[2] = 128;
        }
        let g = DescriptorSnapshots { buffers: &good, ..Default::default() };
        let m = DescriptorSnapshots { buffers: &moved, ..Default::default() };
        let class = descriptor_class(&plan, &g).unwrap();
        assert_eq!(class, descriptor_class(&plan, &m).unwrap());
        let first = prepare(&plan, Descriptors::Guest(g)).unwrap();
        let second = prepare(&plan, Descriptors::Guest(m)).unwrap();
        assert_eq!(first.common_words, second.common_words);
        assert_eq!(first.listing, second.listing);
        assert_ne!(class, descriptor_class(&plan, &DescriptorSnapshots { buffers: &good, dynamic_vsharp_formats: true, ..Default::default() }).unwrap());
        let mut changed = moved;
        let input = plan.resources().inst_res[&0].0;
        let valid = changed[input].unwrap();
        changed[input].as_mut().unwrap()[3] = (valid[3] & !(0x7f << 12)) | (20 << 12);
        assert_ne!(class, descriptor_class(&plan, &DescriptorSnapshots { buffers: &changed, ..Default::default() }).unwrap());
        // A 16-bit-component format on this structured typed load is admitted: only typed
        // sub-dword stores are the hang class (D4; loads by census, R2 11:40Z).
        changed[input].as_mut().unwrap()[3] = (valid[3] & !(0x7f << 12)) | (29 << 12);
        assert!(descriptor_class(&plan, &DescriptorSnapshots { buffers: &changed, ..Default::default() }).is_ok());
        changed[input] = Some(valid);
        changed[input].as_mut().unwrap()[1] |= 1 << 31;
        assert!(descriptor_class(&plan, &DescriptorSnapshots { buffers: &changed, ..Default::default() }).is_err());
        changed[input] = None;
        assert!(descriptor_class(&plan, &DescriptorSnapshots { buffers: &changed, ..Default::default() }).is_err());
    }

    #[test]
    fn retry_layout_veto_excludes_transient_shadow_and_host_tile_state() {
        let words = [0xf080_0f08, 0x0040_0514, 0xbf81_0000];
        let launch = ComputeLaunch { code_base: 0x10000, rsrc1: 0x402c00c7, rsrc2: 24, wave: 64, host: NativeGfx::Gfx12 };
        let plan = ComputePlan::new(&words, launch).unwrap();
        let slot = plan.resources().inst_res[&0].0;
        let mut images = vec![None; plan.resources().resources.len()];
        assert!(!plan.impossible_image_layout(&images));
        images[slot] = Some([0x1234, 56 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        assert!(!plan.impossible_image_layout(&images));
        images[slot].as_mut().unwrap()[3] |= 24 << 20;
        assert!(plan.impossible_image_layout(&images));
        let other = ComputePlan::new(&words, ComputeLaunch { host: NativeGfx::Gfx11, ..launch }).unwrap();
        assert!(!other.impossible_image_layout(&images));
    }

    #[test]
    fn descriptor_class_covers_sampler_layout_and_image_pitch() {
        let words = [0xf080_0f08, 0x0040_0514, 0xbf81_0000];
        let launch = ComputeLaunch { code_base: 0x10000, rsrc1: 0x402c00c7, rsrc2: 24, wave: 64, host: NativeGfx::Gfx11 };
        let program = ComputePlan::new(&words, launch).unwrap();
        let (image, sampler) = program.resources().inst_res[&0];
        let sampler = sampler.unwrap();
        let mut images = vec![None; program.resources().resources.len()];
        let mut samplers = vec![None; program.resources().resources.len()];
        let good = [0, 56 << 20, 0, 9 << 28, 0, 0, 0, 0];
        images[image] = Some(good);
        samplers[sampler] = Some([0; 4]);
        let class = |images: &[Option<[u32;8]>], samplers: &[Option<[u32;4]>]| {
            descriptor_class(&program, &DescriptorSnapshots { images, samplers, ..Default::default() })
        };
        let first = class(&images, &samplers).unwrap();
        let original = prepare(&program, Descriptors::Guest(DescriptorSnapshots { images: &images, samplers: &samplers, ..Default::default() })).unwrap();
        images[image].as_mut().unwrap()[0] = 0x55550000;
        samplers[sampler].as_mut().unwrap()[0] = 0x492;
        assert_eq!(first, class(&images, &samplers).unwrap());
        let moved = prepare(&program, Descriptors::Guest(DescriptorSnapshots { images: &images, samplers: &samplers, ..Default::default() })).unwrap();
        assert_eq!(original.common_words, moved.common_words);
        assert_eq!(original.listing, moved.listing);
        samplers[sampler].as_mut().unwrap()[2] = 1 << 28;
        assert!(class(&images, &samplers).is_err());
        samplers[sampler] = Some([0;4]);
        images[image].as_mut().unwrap()[3] |= 1 << 20;
        assert!(class(&images, &samplers).is_err());
        images[image] = Some(good);
        let gfx12 = ComputePlan::new(&words, ComputeLaunch { host: NativeGfx::Gfx12, ..launch }).unwrap();
        let gfx12_class = |images: &[Option<[u32;8]>]| descriptor_class(&gfx12, &DescriptorSnapshots { images, samplers: &samplers, ..Default::default() });
        let no_pitch = gfx12_class(&images).unwrap();
        assert_ne!(first, no_pitch);
        images[image].as_mut().unwrap()[1] |= 3 << 30;
        images[image].as_mut().unwrap()[2] = 39 | (1 << 14);
        assert_ne!(no_pitch, gfx12_class(&images).unwrap());
    }

    #[test]
    fn gfx12_scalar_offset_veto_is_code_only() {
        // s_mul_i32 s14, 3, s14 (unaligned factor), s_add, s_buffer_load_dword with register
        // offset s14, s_endpgm: GFX12 refuses it whatever the descriptors; GFX11 does not veto.
        let (add, load, end) = (0x810e_810e, [0xf424_1a84, 0xd400_0010], 0xbf81_0000);
        let unaligned = [0x936a_830e, add, load[0], load[1], end];
        let aligned = [0x936a_900e, add, load[0], load[1], end];
        let launch = ComputeLaunch { code_base: 0x1070000000, rsrc1: 0x402c01c3, rsrc2: 8, wave: 64, host: NativeGfx::Gfx12 };
        let veto = |words: &[u32], host| ComputePlan::new(words, ComputeLaunch { host, ..launch }).unwrap().gfx12_scalar_offset_veto();
        // (A register offset the shim can align, 9ed84b64: no veto. An unaligned immediate:
        // refused whatever the descriptors.)
        assert_eq!(veto(&unaligned, NativeGfx::Gfx12), None);
        let odd = [0x936a_830e, add, load[0], (load[1] & !0x1f_ffff) | 18, end];
        assert_eq!(veto(&odd, NativeGfx::Gfx12), Some(8));
        assert_eq!(veto(&odd, NativeGfx::Gfx11), None);
        assert_eq!(veto(&aligned, NativeGfx::Gfx12), None);
        assert_eq!(veto(&unaligned, NativeGfx::Gfx11), None);
    }

    #[test]
    fn descriptor_class_covers_scalar_buffer_alignment_and_stride() {
        let words = [0xf4201a80, 0xfa000000, 0xbf810000];
        let launch = ComputeLaunch { code_base: 0x1070000000, rsrc1: 0x402c01c3, rsrc2: 8, wave: 64, host: NativeGfx::Gfx12 };
        let program = ComputePlan::new(&words, launch).unwrap();
        let class = |buffer: [u32; 4]| descriptor_class(&program, &DescriptorSnapshots { buffers: &[Some(buffer)], ..Default::default() });
        let dword = class([0x76b1f3c0, 0x00100010, 1, 0x01005204]).unwrap();
        assert_eq!(dword, class([0x12345000, 0x00200020, 128, 0x01005204]).unwrap());
        let byte = class([0x76b1f3c0, 0x00010010, 112, 0x01005204]).unwrap();
        assert_ne!(dword, byte);
        assert_eq!(byte, class([0x12345000, 0x00010020, 128, 0x01005204]).unwrap());
        assert!(class([0x76b1f3c0, 0x00010010, 113, 0x01005204]).is_err());
        assert!(class([0x76b1f3c1, 0x00010010, 112, 0x01005204]).is_err());
    }

    #[test]
    fn sample_a_normalization_changes_only_the_known_extended_opcode() {
        let mut words = [0xf0940309, 0x0002040d, 0xbf810000];
        assert_eq!(normalize_sample_a(&mut words).unwrap(), 1);
        assert_eq!(words, [0xf0940308, 0x0002040d, 0xbf810000]);
        assert_eq!(normalize_sample_a(&mut words).unwrap(), 0);
    }

    #[test]
    fn gfx12_passthrough_copies_vertex_id_after_vertex_exec() {
        let guest = "  s_bfe_u32 vcc_hi, s3, 0x80008\n  s_and_b32 s0, s3, 0xff\n  s_lshl_b32 vcc_lo, vcc_hi, 12\n  s_or_b32 m0, s0, vcc_lo\n  s_nop 0\n  s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)\n  s_sub_i32 vcc_lo, 64, vcc_hi\n  s_lshr_b64 exec, -1, vcc_lo\n  exp prim v0, off, off, off done\n  s_sub_i32 vcc_lo, 64, s0\n  s_waitcnt expcnt(0)\n  s_lshr_b64 exec, -1, vcc_lo\n  v_mov_b32_e32 v1, v5\n  s_endpgm\n";
        let host = gfx12_preallocated_passthrough_listing(guest, Gfx12InstanceInput::Unused).unwrap();
        assert!(!host.contains("MSG_GS_ALLOC_REQ"));
        assert!(host.contains("s_waitcnt expcnt(0)\n  s_lshr_b64 exec, -1, vcc_lo\n  v_mov_b32_e32 v5, v3\n  v_mov_b32_e32 v1, v5"));
        assert!(gfx12_preallocated_passthrough_listing(&guest.replace("  s_waitcnt expcnt(0)", "L20:\n  s_waitcnt expcnt(0)"), Gfx12InstanceInput::Unused).is_err());
    }

    #[test]
    fn a_primitive_stage_loads_its_volume_from_the_table_through_an_untouched_pair() {
        // The guest names s0..s19 (T# s[8:15], S# s[16:19]) and has 12 user SGPRs, s8..s19;
        // s20 is written, so the pointer goes to s[22:23], user SGPR 14.
        let mut a = crate::asm::Asm::new();
        a.sop1("s_mov_b32", 20, crate::asm::Src::I(1));
        // image_sample_lz v[1:4], v[1:3], s[8:15], s[16:19] dmask:0xf dim:3D
        a.raw(&[0xf09c_0f10, 2 << 16 | 4 << 21 | 1 << 8 | 1]);
        a.end();
        let words = a.words();
        let launch = GraphicsLaunch { code_base: 0, rsrc1: 0, rsrc2: 12 << 1, wave: 64, host: NativeGfx::Gfx12, stage: GraphicsStage::Primitive };
        let program = GraphicsPlan::new(&words, launch).unwrap();
        let resources: Vec<bool> = program.resources().resources.iter().map(|r| r.kind == analysis::ResKind::Image).collect();
        let image = resources.iter().position(|&i| i).unwrap();
        let samplers: Vec<_> = resources.iter().map(|&i| (!i).then_some([0x92, 0x00ff_f000, 0x0500_0000, 0])).collect();
        let images = vec![None; resources.len()];
        let proof = || DescriptorSnapshots { samplers: &samplers, images: &images, ..Default::default() };
        let named = |r| program.code.iter().any(|i| crate::wavered::reads_sgpr(i, r) || crate::translate::may_write_sgpr(i, r));
        assert!(named(20) && !named(22) && !named(23));
        // (This body has no NGG prologue: the passthrough step refuses it, after the rewrite.)
        let refused = prepare_gfx12_single_instance_host_images(&program, proof(), &resources).err().unwrap();
        assert!(!refused.0.contains("SGPR pair") && !refused.0.contains("host image"), "{}", refused.0);
        let use_info = super::super::TsharpUse { pc: 4, guest_format: 0, host: NativeGfx::Gfx12, guest_pitch_bpe: None, table: Some((22, image as u32 * 32)) };
        let opts = Opts { guest_wave: Some(64), guest_vgprs: Some(8), ..Opts::default() };
        let samplers = plain_sampler_uses(&program.code, &program.plan, &samplers, NativeGfx::Gfx12, false).unwrap();
        let (common, stats) = common_subset_with_image_uses(&words, &opts, &[], &samplers, &[use_info], (1 << 32) - 1).unwrap();
        assert_eq!(stats.tsharp_shims, 1);
        let code = crate::decode_words(&common).unwrap();
        let load = code.iter().position(|i| i.base_name() == Some("s_load_dwordx8")).unwrap();
        assert_eq!(code[load].smem_sbase(), 22);
        assert_eq!(code[load + 1].base_name(), Some("s_waitcnt"));
        let sample = code.iter().find(|i| i.enc == crate::Enc::Mimg).unwrap();
        assert!(sample.mimg_srsrc() >= 32 && sample.mimg_dim() == 2);
        assert_eq!(sample.mimg_srsrc(), ((code[load].w0 >> 6) & 127) as u16);
    }

    /// A guest NGG program: the prologue the passthrough matches, `body`, a volume sample at
    /// v1..v3 through s[8:15] and s[16:19], and its result exported as the position.
    fn volume_primitive(body: impl Fn(&mut crate::asm::Asm)) -> Vec<u32> {
        use crate::asm::Src::{I, L, S, V};
        let mut a = crate::asm::Asm::new();
        a.sop2("s_bfe_u32", 107, S(3), L(0x80008));
        a.sop2("s_and_b32", 0, S(3), L(0xff));
        a.sop2("s_lshl_b32", 106, S(107), I(12));
        a.sop2("s_or_b32", 124, S(0), S(106));
        a.sopp("s_nop", 0);
        a.sopp("s_sendmsg", 9);
        a.sop2("s_sub_i32", 106, I(64), S(107));
        a.sop2("s_lshr_b64", 126, I(-1), S(106));
        a.raw(&[0xf800_0941, 0]);
        a.sop2("s_sub_i32", 106, I(64), S(0));
        a.sopp("s_waitcnt", 0xff0f);
        a.sop2("s_lshr_b64", 126, I(-1), S(106));
        body(&mut a);
        (1..4).for_each(|v| a.vop1("v_cvt_f32_u32", v, V(5)));
        a.raw(&[0xf09c_0f10, 2 << 16 | 4 << 21 | 1 << 8 | 1]);
        a.sopp("s_waitcnt", 0x3f70);
        a.raw(&[0xf800_08cf, 0x0403_0201]);
        a.end();
        a.words()
    }

    #[test]
    fn a_primitive_stage_using_every_low_register_keeps_the_table_pointer_in_a_high_pair() {
        let prepare = |words: &[u32]| {
            let launch = GraphicsLaunch { code_base: 0, rsrc1: 1, rsrc2: 12 << 1, wave: 64, host: NativeGfx::Gfx12, stage: GraphicsStage::Primitive };
            let program = GraphicsPlan::new(words, launch).unwrap();
            let resources: Vec<bool> = program.resources().resources.iter().map(|r| r.kind == analysis::ResKind::Image).collect();
            let samplers: Vec<_> = resources.iter().map(|&i| (!i).then_some([0, 0x00ff_f000, 0x0500_0000, 0])).collect();
            let images = vec![None; resources.len()];
            prepare_gfx12_single_instance_host_images(&program, DescriptorSnapshots { samplers: &samplers, images: &images, ..Default::default() }, &resources)
        };
        let clobber = |to: u16| volume_primitive(|a| (20..to).for_each(|r| a.sop1("s_mov_b32", r, crate::asm::Src::I(1))));
        // Room in user data: the pointer stays where the draw puts it.
        let p = prepare(&clobber(22)).unwrap_or_else(|e| panic!("{}", e.0));
        assert_eq!((p.table_user_sgpr, p.host_user_sgprs), (14, 16));
        assert!(p.prepared.listing.contains("s[22:23]") && !p.prepared.listing.contains("s_mov_b64 s[22:23]") && !p.prepared.listing.contains(", s[20:21]"), "{}", p.prepared.listing);
        // None: s[20:21] holds it at entry, copied before the program's own first write there.
        let p = prepare(&clobber(42)).unwrap_or_else(|e| panic!("{}", e.0));
        assert_eq!((p.table_user_sgpr, p.host_user_sgprs), (12, 14));
        let listing = &p.prepared.listing;
        let copy = listing.find("s_mov_b64 s[42:43], s[20:21]").expect(listing);
        assert_eq!(listing[..copy].trim(), "", "the copy comes first: {listing}");
        assert!(listing.contains("s_load_dwordx8") || listing.contains("s_load_b256"));
        assert!(listing.lines().any(|l| l.contains("s_load") && l.contains("s[42:43]")), "{listing}");
        // All four words of a scalar buffer descriptor count: s[42:43] is not free here.
        let descriptor = volume_primitive(|a| {
            (20..42).for_each(|r| a.sop1("s_mov_b32", r, crate::asm::Src::I(1)));
            a.raw(&[0xf420_0000 | 20 << 6 | 40 >> 1, 0xfa00_0000]); // s_buffer_load_dword s20, s[40:43], 0
        });
        let code = crate::decode_program(&descriptor).unwrap();
        assert!(code.iter().any(|i| i.base_name() == Some("s_buffer_load_dword") && i.smem_sbase() == 40));
        assert_eq!(table_pointer_pairs(&code, 12).unwrap_or_else(|e| panic!("{}", e.0)), (12, 44));
        let plain = crate::decode_program(&clobber(42)).unwrap();
        assert_eq!(table_pointer_pairs(&plain, 12).unwrap_or_else(|e| panic!("{}", e.0)), (12, 42));
        // The guest reads the pair before it writes it, on one path or on all: refused.
        use crate::asm::Src::{I, S};
        let read_first = volume_primitive(|a| {
            a.vop1("v_mov_b32", 9, S(21));
            (20..42).for_each(|r| a.sop1("s_mov_b32", r, I(1)));
        });
        let one_path = volume_primitive(|a| {
            a.sopp("s_cbranch_scc0", 1);
            a.sop1("s_mov_b32", 20, I(1));
            a.vop1("v_mov_b32", 9, S(20));
            (20..42).for_each(|r| a.sop1("s_mov_b32", r, I(1)));
        });
        // (The last guest word, s19, as a 32-bit operand says nothing about s20.)
        let last_word = volume_primitive(|a| {
            a.vop1("v_mov_b32", 9, S(19));
            (20..42).for_each(|r| a.sop1("s_mov_b32", r, I(1)));
        });
        assert_eq!(prepare(&last_word).unwrap_or_else(|e| panic!("{}", e.0)).table_user_sgpr, 12);
        // (The next pair, which it writes first, serves instead.)
        for words in [&read_first, &one_path] {
            assert_eq!(prepare(words).unwrap_or_else(|e| panic!("{}", e.0)).table_user_sgpr, 14);
        }
        let all_read = volume_primitive(|a| {
            (20..42).for_each(|r| a.vop1("v_mov_b32", 9, S(r)));
            (20..42).for_each(|r| a.sop1("s_mov_b32", r, I(1)));
        });
        assert!(prepare(&all_read).err().unwrap().0.contains("may read every"));
        // Written on both paths before the read, by a pair-wide operation: admitted.
        let both = volume_primitive(|a| {
            a.sopp("s_cbranch_scc0", 1);
            a.sopp("s_nop", 0);
            a.sop2("s_and_b64", 20, I(1), I(1));
            a.vop1("v_mov_b32", 9, S(20));
            (22..42).for_each(|r| a.sop1("s_mov_b32", r, I(1)));
        });
        assert_eq!(prepare(&both).unwrap_or_else(|e| panic!("{}", e.0)).table_user_sgpr, 12);
        // Every pair named: refused, never shared.
        assert!(prepare(&clobber(106)).err().unwrap().0.contains("SGPR pair"));
    }

    #[test]
    fn a_whole_image_read_defines_its_registers_for_the_passthrough() {
        // image_sample_lz v[1:n], v[5:7] by dmask, then exp pos0 v1..v4.
        let body = |w0: u32, w1: u32| crate::decode_words(&[w0, w1, 0xf800_08cf, 0x0403_0201, 0xbf81_0000]).unwrap();
        let prove = |w0, w1| prove_gfx12_passthrough_body(&body(w0, w1), Gfx12InstanceInput::Zero);
        let address = 2 << 16 | 4 << 21 | 1 << 8 | 5;
        // (v6 and v7 are read as coordinates: define them by a 2D read's v5 alone instead.)
        let one = 0xf000_0000 | 1 << 8; // image_load dim:1D v5, dmask x
        assert!(prove(one | 0xe << 8, address & !(31 << 21)).is_ok());
        // Three components leave v4; D16 packs; TFE adds a status dword.
        assert!(prove(one | 0x6 << 8, address & !(31 << 21)).is_err());
        assert!(prove(one | 0xe << 8, address & !(31 << 21) | 1 << 31).is_err());
        assert!(prove(one | 0xe << 8 | 1 << 16, address & !(31 << 21)).is_err());
    }

    #[test]
    fn gfx12_single_instance_initializes_v8_only_for_zero_instance_proof() {
        use crate::asm::{Asm, Mods, Src::{I, V}};
        let mut a = Asm::new();
        // Actual captured ES computes an instance-indexed buffer address in
        // v4 via a promoted full-width VOP3 add, then reads that address.
        a.vop3("v_add_u32", 4, &[I(0), V(8)], Mods::default());
        a.vop1("v_mov_b32", 9, V(4));
        a.end();
        let code = crate::decode_words(&a.words()).unwrap();
        assert!(prove_gfx12_passthrough_body(&code, Gfx12InstanceInput::Unused).is_err());
        assert!(prove_gfx12_passthrough_body(&code, Gfx12InstanceInput::Zero).is_ok());
        let listing = GFX12_PASSTHROUGH_PROLOGUE.join("\n") + "\n  v_mov_b32_e32 v9, v8\n  s_endpgm\n";
        let host = gfx12_preallocated_passthrough_listing(&listing, Gfx12InstanceInput::Zero).unwrap();
        assert!(host.contains("s_lshr_b64 exec, -1, vcc_lo\n  v_mov_b32_e32 v5, v3\n  v_mov_b32_e32 v8, 0\n  v_mov_b32_e32 v9, v8"));
        let launch = GraphicsLaunch { code_base: 0, rsrc1: 0, rsrc2: 4, wave: 64, host: NativeGfx::Gfx12, stage: GraphicsStage::Primitive };
        let words = a.words();
        let program = GraphicsPlan::new(&words, launch).unwrap();
        assert!(prepare_gfx12_preallocated_single_instance(&program, Descriptors::HostPatched, 2, 0, None, &[]).err().unwrap().0.contains("one instance at zero"));
        assert!(prepare_gfx12_preallocated_single_instance(&program, Descriptors::HostPatched, 1, 1, None, &[]).err().unwrap().0.contains("one instance at zero"));
        assert!(prepare_gfx12_preallocated_single_instance(&program, Descriptors::HostPatched, 1, 0, Some(1), &[0, 3]).err().unwrap().0.contains("user slot is unproved"));
        assert!(prepare_gfx12_preallocated_single_instance(&program, Descriptors::HostPatched, 1, 0, Some(2), &[0, 0]).err().unwrap().0.contains("user slot is unproved"));
    }

    #[test]
    fn gfx12_hardware_instance_requires_zero_host_start_and_correct_guest_slot() {
        let listing = GFX12_PASSTHROUGH_PROLOGUE.join("\n") + "\n  v_mov_b32_e32 v9, v8\n  s_endpgm\n";
        let host = gfx12_preallocated_passthrough_listing(&listing, Gfx12InstanceInput::Hardware).unwrap();
        assert!(host.contains("s_lshr_b64 exec, -1, vcc_lo\n  v_mov_b32_e32 v5, v3\n  v_mov_b32_e32 v8, v4\n  v_mov_b32_e32 v9, v8"));
        let mut a = crate::asm::Asm::new();
        a.vop1("v_mov_b32", 9, crate::asm::Src::V(8));
        a.end();
        let words = a.words();
        let launch = GraphicsLaunch { code_base: 0, rsrc1: 0, rsrc2: 4, wave: 64, host: NativeGfx::Gfx12, stage: GraphicsStage::Primitive };
        let program = GraphicsPlan::new(&words, launch).unwrap();
        let check = |proof| prepare_gfx12_preallocated_instanced(&program, Descriptors::HostPatched, proof).err().unwrap().0;
        let good = Gfx12InstanceProof { instance_count: 4, first_instance: 3, start_instance_slot: Some(1), user_data: &[0, 3], host_instance_count: 4, host_first_instance: 0, host_es_vgpr_comp_cnt: 1 };
        // The valid instance proof reaches the deliberately absent NGG
        // prologue, whereas the following reject before preparation.
        assert!(check(good).contains("prologue"));
        assert!(check(Gfx12InstanceProof { host_first_instance: 3, ..good }).contains("packet or VGPR"));
        assert!(check(Gfx12InstanceProof { host_instance_count: 2, ..good }).contains("packet or VGPR"));
        assert!(check(Gfx12InstanceProof { host_es_vgpr_comp_cnt: 0, ..good }).contains("packet or VGPR"));
        assert!(check(Gfx12InstanceProof { start_instance_slot: None, ..good }).contains("user slot"));
        assert!(check(Gfx12InstanceProof { user_data: &[0, 0], ..good }).contains("user slot"));
    }

    #[test]
    fn gfx12_passthrough_full_vop2_add_defines_entry_register() {
        use crate::asm::{Asm, Src::{I, V}};
        let check = |a: Asm| prove_gfx12_passthrough_body(&crate::decode_words(&a.words()).unwrap(), Gfx12InstanceInput::Unused);
        // The fullscreen strip computes an integer coordinate in v4 using
        // the already-proved v2, then converts that coordinate for export.
        let mut good = Asm::new();
        good.vop2("v_lshlrev_b32", 2, I(1), 5);
        good.vop2("v_add_u32", 4, I(1), 2);
        good.vop1("v_cvt_f32_i32", 3, V(4));
        good.end();
        assert!(check(good).is_ok());

        let mut bad = Asm::new();
        bad.vop2("v_add_u32", 4, I(1), 2);
        bad.vop1("v_cvt_f32_i32", 3, V(4));
        bad.end();
        assert!(check(bad).unwrap_err().0.contains("entry v2"));
    }

    #[test]
    fn gfx12_passthrough_refuses_unproved_body_inputs() {
        use crate::asm::{Asm, Src::{Code, I, V}};
        let check = |a: Asm| prove_gfx12_passthrough_body(&crate::decode_words(&a.words()).unwrap(), Gfx12InstanceInput::Unused);
        let mut read = Asm::new();
        read.vop1("v_mov_b32", 9, V(1));
        read.end();
        assert!(check(read).unwrap_err().0.contains("entry v1"));
        let mut read_m0 = Asm::new();
        read_m0.vop1("v_mov_b32", 9, Code(crate::OP_M0));
        read_m0.end();
        assert!(check(read_m0).unwrap_err().0.contains("allocation M0"));
        let mut defined = Asm::new();
        defined.vop1("v_mov_b32", 1, V(5));
        defined.vop1("v_mov_b32", 9, V(1));
        defined.sop1("s_mov_b32", crate::OP_M0, I(0));
        defined.vop1("v_mov_b32", 9, Code(crate::OP_M0));
        defined.end();
        assert!(check(defined).is_ok());
        let mut branch = Asm::new();
        branch.sopp("s_branch", 0);
        branch.end();
        let error = check(branch).unwrap_err().0;
        assert!(error.contains("0x0: unproved control flow"), "{error}");
        assert!(error.ends_with("s_branch"), "{error}");
    }

    #[test]
    fn gfx12_passthrough_only_reconverges_from_an_intact_vertex_mask() {
        use crate::{OP_EXEC_LO, asm::{Asm, Src::{Code, I, S, V}}};
        let check = |clobber: bool, restore: bool, read_partial: bool| {
            let mut a = Asm::new();
            a.sop1("s_mov_b64", 48, Code(OP_EXEC_LO));
            a.vopc("v_cmpx_eq_u32", I(0), 5);
            a.sopp("s_cbranch_execz", 1);
            a.vop1("v_mov_b32", 1, V(5));
            a.sop2("s_andn2_b64", OP_EXEC_LO, S(48), Code(OP_EXEC_LO));
            a.sopp("s_cbranch_execz", 1);
            a.vop1("v_mov_b32", 2, V(5));
            if clobber {
                a.sop1("s_mov_b32", 49, I(0));
            }
            if restore {
                a.sop1("s_mov_b64", OP_EXEC_LO, S(48));
            }
            if read_partial {
                a.vop1("v_mov_b32", 9, V(1));
            }
            a.end();
            prove_gfx12_passthrough_body(&crate::decode_words(&a.words()).unwrap(), Gfx12InstanceInput::Unused)
        };
        check(false, true, false).unwrap();
        assert!(check(true, true, false).is_err());
        assert!(check(false, false, false).is_err());
        assert!(check(false, true, true).unwrap_err().0.contains("entry v1"));
    }

    #[test]
    fn gfx12_passthrough_follows_saved_exec_through_vcc_until_overwritten() {
        use crate::{OP_EXEC_LO, OP_VCC_LO, asm::{Asm, Src::{Code, I, S}}};
        for clobber in [false, true] {
            let mut a = Asm::new();
            a.sop1("s_mov_b64", 44, Code(OP_EXEC_LO));
            a.vopc("v_cmpx_eq_u32", I(0), 5);
            a.sop1("s_mov_b64", OP_VCC_LO, S(44));
            if clobber {
                a.sop1("s_mov_b32", OP_VCC_LO, I(0));
            }
            a.sop1("s_mov_b64", OP_EXEC_LO, Code(OP_VCC_LO));
            a.sop1("s_mov_b64", 52, Code(OP_VCC_LO));
            a.vopc("v_cmpx_eq_u32", I(0), 5);
            a.sop1("s_mov_b64", OP_EXEC_LO, S(52));
            a.end();
            let body = crate::decode_words(&a.words()).unwrap();
            assert_eq!(prove_gfx12_passthrough_body(&body, Gfx12InstanceInput::Unused).is_ok(), !clobber);
        }
    }

    #[test]
    fn gfx12_vertex_export_reads_only_enabled_uncompressed_sources() {
        use crate::asm::{Asm, Src::{I, V}};
        let check = |mask: u32, source| {
            let mut a = Asm::new();
            a.vop3("v_mul_lo_u32", 3, &[I(3), V(5)], Default::default());
            a.raw(&[0xf800_0200 | mask, source]); // exp param0
            a.end();
            prove_gfx12_passthrough_body(&crate::decode_words(&a.words()).unwrap(), Gfx12InstanceInput::Unused)
        };
        check(1, 3).unwrap();
        assert!(check(3, 3).unwrap_err().0.contains("entry v0"));
        assert!(check(1, 4).unwrap_err().0.contains("entry v4"));
    }

    #[test]
    fn gfx12_vertex_global_load_defines_only_its_tuple() {
        use crate::asm::{Asm, Src::V};
        for v in [0, 1, 2, 3] {
            let mut a = Asm::new();
            a.raw(&[0xdc3c_8000, 0x0022_0005]); // global_load_dwordx3 v[0:2], v5, s[34:35]
            a.vop1("v_mov_b32", 9, V(v));
            a.end();
            let code = crate::decode_words(&a.words()).unwrap();
            assert_eq!(prove_gfx12_passthrough_body(&code, Gfx12InstanceInput::Unused).is_ok(), v < 3);
        }
    }

    #[test]
    fn gfx12_vertex_u32_to_f32_e64_defines_one_dword_in_active_lanes() {
        use crate::{OP_EXEC_LO, asm::{Asm, Src::{Code, S, V}}};
        let check = |read, after| {
            let mut a = Asm::new();
            a.sop1("s_and_saveexec_b64", 12, S(16));
            // The common rewrite expands a WORD_0 conversion to this VOP3.
            a.raw(&[0xd586_0003, 0x0000_0105]); // v_cvt_f32_u32_e64 v3, v5
            if after {
                a.sop1("s_mov_b64", OP_EXEC_LO, S(12));
            }
            a.vop1("v_mov_b32", 9, V(read));
            if !after {
                a.sop1("s_mov_b64", OP_EXEC_LO, S(12));
            }
            a.end();
            prove_gfx12_passthrough_body(&crate::decode_words(&a.words()).unwrap(), Gfx12InstanceInput::Unused)
        };
        check(3, false).unwrap();
        assert!(check(4, false).is_err());
        assert!(check(3, true).is_err());
    }

    #[test]
    fn gfx12_vertex_complementary_writes_cover_both_masks_only() {
        use crate::{OP_EXEC_LO, asm::{Asm, Src::{Code, I, S, V}}};
        let check = |branch, dst, narrow: bool| {
            let mut a = Asm::new();
            a.sop1("s_mov_b64", 12, Code(OP_EXEC_LO));
            a.vopc("v_cmpx_lg_u32", I(4), 5);
            a.vop1("v_mov_b32", 4, V(5));
            a.sop2("s_andn2_b64", OP_EXEC_LO, S(12), Code(OP_EXEC_LO));
            a.sopp(branch, if narrow { 2 } else { 1 });
            if narrow {
                a.vopc("v_cmpx_eq_u32", I(1), 5);
            }
            a.vop1("v_mov_b32", dst, V(5));
            a.sop1("s_mov_b64", OP_EXEC_LO, S(12));
            a.vop1("v_mov_b32", 9, V(4));
            a.end();
            prove_gfx12_passthrough_body(&crate::decode_words(&a.words()).unwrap(), Gfx12InstanceInput::Unused)
        };
        check("s_cbranch_execz", 4, false).unwrap();
        assert!(check("s_cbranch_execz", 3, false).is_err());
        assert!(check("s_cbranch_scc0", 4, false).is_err());
        assert!(check("s_cbranch_execnz", 4, false).is_err());
        assert!(check("s_cbranch_execz", 4, true).is_err());
    }

    #[test]
    fn gfx12_nested_and_saveexec_needs_both_intact_masks() {
        use crate::{OP_EXEC_LO, OP_VCC_LO, asm::{Asm, Src::{Code, I, S, V}}};
        let check = |clobber: Option<u16>, restore: bool, read_inner: bool| {
            let mut a = Asm::new();
            a.sop1("s_and_saveexec_b64", 48, S(28));
            a.sopp("s_cbranch_execz", 4 + u16::from(clobber.is_some()));
            a.sop1("s_and_saveexec_b64", OP_VCC_LO, Code(OP_VCC_LO));
            a.sopp("s_cbranch_execz", 1);
            a.vop1("v_mov_b32", 1, V(5));
            if let Some(r) = clobber {
                a.sop1("s_mov_b32", r, I(0));
            }
            a.sop1("s_mov_b64", OP_EXEC_LO, Code(OP_VCC_LO));
            a.sop2("s_andn2_b64", OP_EXEC_LO, S(48), Code(OP_EXEC_LO));
            a.sop2("s_and_b64", OP_EXEC_LO, S(28), Code(OP_EXEC_LO));
            if restore {
                a.sop1("s_mov_b64", OP_EXEC_LO, S(48));
            }
            if read_inner {
                a.vop1("v_mov_b32", 9, V(1));
            }
            a.end();
            prove_gfx12_passthrough_body(&crate::decode_words(&a.words()).unwrap(), Gfx12InstanceInput::Unused)
        };
        check(None, true, false).unwrap();
        for r in [48, 49, OP_VCC_LO, OP_VCC_LO + 1] {
            assert!(check(Some(r), true, false).is_err());
        }
        assert!(check(None, false, false).is_err());
        assert!(check(None, true, true).unwrap_err().0.contains("entry v1"));
    }

    #[test]
    fn gfx12_passthrough_checks_both_predecessors_and_forbids_loops() {
        use crate::asm::{Asm, Src::V};
        let prove = |a: Asm| prove_gfx12_passthrough_body(&crate::decode_words(&a.words()).unwrap(), Gfx12InstanceInput::Unused);
        for other in [1, 2] {
            let mut a = Asm::new();
            a.sopp("s_cbranch_scc0", 2);
            a.vop1("v_mov_b32", 1, V(5));
            a.sopp("s_branch", 1);
            a.vop1("v_mov_b32", other, V(5));
            a.vop1("v_mov_b32", 9, V(1));
            a.end();
            assert_eq!(prove(a).is_ok(), other == 1);
        }
        let mut a = Asm::new();
        a.vop1("v_mov_b32", 1, V(5));
        a.sopp("s_branch", (-2i16) as u16);
        a.end();
        assert!(prove(a).is_err());
    }

    #[test]
    fn packed_xy_adapter_preserves_header_and_original_control_flow() {
        let listing = "native_ps_image_table 2, 1\nL0:\n  v_mov_b32_e32 v6, v2\n  s_branch L0\n";
        let adapted = gfx12_packed_xy_listing(listing).unwrap();
        assert_eq!(adapted, concat!("native_ps_image_table 2, 1\n",
            "  v_lshrrev_b32_e32 v3, 16, v2\n", "  v_and_b32_e32 v2, 0xffff, v2\n",
            "  v_cvt_f32_u32_e32 v2, v2\n", "  v_cvt_f32_u32_e32 v3, v3\n",
            "  v_add_f32_e32 v2, 0.5, v2\n", "  v_add_f32_e32 v3, 0.5, v3\n",
            "L0:\n  v_mov_b32_e32 v6, v2\n  s_branch L0\n"));
        assert!(gfx12_packed_xy_listing("native_ps_image_table 4, 1\n  s_endpgm\n").is_err());
        assert!(gfx12_packed_xy_listing("  s_endpgm\n").is_err());
    }

    #[test]
    fn packed_xy_requires_exact_calibrated_pixel_entry() {
        let words = [0xbf810000];
        let launch = GraphicsLaunch { code_base: 0, rsrc1: 0, rsrc2: 4, wave: 64, host: NativeGfx::Gfx12, stage: GraphicsStage::Pixel };
        let inputs = Gfx12PackedXyInputs { guest_enable: 0x302, guest_addr: 0x302, host_enable: 0x8002, host_addr: 0x8002 };
        let check = |launch, system, inputs| {
            let program = GraphicsPlan::new(&words, launch).unwrap();
            prepare_gfx12_packed_xy_host_images(&program, DescriptorSnapshots::default(), HostImageTableProof { resources: &[], writable_resources: &[], ps_system_sgprs: system }, inputs).err().unwrap().0
        };
        assert!(check(launch, 1, inputs).contains("no image uses"));
        assert!(check(GraphicsLaunch { wave: 32, ..launch }, 1, inputs).contains("pixel entry is unproved"));
        assert!(check(GraphicsLaunch { rsrc2: 8, ..launch }, 1, inputs).contains("pixel entry is unproved"));
        assert!(check(launch, 2, inputs).contains("pixel entry is unproved"));
        assert!(check(launch, 1, Gfx12PackedXyInputs { host_addr: 0x302, ..inputs }).contains("pixel entry is unproved"));
    }

    #[test]
    fn graphics_resource_plan_uses_merged_user_base() {
        // buffer_load_dword v1, v0, s[8:11], 0 idxen; s_endpgm.
        let opcode = crate::asm::opcode(crate::tables::MUBUF, "buffer_load_dword") as u32;
        let words = [(0x38 << 26) | (opcode << 18) | (1 << 13), 1 << 8 | 2 << 16 | 0x80 << 24, 0xbf810000];
        let launch = GraphicsLaunch { code_base: 0x10_7000_0000, rsrc1: 0x402c01c3, rsrc2: 8, wave: 64, host: NativeGfx::Gfx11, stage: GraphicsStage::Primitive };
        let program = GraphicsPlan::new(&words, launch).unwrap();
        assert_eq!(program.user_sgprs(), 4);
        assert_eq!(program.resources().resources.len(), 1);
        assert!(prepare_graphics(&program, Descriptors::Guest(DescriptorSnapshots::default())).is_err());
        assert!(GraphicsPlan::new(&words, GraphicsLaunch { rsrc2: 9, ..launch }).is_err());
        assert!(GraphicsPlan::new(&words, GraphicsLaunch { rsrc2: 8 | (1 << 28), ..launch }).is_err());
    }

    #[test]
    fn compute_host_table_shifts_only_actual_hardware_system_inputs() {
        let opcode = crate::asm::opcode(crate::tables::MIMG, "image_store") as u32;
        let words = [(0x3c << 26) | (opcode << 18) | (1 << 8) | (1 << 3), 4 << 8, 0xbf810000];
        let launch = ComputeLaunch { code_base: 0x10_7000_0000, rsrc1: 0x402c01c3, rsrc2: 16 | (3 << 7) | (1 << 10), wave: 64, host: NativeGfx::Gfx11 };
        let prepare = |host, writable: &[bool]| {
            let program = ComputePlan::new(&words, ComputeLaunch { host, ..launch }).unwrap();
            prepare_compute_host_images(&program, DescriptorSnapshots::default(), ComputeHostImageTableProof { resources: &[true], writable_resources: writable })
        };
        assert!(prepare(NativeGfx::Gfx11, &[false]).is_err());
        let gfx11 = prepare(NativeGfx::Gfx11, &[true]).unwrap();
        assert_eq!((gfx11.table_user_sgpr, gfx11.host_rsrc2, gfx11.table_slots), (8, (launch.rsrc2 & !0x3e) | 20, 1));
        assert!(gfx11.prepared.listing.starts_with("native_cs_image_table 8, 3\n"));
        assert!(gfx11.prepared.listing.contains("host_image_table:0"));
        let gfx12 = prepare(NativeGfx::Gfx12, &[true]).unwrap();
        assert!(gfx12.prepared.listing.starts_with("native_cs_image_table 8, 1\n"));
        let program = ComputePlan::new(&words, ComputeLaunch { rsrc2: 30, ..launch }).unwrap();
        assert!(prepare_compute_host_images(&program, DescriptorSnapshots::default(), ComputeHostImageTableProof { resources: &[true], writable_resources: &[true] }).is_err());
    }

    #[test]
    fn host_image_table_requires_static_read_view_and_system_inputs() {
        // image_load v[4:7], v[0:1], s[0:7] dmask:0xf; s_endpgm.
        let opcode = crate::asm::opcode(crate::tables::MIMG, "image_load") as u32;
        let words = [(0x3c << 26) | (opcode << 18) | (0xf << 8) | (1 << 3), 4 << 8, 0xbf810000];
        let launch = GraphicsLaunch { code_base: 0x10_7000_0000, rsrc1: 0x402c01c3, rsrc2: 16, wave: 64, host: NativeGfx::Gfx11, stage: GraphicsStage::Pixel };
        let program = GraphicsPlan::new(&words, launch).unwrap();
        let prepare_table = |resources: &[bool], ps_system_sgprs| {
            prepare_graphics_host_images(&program, DescriptorSnapshots::default(), HostImageTableProof { resources, writable_resources: &[], ps_system_sgprs })
        };
        assert!(prepare_table(&[false], 1).is_err());
        assert!(prepare_table(&[true], 0).is_err());
        let prepared = prepare_table(&[true], 1).unwrap();
        assert_eq!((prepared.table_user_sgpr, prepared.host_user_sgprs, prepared.table_slots), (8, 10, 1));
        assert!(prepared.prepared.listing.starts_with("native_ps_image_table 8, 1\n"));
        assert!(prepared.prepared.listing.contains("host_image_table:0"));
        assert!(prepare_graphics(&program, Descriptors::Guest(DescriptorSnapshots::default())).is_err());
    }

    #[test]
    fn host_image_table_scratch_excludes_values_live_at_each_image() {
        let opcode = crate::asm::opcode(crate::tables::MIMG, "image_load") as u32;
        let image = [(0x3c << 26) | (opcode << 18) | (0xf << 8) | (1 << 3), 4 << 8];
        let mut init = crate::asm::Asm::new();
        init.sop1("s_mov_b32", 40, crate::asm::Src::I(1));
        let mut read = crate::asm::Asm::new();
        read.sop1("s_mov_b32", 10, crate::asm::Src::S(40));
        let words = [&init.words(), image.as_slice(), &read.words(), image.as_slice(), &[0xbf810000]].concat();
        let launch = GraphicsLaunch { code_base: 0x10_7000_0000, rsrc1: 0x402c01c3, rsrc2: 16, wave: 64, host: NativeGfx::Gfx11, stage: GraphicsStage::Pixel };
        let program = GraphicsPlan::new(&words, launch).unwrap();
        let prepared = prepare_graphics_host_images(&program, DescriptorSnapshots::default(), HostImageTableProof { resources: &[true], writable_resources: &[], ps_system_sgprs: 1 }).unwrap();
        let masks: Vec<_> = prepared.prepared.listing.split_whitespace().filter_map(|word| word.strip_prefix("host_image_scratch:0x")).map(|word| u32::from_str_radix(word,16).unwrap()).collect();
        assert_eq!(masks.len(), 2);
        assert_eq!(masks[0] & (1 << 10), 0);
        assert_ne!(masks[1] & (1 << 10), 0);
    }

    /// DeS CS 0x30892b200: "host image table has no dead scalar descriptor octet".
    #[test]
    fn host_image_table_borrows_when_the_lifts_pointer_takes_the_only_dead_octet() {
        use crate::asm::{Asm, Src::{I, S}};
        // image_load v[4:7], v[0:1], s[0:7]. At it s32..s97 and s100..s105 hold values, but for
        // the pair s[40:41] no instruction names and s[42:47], dead there: one octet, s[40:47],
        // and the lift's pointer goes to s[40:41].
        let opcode = crate::asm::opcode(crate::tables::MIMG, "image_load") as u32;
        let named = |r: &u16| !matches!(r, 40 | 41);
        let mut a = Asm::new();
        (8..106u16).filter(named).for_each(|r| a.sop1("s_mov_b32", r, I(1)));
        a.raw(&[(0x3c << 26) | (opcode << 18) | (0xf << 8) | (1 << 3), 4 << 8]);
        (8..106u16).filter(|r| !(40..48).contains(r)).for_each(|r| a.vop1("v_mov_b32", 9, S(r)));
        a.end();
        let words = a.words();
        let launch = ComputeLaunch { code_base: 0x10_7000_0000, rsrc1: 0x402c01c3, rsrc2: 8 << 1, wave: 64, host: NativeGfx::Gfx12 };
        let program = ComputePlan::new(&words, launch).unwrap();
        let prepared = prepare_compute_host_images(&program, DescriptorSnapshots::default(), ComputeHostImageTableProof { resources: &[true], writable_resources: &[false] }).unwrap().prepared;
        let kept = lift_table_pairs(&prepared.listing, 10, 10);
        assert_eq!(kept, 3 << 40, "the pair stays the lift's");
        let mask = prepared.listing.split_whitespace().find_map(|word| word.strip_prefix("host_image_scratch:0x")).map(|word| u32::from_str_radix(word, 16).unwrap()).unwrap();
        assert!((32..=98u32).step_by(4).any(|s| mask >> (s / 4) & 1 != 0 && kept & (255 << s) == 0), "a dead octet clear of the pointer, not {mask:#x}");
        assert!(prepared.listing.contains("v_writelane_b32") && prepared.listing.contains("v_readlane_b32"));
    }

    #[test]
    fn the_registers_a_listing_names() {
        assert_eq!(named_sgprs("L0:\n  s_mov_b64 s[4:5], s[8:9]\n  v_mul_f32_e64 v1, -|s12|, v13\n  s_add_u32 s0, s1, 0x20\n"), 0b1_0011_0011_0011);
    }

    #[test]
    fn host_image_table_requires_writable_view_for_a_store() {
        let load = crate::asm::opcode(crate::tables::MIMG, "image_load") as u32;
        let store = crate::asm::opcode(crate::tables::MIMG, "image_store") as u32;
        let words = [(0x3c << 26) | (load << 18) | (0xf << 8) | (1 << 3), 4 << 8,
                     (0x3c << 26) | (store << 18) | (0xf << 8) | (1 << 3), 4 << 8, 0xbf810000];
        let launch = GraphicsLaunch { code_base: 0x10_7000_0000, rsrc1: 0x402c01c3, rsrc2: 16, wave: 64, host: NativeGfx::Gfx11, stage: GraphicsStage::Pixel };
        let program = GraphicsPlan::new(&words, launch).unwrap();
        assert_eq!(program.resources().resources.len(), 1);
        assert!(program.resources().resources[0].written);
        assert!(program.pixel_writes_memory());
        let prepare_table = |writable_resources: &[bool]| {
            prepare_graphics_host_images(&program, DescriptorSnapshots::default(), HostImageTableProof { resources: &[true], writable_resources, ps_system_sgprs: 1 })
        };
        assert!(prepare_table(&[]).is_err());
        assert!(prepare_table(&[false]).is_err());
        let p = prepare_table(&[true]).unwrap();
        assert_eq!(p.table_slots, 1);
        assert_eq!(p.prepared.listing.matches("host_image_table:0").count(), 2);
        assert!(p.prepared.listing.lines().any(|line| line.contains("image_store") && line.ends_with("host_image_table:0")));
    }

    #[test]
    fn host_image_table_extended_sampling_is_explicit() {
        // Extended image sample with an ordinary static image/sampler pair.
        let words = [0xf0940f09, (4 << 8) | (2 << 21), 0xbf810000];
        let launch = GraphicsLaunch { code_base: 0x10_7000_0000, rsrc1: 0x402c01c3, rsrc2: 24, wave: 64, host: NativeGfx::Gfx11, stage: GraphicsStage::Pixel };
        let program = GraphicsPlan::new(&words, launch).unwrap();
        let samplers = [None, Some([0x08007492, 0x00fff000, 0x0af00000, 0x40000000])];
        let snapshots = || DescriptorSnapshots { samplers: &samplers, same_border_palette: true, ..DescriptorSnapshots::default() };
        let proof = || HostImageTableProof { resources: &[true, false], writable_resources: &[], ps_system_sgprs: 1 };
        assert!(prepare_graphics_host_images(&program, snapshots(), proof()).is_err());
        let result = prepare_graphics_host_images_vulkan_compatible(&program, snapshots(), proof()).unwrap();
        assert_eq!(result.prepared.stats.sample_a_base_ops, 1);
        assert!(result.prepared.listing.contains("host_image_table:0"));
    }

    #[test]
    fn scalar_buffer_gfx12_copies_descriptor() {
        // s_buffer_load_dword vcc_lo, s[0:3], 0; s_endpgm.
        let words = [0xf4201a80, 0xfa000000, 0xbf810000];
        let launch = ComputeLaunch { code_base: 0x10_7000_0000, rsrc1: 0x402c01c3, rsrc2: 8, wave: 64, host: NativeGfx::Gfx12 };
        let snapshots = [Some([0x76b1f3c0, 0x00100010, 1, 0x01005204])];
        let proof = || Descriptors::Guest(DescriptorSnapshots { buffers: &snapshots, ..DescriptorSnapshots::default() });
        let program = ComputePlan::new(&words, launch).unwrap();
        assert!(prepare(&program, Descriptors::Guest(DescriptorSnapshots::default())).is_err());
        let result = prepare(&program, proof()).unwrap();
        assert_eq!(result.stats.vsharp_shims, 1);
        let decoded = crate::decode_program(&result.common_words).unwrap();
        let load = decoded.iter().find(|i| i.base_name() == Some("s_buffer_load_dword")).unwrap();
        assert!(load.smem_sbase() >= 4);
        assert_eq!(load.smem_sbase() % 4, 0);
        assert_eq!(load.sdst(), crate::OP_VCC_LO);
        assert_eq!(load.w1, words[1]);
        let byte_stride = [Some([0x76b1f3c0, 0x00010010, 112, 0x01005204])];
        let raw_unaligned = [Some([0x76b1f3c0, 0x00000010, 113, 0x01005204])];
        let byte = prepare(&program, Descriptors::Guest(DescriptorSnapshots { buffers: &byte_stride, ..DescriptorSnapshots::default() })).unwrap();
        let decoded = crate::decode_program(&byte.common_words).unwrap();
        let load = decoded.iter().find(|i| i.base_name() == Some("s_buffer_load_dword")).unwrap();
        assert!(decoded.iter().any(|i| i.base_name() == Some("s_and_b32") && i.sdst() == load.smem_sbase() + 1 && i.lit == Some(0xffff)));
        let byte_unaligned = [Some([0x76b1f3c0, 0x00010010, 113, 0x01005204])];
        let byte_unaligned_base = [Some([0x76b1f3c1, 0x00010010, 112, 0x01005204])];
        let stride_two = [Some([0x76b1f3c0, 0x00020010, 56, 0x01005204])];
        for buffers in [&byte_unaligned, &byte_unaligned_base, &stride_two, &raw_unaligned] {
            assert!(prepare(&program, Descriptors::Guest(DescriptorSnapshots { buffers, ..DescriptorSnapshots::default() })).is_err());
        }
        for offset in [1, 2] {
            let unaligned_offset = [words[0], words[1] | offset, words[2]];
            let unaligned = ComputePlan::new(&unaligned_offset, launch).unwrap();
            assert!(prepare(&unaligned, proof()).is_err());
        }
        let dynamic_offset = [words[0], 4 << 25, words[2]];
        let dynamic = ComputePlan::new(&dynamic_offset, launch).unwrap();
        // (A register offset not proved aligned: loaded through a copy with its low bits
        // cleared, as the guest's scalar loads ignore them.)
        let aligned = prepare(&dynamic, proof()).unwrap();
        let decoded = crate::decode_program(&aligned.common_words).unwrap();
        let load = decoded.iter().find(|i| i.base_name() == Some("s_buffer_load_dword")).unwrap();
        assert_ne!(load.smem_soffset(), 4);
        assert!(decoded.iter().any(|i| i.base_name() == Some("s_and_b32") && i.sdst() == load.smem_soffset() && i.ssrc0() == 4 && i.lit == Some(!3)));
        // The engine's early veto agrees with preparation on the same program, prepared twice
        // (CODEX 05:13: an admitted shader ran once and was then vetoed).
        for _ in 0..2 {
            assert!(prepare(&dynamic, proof()).is_ok());
            assert_eq!(dynamic.gfx12_scalar_offset_veto(), None);
            assert!(prepare(&program, proof()).is_ok());
            assert_eq!(program.gfx12_scalar_offset_veto(), None);
            for offset in [1, 2] {
                let unaligned_offset = [words[0], words[1] | offset, words[2]];
                let unaligned = ComputePlan::new(&unaligned_offset, launch).unwrap();
                assert!(prepare(&unaligned, proof()).is_err());
                assert!(unaligned.gfx12_scalar_offset_veto().is_some());
            }
        }
        let gfx11 = ComputePlan::new(&words, ComputeLaunch { host: NativeGfx::Gfx11, ..launch }).unwrap();
        assert_eq!(prepare(&gfx11, proof()).unwrap().common_words, words);
    }

    #[test]
    fn compute_preparation_requires_explicit_descriptor_proof() {
        // buffer_load_dword v1, v0, s[0:3], 0 idxen; s_endpgm
        let opcode = crate::asm::opcode(crate::tables::MUBUF, "buffer_load_dword") as u32;
        let words = [(0x38 << 26) | (opcode << 18) | (1 << 13), 1 << 8 | 0x80 << 24, 0xbf810000];
        let launch = ComputeLaunch { code_base: 0x10_7000_0000, rsrc1: 0x402c01c3, rsrc2: 8, wave: 64, host: NativeGfx::Gfx11 };
        let program = ComputePlan::new(&words, launch).unwrap();
        assert_eq!(program.resources().resources.len(), 1);
        assert!(prepare(&program, ComputeDescriptors::Guest(DescriptorSnapshots::default())).is_err());
        assert!(ComputePlan::new(&words, ComputeLaunch { rsrc2: 9, ..launch }).is_err());
        assert!(ComputePlan::new(&words, ComputeLaunch { wave: 16, ..launch }).is_err());
    }

    #[test]
    fn the_host_image_table_never_takes_an_atomic() {
        // R2 22:08: atomics run only on in-place views. A linear shadow's other readers would
        // not see the result until write-back, so a table (shadow) view refuses every atomic,
        // integer ones included (4719b644 admits those in place only). Graphics and compute
        // share host_image_table_offsets.
        for op in [0x17u32, 0x11, 0x19, 0x10] {
            let words = [0xf000_0000 | op << 18 | 1 << 8 | 1 << 3, 0x0040_0514, 0xbf81_0000];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze_opts(&code, 12, 0, false, false);
            let proved = vec![true; plan.resources.len()];
            let err = host_image_table_offsets(&code, &plan, &proved, &proved).unwrap_err();
            assert!(err.0.contains("host table image instruction is not admitted"), "{:?}: {}", code[0].base_name(), err.0);
        }
        // image_store_mip (a mip chain pass's per-level store) is taken like image_store.
        let store_mip = [0xf000_0000 | 9 << 18 | 1 << 8 | 1 << 3, 0x0040_0514, 0xbf81_0000];
        let code = crate::decode_program(&store_mip).unwrap();
        assert_eq!(code[0].base_name(), Some("image_store_mip"));
        let plan = crate::analysis::analyze_opts(&code, 12, 0, false, false);
        let proved = vec![true; plan.resources.len()];
        assert!(host_image_table_offsets(&code, &plan, &proved, &proved).is_ok());
        // A plain image_load on the same proved view is taken.
        let load = [0xf000_0000 | 1 << 8 | 1 << 3, 0x0040_0514, 0xbf81_0000];
        let code = crate::decode_program(&load).unwrap();
        let plan = crate::analysis::analyze_opts(&code, 12, 0, false, false);
        let proved = vec![true; plan.resources.len()];
        assert!(host_image_table_offsets(&code, &plan, &proved, &proved).is_ok());
    }

}
