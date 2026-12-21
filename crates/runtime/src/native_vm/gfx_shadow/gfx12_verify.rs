//! Synchronized execution and typed verification of calibrated GFX12 colour draws.

use super::*;
use backend_amd::pm4::gfx::{flush_cb_gfx12, preamble_gfx12};
use backend_amd::pm4::gfx12_state::{ColorLayout, ColorTarget, preallocated_state};
use backend_amd::queue::{ImportedBuf, ImportedSyncobj};
use crate::gpu::{hal, images, tiling};
use std::io::Write;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};

static PENDING: Mutex<Option<Verify>> = Mutex::new(None);
static NEXT_DUMP: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static PROGRAM_CHECK_NS: AtomicU64 = AtomicU64::new(0);
static PROGRAM_CHECKS: AtomicU64 = AtomicU64::new(0);
static VERIFIED: Mutex<Option<std::collections::HashMap<(u64, u64, u64), u32>>> = Mutex::new(None);
static CLEAN_PAIRS: Mutex<Option<std::collections::HashMap<CodePair, PairVerification>>> = Mutex::new(None);

#[derive(Clone, Copy, Default)]
struct PairVerification {
    clean: u32,
    replaced: u64,
    since_sample: u64,
}

impl PairVerification {
    fn needs_verification(self, required: u32, every: u64, same_draw: bool) -> bool {
        self.clean < required || (!same_draw && every != 0 && self.since_sample >= every)
    }

    fn record_replacement(&mut self) {
        self.replaced += 1;
        self.since_sample += 1;
    }

    fn record_match(&mut self) {
        self.clean += 1;
        self.since_sample = 0;
    }
}

/// Hash table equality compares all shader inputs, fixed descriptor
/// snapshots and guest draw registers, including the colour target identity.
#[derive(Clone, PartialEq, Eq, Hash)]
struct CodePair {
    es: Arc<Vec<u32>>,
    ps: Arc<Vec<u32>>,
    es_layout: (u64, u32, u32, u8),
    ps_layout: (u64, u32, u32, u8),
    es_buffers: Vec<Option<[u32; 4]>>,
    ps_buffers: Vec<Option<[u32; 4]>>,
    es_user: Vec<u32>,
    ps_user: Vec<u32>,
    regs: Vec<(u32, u32)>,
    targets: Vec<(u32, u32, u32, u64, u32)>,
    count: u32,
    optimal: bool,
    native_codes: Option<(Vec<u32>, Vec<u32>)>,
}

impl CodePair {
    fn new(d: &DrawIn, optimal: bool) -> Self {
        let layout = |s: &StageIn| (s.launch.code_base, s.launch.rsrc1, s.launch.rsrc2, s.launch.wave);
        Self {
            es: d.es.words.clone(),
            ps: d.ps.words.clone(),
            es_layout: layout(&d.es),
            ps_layout: layout(&d.ps),
            es_buffers: d.es.buffers.clone(),
            ps_buffers: d.ps.buffers.clone(),
            es_user: d.es.user.clone(),
            ps_user: d.ps.user.clone(),
            regs: d.regs.clone(),
            targets: d.targets.clone(),
            count: d.count,
            optimal,
            native_codes: None,
        }
    }
}

/// The current preallocated hardware ABI uses two direct user V#s in the
/// primitive stage and one in the pixel stage. Prove the descriptors from
/// the decoded program's provenance rather than a captured shader identity.
/// No unbounded/global/scalar-pointer/image/scratch memory operations are
/// admitted by this raw-buffer route. The code identity is exact here and is
/// rechecked against mapped shader bytes immediately before submission.
#[derive(Clone, PartialEq, Eq, Hash)]
struct DirectPlanKey {
    words: Arc<Vec<u32>>,
    code_base: u64,
    rsrc1: u32,
    rsrc2: u32,
    wave: u8,
    host: u8,
    stage: u8,
    slots: usize,
}

static DIRECT_PLANS: Mutex<Option<std::collections::HashMap<DirectPlanKey, Vec<usize>>>> = Mutex::new(None);

fn direct_plan(stage: &StageIn, slots: usize) -> Result<Vec<usize>, String> {
    let key = DirectPlanKey { words: stage.words.clone(), code_base: stage.launch.code_base,
        rsrc1: stage.launch.rsrc1, rsrc2: stage.launch.rsrc2, wave: stage.launch.wave, host: stage.launch.host as u8, stage: stage.launch.stage as u8, slots };
    if let Some(plan) = DIRECT_PLANS.lock().as_ref().and_then(|cache| cache.get(&key)) {
        return Ok(plan.clone());
    }
    let plan = rdna::reenc::GraphicsPlan::new(&stage.words, stage.launch).map_err(|e| e.0)?;
    let resources = plan.resources();
    if plan.user_sgprs() as usize != slots * 4 {
        return Err("GFX12 certificate user allocation differs from direct descriptor slots".into());
    }
    let order = direct_resource_order(resources, slots)?;
    let code = rdna::decode_words(&stage.words).map_err(|e| e.0)?;
    if !direct_memory_class(&code, resources) {
        return Err("GFX12 certificate program has memory access outside its direct descriptors".into());
    }
    if code.iter().any(|inst| !inst.base_name().is_some_and(|name| fixed_float_mode_instruction(name, matches!(stage.launch.stage, GraphicsStage::Pixel)))) {
        return Err("GFX12 certificate instruction requires a different FP mode".into());
    }
    let mut guard = DIRECT_PLANS.lock();
    let cache = guard.get_or_insert_with(Default::default);
    if cache.len() >= 1024 { cache.clear(); }
    cache.insert(key, order.clone());
    Ok(order)
}

fn direct_resource_order(resources: &rdna::analysis::Plan, slots: usize) -> Result<Vec<usize>, String> {
    use rdna::analysis::{Prov, ResKind};
    if resources.resources.len() != slots
        || !resources.loads.is_empty() || !resources.errors.is_empty() || !resources.calls.is_empty() {
        return Err("GFX12 certificate requires complete direct-buffer provenance".into());
    }
    let mut order = vec![usize::MAX; slots];
    for (i, resource) in resources.resources.iter().enumerate() {
        let Some(Prov::User(first)) = resource.dwords.first() else {
            return Err("GFX12 certificate descriptor is not direct user data".into());
        };
        let slot = usize::from(*first) / 4;
        if *first % 4 != 0 || slot >= slots || order[slot] != usize::MAX
            || resource.kind != ResKind::Buffer || !resource.read || resource.written || resource.atomic
            || resource.runtime || resource.picked || resource.open || resource.dwords.len() != 4
            || resource.dwords.iter().enumerate().any(|(j, p)| p != &Prov::User(*first + j as u16)) {
            return Err("GFX12 certificate descriptor provenance or use is outside the direct-buffer class".into());
        }
        order[slot] = i;
    }
    Ok(order)
}

fn direct_memory_class(code: &[rdna::Inst], resources: &rdna::analysis::Plan) -> bool {
    use rdna::Enc;
    !rdna::translate::writes_memory(code) && !code.iter().any(|inst| match inst.enc {
        Enc::Mubuf => inst.w0 & (1 << 16) != 0 || !matches!(inst.buf_soffset(), 128 | rdna::OP_NULL) || !resources.inst_res.contains_key(&inst.pc),
        Enc::Mtbuf => !matches!(inst.buf_soffset(), 128 | rdna::OP_NULL) || !resources.inst_res.contains_key(&inst.pc),
        Enc::Smem => !inst.base_name().is_some_and(|name| name.starts_with("s_buffer_load_dword"))
            || !resources.inst_res.contains_key(&inst.pc),
        Enc::Flat | Enc::Global | Enc::Scratch | Enc::Mimg | Enc::Ds => true,
        _ => false,
    })
}

// The calibrated PS hardware mode is 0xcc rather than the guest's 0xc0:
// both agree for f32, but differ in f16/f64 rounding. The explicit RTZ
// packing instruction has its own rounding mode. All other half/double
// operations and dynamic MODE writes require another hardware proof.
fn fixed_float_mode_instruction(name: &str, pixel: bool) -> bool {
    if matches!(name, "s_round_mode" | "s_denorm_mode" | "s_setreg_b32" | "s_setreg_imm32_b32") {
        return false;
    }
    if pixel && name == "s_getreg_b32" { return false; }
    !pixel || name == "v_cvt_pkrtz_f16_f32" || (!name.contains("f16") && !name.contains("f64") && !name.contains("bf16"))
}

/// Retain every non-address descriptor bit and the descriptor's complete
/// bounded footprint. No vertex/constant contents or title-specific flags
/// are part of the certificate. The complete read ranges are checked for
/// current mappings and ownership on every actual draw.
fn normalize_direct_buffers(stage: &StageIn, order: &[usize], min_records: u32) -> Result<Vec<[u32; 4]>, String> {
    if stage.buffers.len() != order.len() || stage.user.len() < order.len() * 4 {
        return Err("GFX12 program certificate descriptor count or user layout".into());
    }
    order.iter().enumerate().map(|(slot, &i)| {
        let raw = stage.buffers.get(i).copied().flatten().ok_or("GFX12 certificate descriptor missing")?;
        let v = crate::gpu::desc::Vsharp::decode(&raw);
        // No swizzle/add-thread-ID, no unbounded range check, and no raw
        // descriptor with a nonzero stride. Index-only checks also refuse
        // because the instruction offset could exceed the record bounds.
        if &stage.user[slot * 4..slot * 4 + 4] != raw.as_slice()
            || raw[1] & 0xc000_0000 != 0 || raw[3] & 0xc000_0000 != 0 || v.add_tid
            || !matches!((v.oob_select, v.stride), (0, 1..) | (3, 0))
            || v.base == 0 || v.num_records < min_records || v.extent() == 0 || v.base.checked_add(v.extent()).is_none() {
            return Err("GFX12 certificate descriptor has an unsupported or unbounded extent".into());
        }
        Ok([0, raw[1] & 0xffff_0000, raw[2], raw[3]])
    }).collect()
}

fn direct_buffer_class(stage: &StageIn, slots: usize, min_records: u32) -> Result<Vec<[u32; 4]>, String> {
    normalize_direct_buffers(stage, &direct_plan(stage, slots)?, min_records)
}

pub(super) fn program_cert_candidate(d: &DrawIn) -> bool {
    program_cert_enabled() && program_class(d)
}

fn target_dimensions(d: &DrawIn) -> Option<(u32, u32)> {
    let &[(0, 0x0004_0730, dims, base, 0)] = d.targets.as_slice() else { return None };
    let width = ((dims >> 14) & 0x3fff) + 1;
    let height = (dims & 0x3fff) + 1;
    // Tight single-layer RGBA16F colour rows must meet the host's pitch
    // alignment. Actual modifier, row pitch and allocation size are checked
    // against these dimensions when the driver backing is leased.
    (base != 0 && dims >> 28 == 0 && width % 32 == 0).then_some((width, height))
}

fn supported_launch_mode(rsrc1: u32, primitive: bool) -> bool {
    // The lift and preallocated PM4 fix the FP mode to the currently proved
    // rounding/denorm class. The other flags must match its DX10 clamp and
    // ordered memory semantics. SGPR and VGPR allocations are compiler inputs,
    // and the primitive ABI requires the vertex/component VGPR inputs.
    let float_mode = (rsrc1 >> 12) & 0xff;
    let component_inputs = (rsrc1 >> 29) & 3;
    let allowed = 0x3ff | (0xff << 12) | (1 << 21) | (1 << 25)
        | if primitive { 3 << 29 } else { 0 };
    float_mode == 0xc0 && rsrc1 & ((1 << 21) | (1 << 25)) == (1 << 21) | (1 << 25)
        && rsrc1 & !allowed == 0 && (!primitive || component_inputs == 3)
}

fn supported_primitive(d: &DrawIn) -> bool {
    let primitive = d.regs.iter().find(|r| r.0 == 0x30908).map_or(0, |r| r.1 & 0x3f);
    matches!((d.count, primitive), (6, 4) | (4, 6))
}

fn program_class(d: &DrawIn) -> bool {
    target_dimensions(d).is_some() && !d.depth && d.index.is_none() && d.instances == 1
        && d.es.color_only && d.ps.color_only && supported_primitive(d)
        && supported_launch_mode(d.es.launch.rsrc1, true) && d.es.launch.rsrc2 == 0x0003_0010
        && supported_launch_mode(d.ps.launch.rsrc1, false) && d.ps.launch.rsrc2 == 8
        && d.es.launch.wave == 64 && d.ps.launch.wave == 64
}

fn program_pair(d: &DrawIn, es: &aco::Lifted, ps: &aco::Lifted, optimal: bool) -> Result<CodePair, String> {
    if optimal || !program_cert_candidate(d)
        || es.attribute_ring != Some(backend_amd::program::AttributeRing { user_sgpr: 8, host_user_sgprs: 12, param_exports: 1 }) {
        return Err("GFX12 program pair outside certified shader or target class".into());
    }
    let (width, height) = target_dimensions(d).ok_or("GFX12 certificate target dimensions")?;
    let es_class = direct_buffer_class(&d.es, 2, d.count)?;
    let ps_class = direct_buffer_class(&d.ps, 1, 1)?;
    let mut es_user: Vec<_> = es_class.iter().flatten().copied().collect();
    let mut ring = attr_ring_descriptor(0, 0xa80000);
    ring[1] |= 16 << 16; // same one-parameter host ring layout as place()
    es_user.extend(ring);
    let ps_user: Vec<_> = ps_class.iter().flatten().copied().collect();
    let es_program = Program { va: 0, rsrc1: (d.es.launch.rsrc1 & !0x3f) | (es.vgprs.max(1) - 1) / 4,
        rsrc2: 0x0003_0018, user: es_user.clone() };
    let ps_program = Program { va: 0, rsrc1: (d.ps.launch.rsrc1 & !0x3f) | (ps.vgprs.max(1) - 1) / 4,
        rsrc2: d.ps.launch.rsrc2, user: ps_user.clone() };
    let state = preallocated_state(&d.regs, ColorTarget { va: 0, width, height, layout: ColorLayout::Linear },
        &es_program, &ps_program, es.code.len() as u32 * 4, ps.code.len() as u32 * 4, d.count)?;
    let mut key = CodePair::new(d, false);
    key.es_buffers = es_class.into_iter().map(Some).collect();
    key.ps_buffers = ps_class.into_iter().map(Some).collect();
    key.es_user = es_user;
    key.ps_user = ps_user;
    key.regs = state.regs.into_iter().collect();
    key.targets[0].3 = 0;
    key.native_codes = Some((es.code.clone(), ps.code.clone()));
    Ok(key)
}

/// Recheck the emitted register state, clearing only its validated relocations.
/// In particular, all descriptor non-address bits and every raster register
/// must match the state the certificate actually compared.
fn check_program_state(key: &CodePair, state: &State) -> Result<(), String> {
    let mut regs = state.regs.clone();
    for addr in [0x28c60, 0x28e40, 0xb224, 0xb020, 0xb230, 0xb240, 0xb030, 0xb250] {
        *regs.get_mut(&addr).ok_or("GFX12 certificate missing relocated register")? = 0;
    }
    for addr in [0xb234, 0xb244, 0xb034, 0xb254] {
        *regs.get_mut(&addr).ok_or("GFX12 certificate missing descriptor address high")? &= 0xffff_0000;
    }
    if !regs.iter().map(|(&a, &v)| (a, v)).eq(key.regs.iter().copied()) {
        return Err("GFX12 effective host state differs from program certificate".into());
    }
    Ok(())
}

type PhysicalRead = (u64, ::platform::sections::Sec, u64, u64);

fn physical_read_alias(physical: &[PhysicalRead], region_start: u64,
    runs: Option<Vec<(::platform::sections::Sec, u64, u64)>>) -> Result<bool, String> {
    let Some(runs) = runs else { return Ok(false) };
    for (section, offset, len) in runs {
        let end = offset.checked_add(len).ok_or("GFX12 alternate backing overflow")?;
        if physical.iter().any(|&(start, sec, lo, hi)| start != region_start && sec == section && lo < end && offset < hi) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn readable_program_region(region: &crate::mem::Vma, end: u64) -> bool {
    region.prot & crate::mem::PROT_GPU_READ != 0 && end <= region.end()
}

fn check_program_buffer_mappings(d: &DrawIn, target: images::PreparedNativeColourTarget, mapping: &crate::mem::MappingRead) -> Result<Vec<(u64, u64)>, String> {
    let (base, span) = target.guest_range();
    let target_end = base.checked_add(span).ok_or("GFX12 target span overflow")?;
    let mut reads = Vec::with_capacity(d.es.buffers.len() + d.ps.buffers.len());
    let mut physical = Vec::with_capacity(reads.capacity());
    for raw in d.es.buffers.iter().chain(&d.ps.buffers).flatten() {
        let v = crate::gpu::desc::Vsharp::decode(raw);
        let size = v.extent();
        let end = disjoint_program_read(v.base, size, base, target_end)?;
        let region = mapping.find(v.base).filter(|r| readable_program_region(r, end))
            .ok_or("GFX12 program descriptor range is not GPU-readable")?;
        let runs = mapping.phys_run(v.base, size).ok_or("GFX12 program descriptor backing missing")?;
        let [(section, offset, len)] = runs.as_slice() else { return Err("GFX12 program descriptor backing fragmented".into()) };
        physical.push((region.start, *section, *offset, offset.checked_add(*len).ok_or("GFX12 program backing overflow")?));
        reads.push((v.base, size));
    }
    // The image cache and pending-writer checks use virtual ranges. Until a
    // shared physical-alias index supplies those checks, refuse any alternative
    // VA of the raw-read bytes. This also excludes physical target feedback.
    // MappingRead keeps the complete scan stable through submission.
    for region in mapping.all() {
        if physical.iter().all(|(start, ..)| *start == region.start) { continue; }
        // No physical section means this VMA cannot be another alias of a
        // section-backed input. This is the contract of MappingRead::phys_run.
        if physical_read_alias(&physical, region.start, mapping.phys_run(region.start, region.size))? {
            return Err("GFX12 program descriptor has another physical VA alias".into());
        }
    }
    Ok(reads)
}

fn disjoint_program_read(base: u64, size: u64, target_base: u64, target_end: u64) -> Result<u64, String> {
    let end = base.checked_add(size).ok_or("GFX12 descriptor range overflow")?;
    if base == 0 || size == 0 || (base < target_end && target_base < end) {
        return Err("GFX12 program descriptor is empty or overlaps colour target".into());
    }
    Ok(end)
}

fn note_skipped(why: &str) {
    let n = SKIPPED.fetch_add(1, Relaxed) + 1;
    crate::info!("native gfx verify skipped ({n}): {why}");
}

struct TypedScratch {
    target: images::PreparedNativeColourTarget,
    original: Vec<u8>,
    before_native: Vec<u8>,
    native: Vec<u8>,
    dir: PathBuf,
    deadline: Instant,
}

fn restore_original(target: images::PreparedNativeColourTarget, original: &[u8]) -> Result<(), String> {
    // Recovery has its own bounded budget. Expiring the normal verification
    // budget must not make restoring a modified target a one-shot try-lock.
    // This budget can never authorize an additional native submission.
    let deadline = Instant::now() + Duration::from_secs(2);
    match images::native_colour_transaction(target, deadline, |access| access.restore(original)) {
        Ok(()) => Ok(()),
        Err(e) if e == "guest mappings busy" => {
            // A table timeout may be unrelated to the target. The existing
            // remap exclusion and exact token check can still restore. Retry
            // cache/I/O contention without retaining the remap guard.
            let fallback_deadline = Instant::now() + Duration::from_millis(10);
            loop {
                let remaining = fallback_deadline.saturating_duration_since(Instant::now());
                let _remap = crate::gpu::resident::try_arm_guard_for(remaining)
                    .ok_or("STOP mapping timeout: cannot exclude remap for typed restore")?;
                match images::native_colour_restore(target, original) {
                    Ok(()) => return Ok(()),
                    Err(why) if matches!(why.as_str(), "image cache busy" | "image upload batch busy" | "image readback busy") && Instant::now() < fallback_deadline => {
                        drop(_remap);
                        std::thread::sleep(Duration::from_micros(100));
                    }
                    Err(why) => return Err(format!("STOP cannot restore original typed colour: {why}")),
                }
            }
        }
        Err(e) => Err(format!("STOP cannot restore original typed colour: {e}")),
    }
}

impl TypedScratch {
    fn new(target: images::PreparedNativeColourTarget, dir: PathBuf, size: usize, deadline: Instant) -> Result<Self, String> {
        let mut original = None;
        let mut filled = false;
        let before = images::native_colour_transaction(target, deadline, |access| {
            let bytes = access.snapshot()?;
            if bytes.len() != size {
                return Err("GFX12 typed snapshot has unexpected texel size".into());
            }
            original = Some(bytes);
            if verify_fill() {
                // Even a partially failed fill may require restoration.
                filled = true;
                access.fill([1.0, 2.0, 3.0, 4.0])?;
            }
            let before = access.snapshot()?;
            if before.len() != size {
                return Err("STOP GFX12 typed pre-draw snapshot has unexpected texel size".into());
            }
            if verify_fill() && !before.chunks_exact(8).all(|pixel| pixel == [0, 60, 0, 64, 0, 66, 0, 68]) {
                return Err("STOP GFX12 typed sentinel fill did not produce the expected texels".into());
            }
            Ok(before)
        });
        let before_native = match before.and_then(|before| {
            dump(&dir, "original.raw", original.as_ref().unwrap())?;
            dump(&dir, "before-native.raw", &before)?;
            Ok(before)
        }) {
            Ok(before) => before,
            Err(e) => {
                if filled && !crate::gpu::exec::DEVICE_LOST.load(Relaxed) {
                    restore_original(target, original.as_ref().unwrap()).map_err(|why| format!("{why} (initial verifier refusal: {e})"))?;
                }
                return Err(e);
            }
        };
        Ok(Self { target, original: original.unwrap(), before_native, native: Vec::new(), dir, deadline })
    }

    fn restore_original(&self) -> Result<(), String> {
        restore_original(self.target, &self.original)
    }

    fn restore_pre_submit(&self, why: &str) -> Result<(), String> {
        if why.starts_with("STOP") || crate::gpu::exec::DEVICE_LOST.load(Relaxed) {
            return Err(format!("STOP native verifier refused before submit: {why}"));
        }
        if verify_fill() {
            self.restore_original()?;
        }
        note_skipped(why);
        Ok(())
    }

    fn finish_native(&mut self) -> Result<usize, String> {
        let before_translated = images::native_colour_transaction(self.target, self.deadline, |access| {
            self.native = access.snapshot()?;
            if self.native.len() != self.before_native.len() {
                return Err("STOP typed native snapshot has unexpected texel size".into());
            }
            access.restore(&self.before_native)?;
            let before_translated = access.snapshot()?;
            if before_translated != self.before_native {
                return Err("STOP GFX12 typed pre-draw texels differ".into());
            }
            Ok(before_translated)
        })?;
        dump(&self.dir, "native.raw", &self.native)?;
        dump(&self.dir, "before-translated.raw", &before_translated)?;
        Ok(self.before_native.iter().zip(&self.native).filter(|(a, b)| a != b).count())
    }

    fn finish_translated(self, note: &str) -> Result<Comparison, String> {
        // CP has flushed the translated ticket. The two-lock transaction waits
        // without holding either lock against an unrelated holder.
        let result = images::native_colour_transaction(self.target, self.deadline, |access| {
            let translated = access.snapshot()?;
            if translated.len() != self.native.len() {
                return Err("STOP GFX12 typed translated snapshot has unexpected texel size".into());
            }
            let diff = translated.iter().zip(&self.native).filter(|(a, b)| a != b).count();
            if verify_fill() {
                if let Err(e) = access.restore(&self.original) {
                    if diff != 0 {
                        return Err(format!("STOP {diff} translated bytes differ; restore: {e}"));
                    }
                    return Err(e);
                }
            }
            Ok((translated, diff))
        });
        let (translated, diff) = match result {
            Ok(v) => v,
            Err(e) if !e.starts_with("STOP") && !crate::gpu::exec::DEVICE_LOST.load(Relaxed) => {
                self.restore_original()?;
                return Ok(Comparison::Dropped(e));
            }
            Err(e) => return Err(e),
        };
        let detail = format!("{note}: {diff} of {} bytes differ", translated.len());
        let dumped = dump(&self.dir, "translated.raw", &translated);
        if diff != 0 { return Err(format!("STOP {detail}")); }
        if let Err(e) = dumped {
            if !verify_fill() {
                self.restore_original()?;
            }
            return Ok(Comparison::Dropped(e));
        }
        Ok(Comparison::Matched(detail))
    }
}

enum Comparison {
    Matched(String),
    Dropped(String),
}

struct Verify {
    backing_id: u64,
    scratch: TypedScratch,
    note: String,
    clean_pair: Option<CodePair>,
    replay_original: bool,
    replacement_draw: Option<DrawIn>,
}

fn verify_n() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_GFX_VERIFY").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

fn replace_enabled() -> bool {
    static REPLACE: OnceLock<bool> = OnceLock::new();
    *REPLACE.get_or_init(|| std::env::var("DS_NATIVE_GFX_GFX12_REPLACE").ok().as_deref() == Some("1"))
}

fn verify_every() -> u32 {
    static K: OnceLock<u32> = OnceLock::new();
    *K.get_or_init(|| std::env::var("DS_NATIVE_GFX_VERIFY_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1))
}

/// Optional periodic re-verification after the initial exact-pair certificate.
fn reverify_every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| std::env::var("DS_NATIVE_GFX_REVERIFY_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

pub(super) fn program_cert_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS_NATIVE_GFX_GFX12_PROGRAM_CERT").ok().as_deref() == Some("1"))
}

fn verify_fill() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("DS_NATIVE_GFX_VERIFY_FILL").ok().as_deref() == Some("1"))
}

fn dump(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    let mut file = std::fs::File::create(dir.join(name)).map_err(|e| format!("verify dump: {e}"))?;
    file.write_all(bytes).and_then(|_| file.sync_all()).map_err(|e| format!("verify dump: {e}"))
}

pub fn verify_pending() -> bool {
    PENDING.lock().is_some()
}

/// Prepare the exact translated attachment before its first native lease.
/// This same token survives every typed snapshot, handoff and restore.
pub(super) fn prepare_colour_target(d: &mut DrawIn, surface: &images::Surface) -> Result<(), String> {
    let &[(0, info, dims, _, _)] = d.targets.as_slice() else { return Ok(()) };
    let w = (dims >> 14 & 0x3fff) + 1;
    let h = (dims & 0x3fff) + 1;
    if info != 0x0004_0730 || (program_cert_enabled() && !program_cert_candidate(d))
        || (!program_cert_enabled() && (w, h) != (1920, 540)) { return Ok(()); }
    let attrib3 = d.regs.iter().find(|r| r.0 == 0x28ee0).map_or(0, |r| r.1);
    let bytes = bpp((info >> 2) & 0x1f).ok_or("colour format")?;
    let span = tiling::layout((attrib3 >> 14) & 31, bytes.trailing_zeros(), w, h, 1, false).ok_or("guest colour tiling")?.size(1);
    d.colour_target = Some(if program_cert_candidate(d) { images::prepare_native_colour_program_target(surface, span)? }
        else { images::prepare_native_colour_target(surface, span)? });
    Ok(())
}

pub(super) fn run(m: &Mirror, d: &DrawIn, expected_backing: Option<u64>) -> Result<String, String> {
    let &[(0, info, dims, base, view)] = d.targets.as_slice() else {
        return Err("GFX12 requires one colour target at slot zero".into());
    };
    let attrib3 = d.regs.iter().find(|r| r.0 == 0x28ee0).map_or(0, |r| r.1);
    let (h, w) = ((dims & 0x3fff) + 1, ((dims >> 14) & 0x3fff) + 1);
    let program_cert = program_cert_candidate(d);
    if program_cert_enabled() && !program_cert { return Err("GFX12 draw is outside the structural certificate class".into()); }
    let primitive_supported = supported_primitive(d);
    if m.dev.info.device_id != 0x7550 || d.index.is_some() || d.instances != 1 || d.depth
        || !primitive_supported
        || info != 0x0004_0730 || (!program_cert && (w, h) != (1920, 540)) || base == 0
        || view != 0 || dims >> 28 != 0 || attrib3 & 0x1fff != 0 || (attrib3 >> 24) & 3 != 1
        || !d.es.color_only || !d.ps.color_only
    {
        return Err("GFX12 draw is outside the proved direct RGBA16F class".into());
    }
    let replacement = replace_enabled();
    if replacement && [&d.es, &d.ps].iter().any(|stage| {
        stage.images.iter().any(Option::is_some) || stage.samplers.iter().any(Option::is_some)
    }) {
        return Err("GFX12 replacement requires only guest buffer descriptors".into());
    }
    let target = d.colour_target.ok_or("GFX12 requires an exact prepared colour target")?;
    let optimal = {
        let _mapping = crate::mem::try_mapping_read().ok_or("guest mappings busy")?;
        match images::native_colour_layout(target)? {
        crate::gpu::vk::image_export::ColourLayout::Optimal { attrib3: 0x0101_8000, fdcc_control: Some(0x1000_0044) } => {
            static ENABLED: OnceLock<bool> = OnceLock::new();
            if !*ENABLED.get_or_init(|| std::env::var("DS_NATIVE_GFX_GFX12_OPTIMAL").ok().as_deref() == Some("1")) {
                return Err("GFX12 optimal colour target is disabled".into());
            }
            true
        }
        crate::gpu::vk::image_export::ColourLayout::DrmModifier(0) => false,
        _ => return Err("GFX12 target layout outside calibrated class".into()),
        }
    };
    let mut precondition_ns = 0u64;
    let first_check = program_cert.then(Instant::now);
    if program_cert && (!program_cert_candidate(d) || !replacement || verify_n() != 1 || reverify_every() != 8 || !verify_fill()) {
        return Err("GFX12 program certification requires first and 1-in-8 sampled verification".into());
    }
    if program_cert {
        // FE2 scatters ordinary writes to guest pages at batch completion.
        // Refuse other buffer mirrors and pending writes before acquiring the
        // mapping or image-cache guards; the sealed lease rechecks completion.
        if crate::gpu::homes::any() || crate::gpu::resident::mirror_mode() {
            return Err("GFX12 program certificate requires current guest buffers without homes or resident mirror".into());
        }
        for raw in d.es.buffers.iter().chain(&d.ps.buffers).flatten() {
            let v = crate::gpu::desc::Vsharp::decode(raw);
            let size = v.extent();
            if size == 0 || v.base.checked_add(size).is_none() || crate::gpu::exec::pending_writes(v.base, size).is_some() {
                return Err("GFX12 program buffer has pending writes or invalid range".into());
            }
        }
    }
    if let Some(start) = first_check { precondition_ns += start.elapsed().as_nanos() as u64; }
    let prepared_programs = if program_cert { Some((stage(m, &d.es, &d.regs)?, stage(m, &d.ps, &d.regs)?)) } else { None };
    let key_check = program_cert.then(Instant::now);
    let pair = if let Some((es, ps)) = &prepared_programs { Some(program_pair(d, es, ps, optimal)?) }
        else { replacement.then(|| CodePair::new(d, optimal)) };
    if let Some(start) = key_check { precondition_ns += start.elapsed().as_nanos() as u64; }
    let root = if let Some(pair) = &pair {
        // A live replacement is certified by K successful comparisons of
        // this exact draw in this process. A sentinel comparison is followed
        // by a real translated replay after the original target is restored.
        if verify_n() == 0 {
            return Err("GFX12 replacement requires verification first".into());
        }
        let state = CLEAN_PAIRS.lock().as_ref().and_then(|p| p.get(pair)).copied().unwrap_or_default();
        if !state.needs_verification(verify_n(), reverify_every(), expected_backing.is_some()) {
            None
        } else {
            Some(PathBuf::from(std::env::var_os("DS_NATIVE_GFX_VERIFY_DUMPS").ok_or("GFX12 verification requires a dump directory")?))
        }
    } else if verify_n() > 0 {
        let root = PathBuf::from(std::env::var_os("DS_NATIVE_GFX_VERIFY_DUMPS").ok_or("GFX12 verification requires a dump directory")?);
        let verify = {
            let mut g = VERIFIED.lock();
            let count = g.get_or_insert_with(Default::default).entry((d.es.launch.code_base, d.ps.launch.code_base, base)).or_insert(0);
            *count += 1;
            let k = verify_every();
            *count % k == 0 && *count / k <= verify_n()
        };
        if !verify {
            return Err("GFX12 draw is outside the requested verification window".into());
        }
        Some(root)
    } else {
        return Err("GFX12 draw requires guarded verification or replacement".into());
    };
    if expected_backing.is_some() && root.is_some() {
        return Err("GFX12 same-draw replacement has no certificate".into());
    }
    if verify_pending() {
        return Err("GFX12 draw is outside the requested verification window".into());
    }
    let stage_identity = |stage: &StageIn| format!("{:#x}/{:016x}", stage.launch.code_base, crate::gpu::shaders::hash_words(&stage.words));
    let identity = format!("ES {} PS {}", stage_identity(&d.es), stage_identity(&d.ps));
    let format = images::cb_format((info >> 2) & 0x1f, (info >> 8) & 7, (info >> 11) & 3).ok_or("host colour format")?;
    let b = bpp((info >> 2) & 0x1f).ok_or("colour format")?;
    let (es, ps) = match prepared_programs {
        Some(programs) => programs,
        None => (stage(m, &d.es, &d.regs)?, stage(m, &d.ps, &d.regs)?),
    };
    let deadline = Instant::now() + Duration::from_secs(2);
    // Each verifier access uses the same deadline and exact prepared token.
    // No lock from that access is held while setting up the native lease.
    let typed = if let Some(root) = &root {
        std::fs::create_dir_all(root).map_err(|e| format!("verify dump directory: {e}"))?;
        let dir = root.join(format!("{}-{:08}", std::process::id(), NEXT_DUMP.fetch_add(1, Relaxed)));
        std::fs::create_dir(&dir).map_err(|e| format!("verify dump directory: {e}"))?;
        match TypedScratch::new(target, dir, (u64::from(w) * u64::from(h) * b) as usize, deadline) {
            Ok(scratch) => Some(scratch),
            Err(e) => {
                if !e.starts_with("STOP") && !crate::gpu::exec::DEVICE_LOST.load(Relaxed) { note_skipped(&e); }
                return Err(e);
            }
        }
    } else { None };
    let prepared = (|| -> Result<_, String> {
        let mut g = shadow_state_for(m, deadline.saturating_duration_since(Instant::now()))?;
        let sh = g.as_mut().unwrap();
        if sh.q.lost().is_some() { return Err("STOP native graphics queue lost".into()); }
        if sh.q.completed() < sh.q.submitted() { return Err("native graphics queue still running".into()); }
        let (es_p, ps_p) = place(sh, d, &es, &ps)?;
        let mapping = crate::mem::try_mapping_read().ok_or("guest mappings busy")?;
        let (target_base, span) = target.guest_range();
        let expected_span = tiling::layout((attrib3 >> 14) & 31, b.trailing_zeros(), w, h, 1, false).ok_or("guest colour tiling")?.size(1);
        if target_base != base || span < expected_span || mapping.phys_run(base, span).is_none() {
            return Err("guest colour target span is not mapped".into());
        }
        let mapping_check = program_cert.then(Instant::now);
        let program_reads = if program_cert { Some(check_program_buffer_mappings(d, target, &mapping)?) } else { None };
        if replacement {
            // The graphics census caches code by address. A replacement must still
            // use the bytes currently mapped for this draw, before native submission.
            for stage in [&d.es, &d.ps] {
                let code_base = stage.launch.code_base;
                let len = (stage.words.len() as u64).checked_mul(4).ok_or("GFX12 shader size overflow")?;
                let end = code_base.checked_add(len).ok_or("GFX12 shader address overflow")?;
                if len == 0 || !mapping.find(code_base).is_some_and(|v| {
                    v.prot & crate::mem::PROT_CPU_READ != 0 && end <= v.end()
                }) {
                    return Err("GFX12 replacement shader is not currently readable".into());
                }
                let current = unsafe { std::slice::from_raw_parts(code_base as *const u32, stage.words.len()) };
                if current != stage.words.as_slice() {
                    return Err("GFX12 replacement shader code changed".into());
                }
            }
        }
        if let Some(start) = mapping_check { precondition_ns += start.elapsed().as_nanos() as u64; }
        Ok((g, es_p, ps_p, mapping, program_reads))
    })();
    let (mut g, es_p, ps_p, mapping, program_reads) = match prepared {
        Ok(v) => v,
        Err(e) => {
            if let Some(typed) = &typed { typed.restore_pre_submit(&e)?; }
            return Err(e);
        }
    };
    let sh = g.as_mut().unwrap();
    let lease = unsafe { images::export_draw_exact_why(target, &[], &[], None, None) };
    let lease = match lease {
        Ok(lease) => lease,
        Err(e) => {
            drop(mapping);
            drop(g);
            if let Some(typed) = &typed { typed.restore_pre_submit(e)?; }
            return Err(e.into());
        }
    };
    let prepared = (|| -> Result<_, String> {
        if let Some(reads) = &program_reads {
            let start = Instant::now();
            lease.program_buffer_reads_current(reads)?;
            precondition_ns += start.elapsed().as_nanos() as u64;
        }
        if expected_backing.is_some_and(|id| id != lease.backing.id) {
            return Err("GFX12 same-draw colour backing changed".into());
        }
        if lease.extent != [w, h, 1] || lease.mips != 1 || lease.layers != 1
            || lease.vk_format != hal::vulkan::format(format) || lease.backing.offset != 0
        {
            return Err("GFX12 colour backing identity or subresource outside calibrated class".into());
        }
        let layout = if optimal {
            if lease.backing.colour_attrib3() != Some(0x0101_8000) || lease.backing.modifier().is_some()
                || lease.backing.size != 8847360 || (w, h) != (1920, 540) {
                return Err("GFX12 optimal colour allocation outside calibrated class".into());
            }
            ColorLayout::Optimal64Kb
        } else {
            if lease.backing.modifier() != Some(0) || lease.backing.row_pitch != u64::from(w) * b
                || lease.backing.size != u64::from(h) * lease.backing.row_pitch {
                return Err("GFX12 requires the proved tightly packed linear colour backing".into());
            }
            ColorLayout::Linear
        };
        let buf = ImportedBuf::import(&m.dev, lease.backing.fd.as_raw_fd())?;
        let sync = ImportedSyncobj::import(&m.dev, lease.ready.0.as_raw_fd())?;
        let size = lease.backing.size;
        if size > buf.size {
            return Err("GFX12 colour plane exceeds imported allocation".into());
        }
        let state = preallocated_state(&d.regs, ColorTarget { va: buf.va, width: w, height: h, layout },
            &es_p, &ps_p, es.code.len() as u32 * 4, ps.code.len() as u32 * 4, d.count)?;
        if program_cert {
            let start = Instant::now();
            check_program_state(pair.as_ref().ok_or("GFX12 program certificate missing")?, &state)?;
            precondition_ns += start.elapsed().as_nanos() as u64;
            let total = PROGRAM_CHECK_NS.fetch_add(precondition_ns, Relaxed) + precondition_ns;
            let checks = PROGRAM_CHECKS.fetch_add(1, Relaxed) + 1;
            if checks == 1 || checks % 64 == 0 {
                crate::info!("native gfx program preconditions: {checks} admitted, mean {:.1} us, latest {:.1} us", total as f64 / checks as f64 / 1e3, precondition_ns as f64 / 1e3);
            }
        }
        let mut ib = Ib::new(true);
        preamble_gfx12(&mut ib, sh.code.va, sh.code.va + 0x20000, sh.ring.va);
        ib.acquire_cache(backend_amd::pm4::CacheInvalidate {
            instruction: sh.code_slots.instruction_invalidate(),
            ..backend_amd::pm4::CacheInvalidate::CONSERVATIVE
        });
        state.emit(&mut ib);
        ib.draw_auto(d.count, 1);
        flush_cb_gfx12(&mut ib);
        Ok((buf, sync, ib))
    })();
    let (buf, sync, mut ib) = match prepared {
        Ok(v) => v,
        Err(e) => {
            unsafe { lease.cancel() }.map_err(|why| format!("STOP cancelling colour lease: {why}"))?;
            drop(mapping);
            drop(g);
            if let Some(typed) = &typed { typed.restore_pre_submit(&e)?; }
            return Err(e);
        }
    };
    let backing_id = lease.backing.id;
    sh.done += 1;
    let n = sh.done as u64;
    sh.label.write(0, &[0; 8]);
    ib.release(sh.label.va, Some(n), false, true);
    let waits = [(sync.handle, lease.ready.1)];
    // The synchronous queue's preceding ticket was checked before the lease.
    // Reserve the IB before acquiring any VM state or event locks.
    let reserved = match sh.q.reserve(&mut ib) {
        Ok(reserved) => reserved,
        Err(e) => {
            unsafe { lease.cancel() }.map_err(|why| format!("STOP cancelling colour lease: {why}"))?;
            drop(mapping);
            drop(g);
            let why = format!("native IB reservation: {e:?}");
            if let Some(typed) = &typed { typed.restore_pre_submit(&why)?; }
            return Err(why);
        }
    };
    let submit = match m.vm.try_with_bo_list_plus(&[buf.kms], || {}, |l| sh.q.submit_reserved(reserved, &waits, l)) {
        Ok(submit) => submit,
        Err(e) => {
            unsafe { lease.cancel() }.map_err(|why| format!("STOP cancelling colour lease: {why}"))?;
            drop(mapping);
            drop(g);
            if let Some(typed) = &typed { typed.restore_pre_submit("native BO list refused")?; }
            return Err(format!("bo list: {e}"));
        }
    };
    let completed = (|| -> Result<(OwnedFd, u64), String> {
        let t = submit.map_err(|e| format!("STOP submit: {e:?}"))?;
        sh.code_slots.submitted();
        GFX_SUBMITTED.store(t.seq, std::sync::atomic::Ordering::Release);
        if !matches!(sh.q.wait(t.seq, Duration::from_secs(2)), Ok(true))
            || sh.label.read_u64(0) != n || m.dev.new_fault().is_some()
        {
            return Err("STOP GFX12 draw did not complete cleanly".into());
        }
        let fd = sh.q.handle().export_fd().map_err(|e| format!("STOP queue syncobj: {e}"))?;
        Ok((unsafe { OwnedFd::from_raw_fd(fd) }, t.seq))
    })();
    let (fd, point) = match completed {
        Ok(v) => v,
        Err(e) => {
            // An uncertain native submission can still reference these mappings.
            // Dropping the unfinished lease marks the translated device lost.
            std::mem::forget((buf, sync));
            return Err(e);
        }
    };
    let outcome = images::native_wrote(lease, fd, point).map_err(|e| format!("STOP handback: {e}"))?;
    drop((buf, sync));
    if outcome != images::NativeWriteOutcome::Current {
        crate::gpu::exec::lose_device();
        return Err("STOP colour target remapped during guarded handoff".into());
    }
    drop(mapping);
    drop(g);
    let Some(mut scratch) = typed else {
        if let Some(pair) = pair.filter(|_| reverify_every() != 0) {
            let mut pairs = CLEAN_PAIRS.lock();
            let state = pairs.get_or_insert_with(Default::default).entry(pair).or_default();
            state.record_replacement();
        }
        return Ok(format!("auto {}x1, target 0 {base:#x}, {identity}", d.count));
    };
    let changed = match scratch.finish_native() {
        Ok(changed) => changed,
        Err(e) => {
            // The native draw completed and the exact backing is current.
            // A diagnostic-only failure may fall back after restoring the
            // original, except for a byte mismatch or a lost device.
            if e.starts_with("STOP") || crate::gpu::exec::DEVICE_LOST.load(Relaxed) {
                return Err(e);
            }
            scratch.restore_original()?;
            note_skipped(&e);
            super::REPLACED.fetch_add(1, Relaxed);
            return Err(format!("GFX12 verification dropped after native draw: {e}"));
        }
    };
    let note = format!("auto {}x1, target 0 {base:#x}, {changed} bytes changed, {identity}", d.count);
    // A zero-change comparison cannot certify that the shader wrote pixels.
    let clean_pair = if changed > 0 { pair } else { None };
    let replay_original = verify_fill();
    let replacement_draw = (replacement && replay_original && clean_pair.is_some()).then(|| d.clone());
    *PENDING.lock() = Some(Verify { backing_id, scratch, note: note.clone(), clean_pair, replay_original, replacement_draw });
    Ok(note)
}

/// Compare the translated draw after the immediate executor has flushed it.
/// Return true only if the original colour image was restored after a
/// successful sentinel comparison and needs its real translated draw.
pub fn verify_after() -> bool {
    let Some(v) = PENDING.lock().take() else { return false };
    let result = v.scratch.finish_translated(&v.note);
    match result {
        Ok(Comparison::Dropped(why)) => {
            note_skipped(&why);
            true
        }
        Ok(Comparison::Matched(s)) => {
            let certified = if let Some(pair) = v.clean_pair {
                let mut clean = CLEAN_PAIRS.lock();
                let state = clean.get_or_insert_with(Default::default).entry(pair).or_default();
                state.record_match();
                if state.clean <= verify_n() {
                    crate::info!("native gfx verify: shader pair certified {}/{}", state.clean, verify_n());
                } else {
                    crate::info!("native gfx verify: sampled pair matched after {} real replacements", state.replaced);
                }
                state.clean >= verify_n()
            } else {
                false
            };
            crate::info!("native gfx verify: {s}");
            // The sentinel draw has finished and the original target was
            // restored. Execute the same certified draw into that backing
            // before the guest moves on. A pre-submit refusal falls back to
            // the real translated replay in the existing CP verify hook.
            if certified {
                if let Some(draw) = v.replacement_draw {
                    let handled = super::replace_with_expected_backing(draw, Some(v.backing_id));
                    if STOPPED.load(Relaxed) || crate::gpu::exec::DEVICE_LOST.load(Relaxed) {
                        crate::gpu::exec::lose_device();
                        return false;
                    }
                    if handled {
                        return false;
                    }
                }
            }
            v.replay_original
        }
        Err(e) => {
            STOPPED.store(true, Relaxed);
            // A failed translated verification may leave the diagnostic fill
            // in the image. Stop the translated device as well as native work.
            crate::gpu::exec::lose_device();
            crate::info!("native gfx verify: failed: {e}");
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(stage: GraphicsStage) -> StageIn {
        StageIn {
            words: Arc::new(vec![0xbf81_0000]),
            launch: GraphicsLaunch {
                code_base: 0x3000_0000,
                rsrc1: 0x002c_0000,
                rsrc2: 0,
                wave: 64,
                host: NativeGfx::Gfx11,
                stage,
            },
            user: vec![1; 32],
            buffers: vec![Some([0, 0, 1, 0])],
            samplers: Vec::new(),
            images: Vec::new(),
            color_only: true,
            host_images: false,
            writable: Vec::new(),
            globals: Vec::new(),
        }
    }

    #[test]
    fn sampled_verification_repeats_after_eight_successful_replacements() {
        let mut state = PairVerification::default();
        assert!(state.needs_verification(1, 8, false));
        assert!(state.needs_verification(1, 8, true));
        state.record_match();
        for _ in 0..8 {
            assert!(!state.needs_verification(1, 8, false));
            state.record_replacement();
        }
        assert!(state.needs_verification(1, 8, false));
        assert!(!state.needs_verification(1, 8, true));
        assert!(!state.needs_verification(1, 0, false));
        // Failure leaves the sample due, even when more draws complete.
        state.record_replacement();
        assert!(state.needs_verification(1, 8, false));
        // A successful comparison consumes the sample even without a real replay.
        state.record_match();
        assert_eq!(state.replaced, 9);
        assert!(!state.needs_verification(1, 8, false));
        state.record_replacement();
        for _ in 1..8 { state.record_replacement(); }
        assert!(state.needs_verification(1, 8, false));
    }

    #[test]
    fn certificate_launch_mode_checks_hardware_fields() {
        for (value, primitive) in [(0x622c_0082, true), (0x022c_0001, false)] {
            assert!(supported_launch_mode(value, primitive));
            assert!(supported_launch_mode(value ^ 0x3ff, primitive));
            for bit in [10, 11, 12, 20, 21, 22, 23, 24, 25, 26, 27, 31] {
                assert!(!supported_launch_mode(value ^ (1 << bit), primitive), "bit {bit}");
            }
            for bit in [29, 30] {
                assert!(!supported_launch_mode(value ^ (1 << bit), primitive));
            }
        }
    }

    #[test]
    fn certificate_memory_and_provenance_refusals() {
        use rdna::{Enc, asm::{Asm, Src}, analysis::{Plan, Prov}};
        let mut asm = Asm::new();
        asm.mubuf("buffer_load_dword", 0, 0, 0, Src::I(0), 0, false, true);
        let load = rdna::decode_words(&asm.words()).unwrap()[0];
        let mut resources = Plan::default();
        assert!(!direct_memory_class(&[load], &resources));
        resources.inst_res.insert(load.pc, (0, None));
        assert!(direct_memory_class(&[load], &resources));
        let mut offset = load;
        offset.w1 = (offset.w1 & 0x00ff_ffff) | (129 << 24);
        assert!(!direct_memory_class(&[offset], &resources));
        let mut typed = load;
        typed.enc = Enc::Mtbuf;
        assert!(!direct_memory_class(&[typed], &Plan::default()));
        let mut lds = load;
        lds.w0 |= 1 << 16;
        assert!(!direct_memory_class(&[lds], &resources));
        for enc in [Enc::Ds, Enc::Flat, Enc::Global, Enc::Scratch, Enc::Mimg] {
            let mut unsupported = load;
            unsupported.enc = enc;
            assert!(!direct_memory_class(&[unsupported], &resources), "{enc:?}");
        }
        let mut asm = Asm::new();
        asm.mubuf("buffer_store_dword", 0, 0, 0, Src::I(0), 0, false, true);
        let store = rdna::decode_words(&asm.words()).unwrap()[0];
        assert!(!direct_memory_class(&[store], &resources));
        // Actual decoded direct scalar descriptor; mutate only the proven
        // analysis result to exercise rejects otherwise caught by the lift.
        let mut ps = stage(GraphicsStage::Pixel);
        ps.launch.rsrc2 = 8;
        let code = [0xf4201a80, 0xfa000000, 0xbf810000];
        let plan = rdna::reenc::GraphicsPlan::new(&code, ps.launch).unwrap();
        let mut resources = plan.resources().clone();
        assert_eq!(direct_resource_order(&resources, 1).unwrap(), vec![0]);
        let original = resources.resources[0].clone();
        resources.resources[0].dwords[0] = Prov::Const(0);
        assert!(direct_resource_order(&resources, 1).is_err());
        resources.resources[0] = original.clone();
        resources.resources[0].dwords = (1..5).map(Prov::User).collect();
        assert!(direct_resource_order(&resources, 1).is_err());
        resources.resources[0] = original.clone();
        resources.resources.push(original);
        assert!(direct_resource_order(&resources, 2).is_err());
    }

    #[test]
    fn certificate_pixel_rounding_mode_is_fixed() {
        assert!(fixed_float_mode_instruction("v_add_f32", true));
        assert!(fixed_float_mode_instruction("v_cvt_pkrtz_f16_f32", true));
        assert!(!fixed_float_mode_instruction("v_cvt_f16_f32", true));
        assert!(!fixed_float_mode_instruction("v_add_f64", true));
        assert!(fixed_float_mode_instruction("v_add_f64", false));
        assert!(!fixed_float_mode_instruction("s_setreg_b32", false));
        assert!(!fixed_float_mode_instruction("s_getreg_b32", true));
    }

    #[test]
    fn certificate_read_regions_and_physical_aliases() {
        use ::platform::sections::Sec;
        let reads = [(0x10000, Sec::Dmem, 0x2000, 0x3000), (0x10000, Sec::Dmem, 0x4000, 0x5000)];
        assert!(!physical_read_alias(&reads, 0x10000, Some(vec![(Sec::Dmem, 0, 0x8000)])).unwrap());
        assert!(physical_read_alias(&reads, 0x20000, Some(vec![(Sec::Dmem, 0x2800, 0x1000)])).unwrap());
        // A distinct target VA backed by the same physical input bytes.
        assert!(physical_read_alias(&reads, 0x30000, Some(vec![(Sec::Dmem, 0x4000, 0x1000)])).unwrap());
        assert!(!physical_read_alias(&reads, 0x30000, Some(vec![(Sec::Anon, 0x4000, 0x1000)])).unwrap());
        assert!(!physical_read_alias(&reads, 0x30000, None).unwrap());
        let region = crate::mem::Vma {
            start: 0x10000, size: 0x1000, kind: crate::mem::VmaKind::Direct,
            prot: crate::mem::PROT_GPU_READ, phys: 0, mtype: 0, name: String::new(),
            slots: 0, off: 0, born: 0,
        };
        assert!(readable_program_region(&region, 0x11000));
        assert!(!readable_program_region(&region, 0x11001));
    }

    #[test]
    fn certificate_target_dimensions_are_derived_and_bounded() {
        let dims = (63 << 14) | 36;
        let mut draw = DrawIn { regs: vec![], es: stage(GraphicsStage::Primitive), ps: stage(GraphicsStage::Pixel),
            targets: vec![(0, 0x0004_0730, dims, 0x300000000, 0)], depth: false,
            count: 6, instances: 1, index: None, colour_target: None,
            depth_target: None, dcc_meta: 0, meta_idle: true, samples: Vec::new(), sample_slots: Vec::new(), storage: Vec::new(), storage_slots: Vec::new(), depth_clear: None, queued: None };
        assert_eq!(target_dimensions(&draw), Some((64, 37)));
        draw.targets[0].2 = (62 << 14) | 36;
        assert!(target_dimensions(&draw).is_none());
        draw.targets[0].2 = dims | (1 << 28);
        assert!(target_dimensions(&draw).is_none());
        draw.targets[0].2 = dims;
        draw.targets[0].3 = 0;
        assert!(target_dimensions(&draw).is_none());
        draw.targets[0].3 = 0x300000000;
        draw.targets.push((1, 0x0004_0730, dims, 0x300100000, 0));
        assert!(target_dimensions(&draw).is_none());
    }

    #[test]
    fn program_certificate_relocates_only_direct_descriptor_addresses() {
        let mut es = stage(GraphicsStage::Primitive);
        let original = [[0x1234_0000, 0x000c_0004, 3072, 0x0004_a3ac], [0x1234_0100, 0x0004_0004, 3072, 0x0003_8fac]];
        es.user[..8].copy_from_slice(&original.concat());
        es.buffers = original.into_iter().map(Some).collect();
        let order = [0, 1];
        let class = normalize_direct_buffers(&es, &order, 6).unwrap();
        let mut relocated = original;
        relocated[0][0] += 0x1000;
        relocated[1][1] += 1;
        es.user[..8].copy_from_slice(&relocated.concat());
        es.buffers = relocated.into_iter().map(Some).collect();
        assert_eq!(normalize_direct_buffers(&es, &order, 6).unwrap(), class);
        es.user[0] ^= 1;
        assert!(normalize_direct_buffers(&es, &order, 6).is_err());
        es.user[0] ^= 1;
        es.user[1] ^= 1 << 16;
        es.buffers[0].as_mut().unwrap()[1] ^= 1 << 16;
        assert_ne!(normalize_direct_buffers(&es, &order, 6).unwrap(), class);
        es.user[1] ^= 1 << 16;
        es.buffers[0].as_mut().unwrap()[1] ^= 1 << 16;
        es.user[3] ^= 1 << 23;
        es.buffers[0].as_mut().unwrap()[3] ^= 1 << 23;
        assert!(normalize_direct_buffers(&es, &order, 6).is_err());
        es.user[3] ^= 1 << 23;
        es.buffers[0].as_mut().unwrap()[3] ^= 1 << 23;
        es.user[2] = 3073;
        es.buffers[0].as_mut().unwrap()[2] = 3073;
        assert_ne!(normalize_direct_buffers(&es, &order, 6).unwrap(), class);
        es.user[2] = 5;
        es.buffers[0].as_mut().unwrap()[2] = 5;
        assert!(normalize_direct_buffers(&es, &order, 6).is_err());
    }

    #[test]
    fn direct_buffer_certificate_uses_decoded_descriptor_provenance() {
        let mut ps = stage(GraphicsStage::Pixel);
        // s_buffer_load_dword vcc_lo, s[0:3], 0; s_endpgm.
        ps.words = Arc::new(vec![0xf4201a80, 0xfa000000, 0xbf810000]);
        ps.launch.rsrc2 = 8;
        let raw = [0x1200_0000, 0x0010_0004, 1, 0x0004_dfac];
        ps.user[..4].copy_from_slice(&raw);
        ps.buffers = vec![Some(raw)];
        assert_eq!(direct_buffer_class(&ps, 1, 1).unwrap(), vec![[0, 0x0010_0000, 1, 0x0004_dfac]]);
        for oob in [1, 2] {
            ps.user[3] = raw[3] | (oob << 28);
            ps.buffers[0].as_mut().unwrap()[3] = ps.user[3];
            assert!(direct_buffer_class(&ps, 1, 1).is_err());
        }
        ps.user[3] = raw[3] | (3 << 28);
        ps.buffers[0].as_mut().unwrap()[3] = ps.user[3];
        assert!(direct_buffer_class(&ps, 1, 1).is_err());
        ps.user[1] &= 0xffff;
        ps.buffers[0].as_mut().unwrap()[1] = ps.user[1];
        ps.user[3] = raw[3];
        ps.buffers[0].as_mut().unwrap()[3] = ps.user[3];
        assert!(direct_buffer_class(&ps, 1, 1).is_err());
        ps.user[..4].copy_from_slice(&raw);
        ps.buffers[0] = Some(raw);
        ps.launch.rsrc2 = 16;
        assert!(direct_buffer_class(&ps, 1, 1).is_err());
        ps.launch.rsrc2 = 8;
        // A different program at the same launch address cannot reuse the
        // descriptor provenance; a scalar-pointer load is unqualified.
        ps.words = Arc::new(vec![0xf4001a80, 0xfa000000, 0xbf810000]);
        assert!(direct_buffer_class(&ps, 1, 1).is_err());
    }

    #[test]
    fn program_certificate_rejects_invalid_and_overlapping_buffer_ranges() {
        assert_eq!(disjoint_program_read(0x1000, 0x1000, 0x2000, 0x3000).unwrap(), 0x2000);
        assert_eq!(disjoint_program_read(0x3000, 64, 0x2000, 0x3000).unwrap(), 0x3040);
        assert!(disjoint_program_read(0x1fff, 2, 0x2000, 0x3000).is_err());
        assert!(disjoint_program_read(0x2fff, 2, 0x2000, 0x3000).is_err());
        assert!(disjoint_program_read(0, 64, 0x2000, 0x3000).is_err());
        assert!(disjoint_program_read(0x1000, 0, 0x2000, 0x3000).is_err());
        assert!(disjoint_program_read(u64::MAX - 4, 8, 0x2000, 0x3000).is_err());
    }

    #[test]
    fn program_certificate_compares_every_effective_register_except_checked_relocations() {
        let regs = reemit::parse_regset(include_str!("../../../../backend-amd/tests/data/des-2809-regset15.txt"), 15).unwrap();
        let mut es_class = vec![0, 0x000c_0000, 3072, 0x0004_a3ac, 0, 0x0004_0000, 3072, 0x0003_8fac];
        let mut ring = attr_ring_descriptor(0, 0xa80000);
        ring[1] |= 16 << 16;
        es_class.extend(ring);
        let ps_class = vec![0, 0x0010_0000, 1, 0x0004_dfac];
        let target = ColorTarget { va: 0, width: 1920, height: 540, layout: ColorLayout::Linear };
        let es = Program { va: 0, rsrc1: 0x622c_0083, rsrc2: 0x0003_0018, user: es_class };
        let ps = Program { va: 0, rsrc1: 0x022c_0001, rsrc2: 8, user: ps_class };
        let too_large_es = Program { rsrc1: (es.rsrc1 & !0x3f) | 4, ..es.clone() };
        let too_large_ps = Program { rsrc1: (ps.rsrc1 & !0x3f) | 3, ..ps.clone() };
        assert!(preallocated_state(&regs, target, &too_large_es, &ps, 280, 412, 6).is_err());
        assert!(preallocated_state(&regs, target, &es, &too_large_ps, 280, 412, 6).is_err());
        let canonical = preallocated_state(&regs, target, &es, &ps, 280, 412, 6).unwrap();
        let draw = DrawIn { regs, es: stage(GraphicsStage::Primitive), ps: stage(GraphicsStage::Pixel),
            targets: vec![(0, 0x0004_0730, 0, 0x3825_e0000, 0)], depth: false, count: 6, instances: 1, index: None, colour_target: None,
            depth_target: None, dcc_meta: 0, meta_idle: true, samples: Vec::new(), sample_slots: Vec::new(), storage: Vec::new(), storage_slots: Vec::new(), depth_clear: None, queued: None };
        let mut key = CodePair::new(&draw, false);
        key.regs = canonical.regs.iter().map(|(&a, &v)| (a, v)).collect();
        let mut actual = canonical;
        for addr in [0x28c60, 0x28e40, 0xb224, 0xb020, 0xb230, 0xb240, 0xb030, 0xb250] {
            actual.regs.insert(addr, 0x1234);
        }
        for addr in [0xb234, 0xb244, 0xb034, 0xb254] { *actual.regs.get_mut(&addr).unwrap() |= 4; }
        assert!(check_program_state(&key, &actual).is_ok());
        *actual.regs.get_mut(&0xb234).unwrap() ^= 1 << 16;
        assert!(check_program_state(&key, &actual).is_err());
        *actual.regs.get_mut(&0xb234).unwrap() ^= 1 << 16;
        *actual.regs.get_mut(&0x28440).unwrap() ^= 1;
        assert!(check_program_state(&key, &actual).is_err());
    }

    #[test]
    fn replacement_verification_identity_includes_current_draw_inputs() {
        let mut draw = DrawIn {
            regs: vec![(0x2843c, 0x3f80_0000)],
            es: stage(GraphicsStage::Primitive),
            ps: stage(GraphicsStage::Pixel),
            targets: vec![(0, 0x0004_0730, 0, 0x3825_e0000, 0)],
            depth: false,
            count: 6,
            instances: 1,
            index: None,
            colour_target: None,
            depth_target: None,
            dcc_meta: 0,
            meta_idle: true,
            samples: Vec::new(),
            sample_slots: Vec::new(),
            storage: Vec::new(),
            storage_slots: Vec::new(),
            depth_clear: None,
            queued: None,
        };
        let key = CodePair::new(&draw, false);
        assert!(key == CodePair::new(&draw, false));
        assert!(key != CodePair::new(&draw, true));
        draw.count = 4;
        assert!(key != CodePair::new(&draw, false));
        draw.count = 6;
        draw.ps.user[0] = 2;
        assert!(key != CodePair::new(&draw, false));
        draw.ps.user[0] = 1;
        draw.regs[0].1 = 0x4000_0000;
        assert!(key != CodePair::new(&draw, false));
        draw.regs[0].1 = 0x3f80_0000;
        draw.targets[0].3 += 0x1000;
        assert!(key != CodePair::new(&draw, false));
        draw.targets[0].3 -= 0x1000;
        draw.es.buffers[0] = Some([1, 0, 1, 0]);
        assert!(key != CodePair::new(&draw, false));
        draw.es.buffers[0] = Some([0, 0, 1, 0]);
        draw.es.launch.rsrc1 ^= 1;
        assert!(key != CodePair::new(&draw, false));
        draw.es.launch.rsrc1 ^= 1;
        draw.es.words = Arc::new(vec![0xbf80_0000]);
        assert!(key != CodePair::new(&draw, false));
    }
}
