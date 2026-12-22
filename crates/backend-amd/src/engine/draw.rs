//! Native draws in the standalone backend (overhaul, NATIVEC A2–A5).
//!
//! The guest's register state at the draw goes to the host through `regmap` unchanged, render
//! targets and depth included: memory is native-owned (only the host GPU touches it), so the
//! guest's addresses, swizzle modes and metadata stay self-consistent. The backend adds what it
//! owns: the lifted ES (NGG primitive) and PS programs, their user data with the attribute ring,
//! and the graphics preamble. One PM4 sequence per draw on the graphics lane.
use std::sync::Arc;
use super::*;
use crate::pm4::gfx::{attr_ring_bytes, attr_ring_descriptor, preamble_gfx11, Gfx12Rings};
use crate::pm4::reemit;
use crate::pm4::gfx12_state::{self, ColorLayout, ColorTarget, PreallocatedPieceContext, PreallocatedPieceDraw};
use crate::program::graphics;
use guest_gpu::ir::Draw;
use rdna::reenc::{GraphicsLaunch, GraphicsPlan, GraphicsStage};

/// Graphics resources the backend owns: the attribute ring, and prepared stages by their exact
/// inputs (stage, code, launch, descriptor words, store key registers).
#[derive(Default)]
pub(super) struct Gfx {
    ring: OnceLock<Result<GpuBuf, String>>,
    gfx12: OnceLock<Result<Gfx12Backing, String>>,
    gfx12_colours: Mutex<HashMap<Gfx12ColourKey, Gfx12ColourShadow>>,
    stages: Mutex<HashMap<StageKey, Result<Stage, String>>>,
    /// The same, for stages whose views read a written native shadow (prepared through the
    /// host image table instead of in place): kept apart so the plain key's in-place stage
    /// stays valid once the shadow goes back.
    shadowed_stages: Mutex<HashMap<StageKey, Result<Stage, String>>>,
    pub(super) draws: AtomicU64,
    /// Draws completed as no-ops (no effect: R2 23:23).
    pub(super) no_ops: AtomicU64,
    /// Converted and admitted guest graphics state, memoized (the per-draw conversion was the
    /// largest share of a draw's CPU time).
    states: Mutex<reemit::StateCache>,
    /// Stage programs by launch; current while their words are the guest's (`stage_program`).
    programs: Mutex<HashMap<draw_run::Launch, Arc<StageProgram>>>,
    next_program: AtomicU64,
    /// gfx11 stages by what their descriptors mean to the code: ones that only moved find them.
    classes: Mutex<HashMap<ClassKey, Result<Stage, String>>>,
    /// The pixel program of draws whose pixel stage the hardware leaves out (wave32, wave64).
    noop_ps: [OnceLock<Result<Stage, String>>; 2],
    /// Draws whose PS reads its images through a host image table.
    pub(super) table_draws: AtomicU64,
    /// Draw progress probe (DS_NATIVE_DRAW_PROBE=1): each draw's number written at its end.
    probe: OnceLock<Option<GpuBuf>>,
}

thread_local! {
    /// DS_NATIVE_DRAW_LOG=display: the current draw's PS resource line.
    static LAST_PS: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// LAST_PS's code and descriptors (not its texel samples), for the display log's dedupe.
    static LAST_PS_KEY: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The probe's monitor: issued draws and their descriptions, the probe's CPU address.
static ISSUED: AtomicU64 = AtomicU64::new(0);
static RECENT: Mutex<std::collections::VecDeque<(u64, String)>> = Mutex::new(std::collections::VecDeque::new());

fn probe_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_DRAW_PROBE").as_deref() == Ok("1"))
}

/// Watches the probe: when the GPU's completed draw number stops short of the issued ones for
/// 1.5 s, names the first draw not completed.
fn monitor(cpu: usize) {
    std::thread::Builder::new().name("native-draw-probe".into()).spawn(move || {
        let mut last = (0u64, Instant::now());
        let mut said = 0u64;
        loop {
            std::thread::sleep(Duration::from_millis(250));
            // SAFETY: the probe buffer lives as long as the backend (the process).
            let done = unsafe { std::ptr::read_volatile(cpu as *const u32) } as u64;
            let issued = ISSUED.load(Ordering::Relaxed);
            if done != last.0 {
                last = (done, Instant::now());
            }
            if issued > done && last.1.elapsed() > Duration::from_millis(1500) && said != done + 1 {
                said = done + 1;
                let recent = RECENT.lock().unwrap();
                let what = recent.iter().find(|(n, _)| *n == done + 1).map_or("(not recorded)".to_string(), |(_, d)| d.clone());
                eprintln!("native draw probe: GPU stuck after draw {done} of {issued} issued; first incomplete draw {}: {what}", done + 1);
            }
        }
    }).ok();
}

type StageKey = (u8, u64, u64, u32, u32, u8, bool, Vec<Option<Vec<u32>>>, Vec<(u32, u32)>);

/// A guest graphics program as analysed for one launch. `id` names these words at this address:
/// code replaced there gets another, so nothing made from the old words is found again.
pub(super) struct StageProgram {
    id: u64,
    words: Arc<[u32]>,
    plan: Result<StagePlan, String>,
}

struct StagePlan {
    plan: GraphicsPlan<'static>,
    scalar_loads: Option<Vec<ScalarLoad>>,
    /// No instruction that stores to memory, as far as every one of them is known.
    stores_nothing: bool,
}

impl StagePlan {
    fn new(words: &[u32], launch: GraphicsLaunch) -> Result<Self, String> {
        let plan = GraphicsPlan::from_owned(words.to_vec(), launch).map_err(|e| e.0)?;
        let code = plan.code();
        let stores_nothing = !code.is_empty() && !rdna::translate::writes_memory(code)
            && code.iter().all(|i| i.name().is_some_and(|name| !name.contains("_store") && !name.contains("_atomic")))
            && plan.resources().resources.iter().all(|resource| !resource.written);
        Ok(Self { scalar_loads: scalar_read_uses(plan.resources(), code), stores_nothing, plan })
    }
}

/// (program id, `graphics_descriptor_class`, the store's key registers).
type ClassKey = (u64, Vec<u32>, Vec<(u32, u32)>);

/// `DS_NATIVE_STAGE_CLASS=1`: a stage whose descriptors only moved is not prepared again.
fn stage_class_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_STAGE_CLASS").as_deref() == Ok("1"))
}

/// A draw as list items: one of its own, or words to go on with the draw's before it.
pub(super) enum Drawn {
    Item(Item),
    Repeat(Vec<u32>),
}

#[derive(Clone)]
pub(super) struct Stage {
    va: u64,
    vgprs: u32,
    bytes: u32,
    ring: Option<crate::program::AttributeRing>,
    table: Option<PsTable>,
}

/// A PS reading its images through a host image table (views it cannot use in place).
#[derive(Clone)]
struct PsTable {
    /// The table pointer's user SGPR pair and the host's user SGPR count.
    user_sgpr: u16,
    host_user: u16,
    slots: usize,
    /// (slot, guest T#, written) of each image.
    views: Vec<(usize, [u32; 8], bool)>,
}

struct Gfx12Backing {
    ring: GpuBuf,
    rings: Gfx12Rings,
    table: GpuBuf,
    label: GpuBuf,
    ring_desc: [u32; 4],
}

impl Gfx12Backing {
    fn new(dev: &Arc<Device>) -> Result<Self, String> {
        let rings = Gfx12Rings::new(dev.info.num_se)
            .ok_or_else(|| format!("GFX12 ring layout cannot cover {} shader engines", dev.info.num_se))?;
        let ring = GpuBuf::new(dev, rings.size().next_multiple_of(1 << 20), false, false)?;
        let table = GpuBuf::shader_data(dev, 4096, true)?;
        let label = GpuBuf::with(dev, 4096, false, false, true)?;
        // Matches the descriptor used by the calibrated GFX12 preallocated piece.
        let ring_desc = attr_ring_descriptor(ring.va, rings.size() as u32);
        let bytes: Vec<_> = ring_desc.into_iter().flat_map(u32::to_le_bytes).collect();
        table.write(0xa0, &bytes);
        label.write(0, &0u32.to_le_bytes());
        Ok(Self { ring, rings, table, label, ring_desc })
    }
}

/// Owned scanout-input storage, retained through every draw and sample using it.
struct Gfx12ColourShadow {
    buffer: GpuBuf,
    rendered: bool,
    logged_sample: bool,
}

type Gfx12ColourKey = (u64, u32, u32, u64);

fn gfx12_colour_key(colour: crate::native_images::attachments::ColorRegs) -> Option<(Gfx12ColourKey, ColorLayout)> {
    let width = (colour.attrib2 >> 14 & 0x3fff) + 1;
    let height = (colour.attrib2 & 0x3fff) + 1;
    let info = colour.info & !(1 << 28);
    let (bytes, layout) = match (info, info >> 2 & 31, info >> 8 & 7) {
        (0x0004_0730, _, _) => (8, ColorLayout::Linear),
        (_, 10, 0 | 6) if info & 3 == 0 => (4, ColorLayout::LinearColour {
            info: 10 | (info & 0x0007_9f00), bytes: 4,
        }),
        _ => return None,
    };
    // The raster and sampler can share these aligned, single-plane rows.
    // Guest tiled data and compression metadata never become the host CB.
    (colour.base != 0 && colour.view == 0 && colour.attrib & (31 << 12) == 0
        && colour.attrib2 >> 28 == 0 && colour.attrib3 & 0x1fff == 0
        && (u64::from(width) * bytes) % 256 == 0
        && (colour.dcc_base != 0 || colour.info & (1 << 28) != 0 || colour.attrib3 >> 14 & 31 != 0))
        .then_some(((colour.base, width, height, bytes), layout))
}

fn gfx12_linear_target(read: &dyn Fn(u32) -> u32, slot: u32, is_display: impl Fn(u64) -> bool) -> Result<ColorTarget, String> {
    let colour = color_regs(read, slot);
    let guest_info = colour.info;
    if guest_info & (1 << 28) != 0 || colour.dcc_base != 0 {
        return Err("GFX12 DCC colour draw quarantined".into());
    }
    let va = colour.base;
    let dims = colour.attrib2;
    if va == 0 {
        return Err("GFX12 colour target has no backing".into());
    }
    let display = is_display(va);
    if !display && colour.attrib3 >> 14 & 31 != 0 {
        return Err("tiled target, no private layout".into());
    }
    let layout = if display && guest_info >> 2 & 31 == 9 && (guest_info >> 8) & 7 == 0 {
        ColorLayout::LinearRgb10
    } else if guest_info == 0x0004_0730 {
        ColorLayout::Linear
    } else {
        let format = guest_info >> 2 & 31;
        let bytes = match format {
            1 => 1,
            2 | 3 | 16..=19 => 2,
            4..=10 => 4,
            11 | 12 => 8,
            14 => 16,
            _ => return Err("GFX12 colour target element size is unknown".into()),
        };
        let info = format | (guest_info & 0x0007_9f00);
        ColorLayout::LinearColour { info, bytes }
    };
    Ok(ColorTarget { va, width: (dims >> 14 & 0x3fff) + 1, height: (dims & 0x3fff) + 1, layout })
}

/// What an indirect draw's CP reads: its argument records and the count word, if any.
fn indirect_reads(indirect: &gfx12_state::BringupIndirect) -> Vec<(u64, u64)> {
    let indexed_bytes = 20; // the larger record (DRAW_INDEX_INDIRECT): exact size is not needed here
    match &indirect.multi {
        None => vec![(indirect.args, indexed_bytes)],
        Some(m) => {
            let mut r = vec![(indirect.args, u64::from(m.stride) * u64::from(m.max_count.saturating_sub(1)) + indexed_bytes)];
            if m.count_address != 0 {
                r.push((m.count_address, 4));
            }
            r
        }
    }
}

/// A register in the draw's dense copies (context, SH, UCONFIG); 0 for any other.
fn dense_register(dense: &[[u32; 0x400]; 3], a: u32) -> u32 {
    let (k, base, words) = match a {
        0x28000..0x29000 => (0, 0x28000, 0x400),
        0xB000..0xB800 => (1, 0xB000, 0x200),
        0x30000..0x31000 => (2, 0x30000, 0x400),
        _ => return 0,
    };
    let i = ((a - base) / 4) as usize;
    if i < words { dense[k][i] } else { 0 }
}

/// The draw packet of a gfx11 draw whose state is set. For an indirect one the CP reads the counts
/// from the guest's arguments (ES user data sits at the same host registers as the guest's, so the
/// base-vertex/instance locations carry over).
fn emit_draw_gfx11(ib: &mut crate::pm4::Ib, indirect: Option<&gfx12_state::BringupIndirect>, index: Option<(u64, u32, u32)>, count: u32, instances: u32, es_user: usize) {
    match (indirect, index) {
        (Some(indirect), _) => indirect.emit(ib, index, es_user),
        (None, Some((va, max, size))) => ib.draw_indexed(va, max, count, size, instances),
        (None, None) => ib.draw_auto(count, instances),
    }
}

/// SH bank indices of the stage registers: (PGM_LO, RSRC1, USER_DATA_0).
const ES: (usize, usize, usize) = (0xC8, 0x8A, 0x8C);
const PS: (usize, usize, usize) = (0x08, 0x0A, 0x0C);

impl NativeBackend {
    pub(super) fn draw(&self, list: &WorkList, work: &guest_gpu::worklist::Work, draw: Draw, lane: sync::QueueId) -> Result<(Drawn, super::Access), String> {
        let at = work.node.source.address;
        let state = work.state;
        let control = *list.control(state);
        let mut indirect = None;
        let (count, index) = match draw {
            Draw::Auto { count } => (count, None),
            Draw::Indexed { count, address } => (count, Some((address, control.index_count))),
            Draw::IndexOffset { count, first } => {
                let size = index_size(list.register(state, Bank::Uconfig, guest_gpu::opcodes::REG_VGT_INDEX_TYPE as usize))?;
                (count, Some((control.index_base + first as u64 * size as u64, control.index_count.saturating_sub(first))))
            }
            Draw::Indirect { indexed, offset, locations } => {
                let args = control.draw_indirect_base.checked_add(u64::from(offset)).ok_or("indirect draw base overflow")?;
                if args & 3 != 0 || !self.queues.vm().gpu_live(args, Draw::record_bytes(indexed)) {
                    return Err(format!("{at:#x}: indirect draw arguments are outside live VM or unaligned"));
                }
                indirect = Some(gfx12_state::BringupIndirect { args, locations, multi: None });
                (1, indexed.then_some((control.index_base, control.index_count)))
            }
            Draw::IndirectMulti { indexed, offset, locations, draw_index, max_count, count_address, stride } => {
                if max_count == 0 {
                    return Err(format!("{at:#x}: empty indirect multi-draw"));
                }
                let args = control.draw_indirect_base.checked_add(u64::from(offset)).ok_or("indirect draw base overflow")?;
                let range = u64::from(stride) * u64::from(max_count - 1) + Draw::record_bytes(indexed);
                if (args | u64::from(stride)) & 3 != 0 || !self.queues.vm().gpu_live(args, range)
                    || count_address.is_some_and(|va| va & 3 != 0 || !self.queues.vm().gpu_live(va, 4))
                {
                    return Err(format!("{at:#x}: indirect multi-draw arguments are outside live VM or unaligned"));
                }
                let multi = gfx12_state::BringupIndirectMulti {
                    draw_index: draw_index.register(0).map(|(register, _)| register),
                    max_count, count_address: count_address.unwrap_or(0), stride,
                };
                indirect = Some(gfx12_state::BringupIndirect { args, locations, multi: Some(multi) });
                (1, indexed.then_some((control.index_base, control.index_count)))
            }

            Draw::MultiAuto | Draw::MultiInstanced => return Err(format!("{at:#x}: multi-draw packet")),
        };
        if count == 0 {
            return Err(format!("{at:#x}: empty draw"));
        }
        // Hang guard D4: the index buffer the draw fetches must be live in the VM.
        let mut native_index = None;
        if let Some((va, max)) = index {
            let size = index_size(list.register(state, Bank::Uconfig, guest_gpu::opcodes::REG_VGT_INDEX_TYPE as usize))?;
            let max = if indirect.is_some() { max } else { max.max(count) };
            let bytes = u64::from(max) * u64::from(size);
            if indirect.is_some() && bytes == 0 {
                return Err(format!("{at:#x}: indirect indexed draw has no index range"));
            }
            if let Some((a, n)) = outside_vm(&[(va, bytes)], |a, n| self.queues.vm().gpu_live(a, n)) {
                if !self.gfx.is_gfx12() || indirect.is_some() {
                    return Err(format!("{at:#x}: index buffer {a:#x}+{n:#x} is outside the live GPU VM (hang guard)"));
                }
                gfx12_state::warn_bringup("unbacked index buffer, using auto indices".into());
            } else {
                native_index = Some((va, max, size));
            }
        }
        // The guest's graphics registers at the draw (nonzero only): context, graphics SH (below
        // the compute registers) and UCONFIG.
        let t_start = Instant::now();
        let mut regs: Vec<(u32, u32)> = Vec::with_capacity(512);
        // Dense copies for `read` (it is called many times a draw): context, SH, UCONFIG.
        let mut dense = [[0u32; 0x400]; 3];
        for (k, (bank, base, words)) in [(Bank::Context, 0x28000u32, 0x400usize), (Bank::Shader, 0xB000, 0x200), (Bank::Uconfig, 0x30000, 0x400)].into_iter().enumerate() {
            let mut group = [0u32; guest_gpu::worklist::GROUP_WORDS];
            for g in 0..words / guest_gpu::worklist::GROUP_WORDS {
                list.copy_register_group(state, bank, g, &mut group);
                dense[k][g * guest_gpu::worklist::GROUP_WORDS..][..group.len()].copy_from_slice(&group);
                for (i, &v) in group.iter().enumerate() {
                    if v != 0 {
                        regs.push((base + 4 * (g * guest_gpu::worklist::GROUP_WORDS + i) as u32, v));
                    }
                }
            }
        }
        super::time("draw: registers", t_start.elapsed());
        let instances = control.num_instances.max(1);
        let kind = draw_run::Kind {
            locations: indirect.as_ref().map(|i| (i.locations, i.multi.as_ref().and_then(|m| m.draw_index))),
            instances,
            checked_count: if self.gfx.is_gfx12() && indirect.is_none() { count } else { 0 },
        };
        // The draw before again, but for its packet: the state stands on the ring as that one left it.
        match draw_run::repeats(&kind, &dense) {
            Some(draw_run::Outcome::Drawn { es_user, mut access }) => {
                let mut ib = crate::pm4::Ib::new(self.gfx.is_gfx12());
                if self.gfx.is_gfx12() {
                    let backing = self.graphics.gfx12.get().and_then(|b| b.as_ref().ok()).ok_or("GFX12 repeat without its backing")?;
                    let label = u32::try_from(self.graphics.draws.load(Ordering::Relaxed) + 1).map_err(|_| "GFX12 draw sequence exhausted")?;
                    gfx12_state::encode_repeat(&mut ib, indirect.as_ref(), native_index, count, instances, es_user, backing.label.va, label);
                    self.graphics.draws.fetch_add(1, Ordering::Relaxed);
                } else {
                    emit_draw_gfx11(&mut ib, indirect.as_ref(), native_index, count, instances, es_user);
                    self.end_draw_gfx11(&mut ib);
                    access.reads = Some(indirect.as_ref().map_or_else(Vec::new, indirect_reads));
                }
                super::time("draw: repeated", t_start.elapsed());
                return Ok((Drawn::Repeat(ib.w), access));
            }
            Some(draw_run::Outcome::NoEffect(access)) => {
                self.graphics.no_ops.fetch_add(1, Ordering::Relaxed);
                return Ok((Drawn::Item(Item::Raw(Vec::new())), access));
            }
            Some(draw_run::Outcome::Refused(first, why)) => {
                super::time("draw: refusal repeated", t_start.elapsed());
                return Err(draw_run::refusal_at(first, &why, at));
            }
            None => {}
        }
        let drawn = self.draw_new(list, work, control, &dense, &regs, (count, index, native_index, indirect), lane);
        draw_run::note(kind, &dense, match &drawn {
            Ok((_, _, None)) => None,
            Ok((_, access, Some(outcome))) => Some(match outcome {
                Some(es_user) => draw_run::Outcome::Drawn { es_user: *es_user, access: access.clone() },
                None => draw_run::Outcome::NoEffect(access.clone()),
            }),
            Err(why) => Some(draw_run::Outcome::Refused(at, why.clone())),
        });
        drawn.map(|(item, access, _)| (Drawn::Item(item), access))
    }

    /// A draw prepared by itself. The last value: what a repeat of it needs (None: not to be
    /// repeated; Some(None): it has no effect; Some(Some(n)): its ES user SGPRs).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn draw_new(&self, list: &WorkList, work: &guest_gpu::worklist::Work, control: guest_gpu::registers::ControlState, dense: &[[u32; 0x400]; 3], regs: &[(u32, u32)],
        (count, index, native_index, indirect): (u32, Option<(u64, u32)>, Option<(u64, u32, u32)>, Option<gfx12_state::BringupIndirect>),
        lane: sync::QueueId) -> Result<(Item, super::Access, Option<Option<usize>>), String> {
        let at = work.node.source.address;
        let state = work.state;
        let read = |a: u32| dense_register(dense, a);
        let sh = |i: usize| list.register(state, Bank::Shader, i);
        if fixed_draw_has_no_effect(&read) {
            let stage_writes = self.no_attachment_draw_writes(&sh, &read);
            if empty_storage_writes(stage_writes.as_deref()) {
                self.graphics.no_ops.fetch_add(1, Ordering::Relaxed);
                return Ok((Item::Raw(Vec::new()), Access { reads: Some(Vec::new()), writes: stage_writes }, Some(None)));
            }
        }
        if !self.gfx.is_gfx12() {
            if let Some(why) = target_refusal(&read, |a, n| self.queues.vm().gpu_live(a, n)) {
                return Err(format!("{at:#x}: {why} (hang guard)"));
            }
        }
        if self.gfx.is_gfx12() {
            if lane != sync::QueueId(0) {
                return Err(format!("{at:#x}: graphics packet on a compute queue"));
            }
            if work.node.predicated() {
                gfx12_state::warn_bringup("draw predication approximated as enabled".into());
            }
            if control.num_instances > 1 {
                gfx12_state::warn_bringup("instanced draw uses bring-up shader ABI".into());
            }
            let result = self.draw_gfx12(regs, &read, &sh, count, control.num_instances.max(1), native_index, indirect);
            let base = u64::from(read(0x28c60)) << 8 | u64::from(read(0x28e40) & 0xff) << 40;
            static LOG_DISPLAY: OnceLock<bool> = OnceLock::new();
            if *LOG_DISPLAY.get_or_init(|| std::env::var("DS_NATIVE_DRAW_LOG").as_deref() == Ok("display"))
                && self.host.is_display_buffer(base)
            {
                let code = |i| u64::from(sh(i)) << 8 | u64::from(sh(i + 1) & 0xff) << 40;
                let (es, ps) = (code(ES.0), code(PS.0));
                let outcome = result.as_ref().err().map_or("emitted", String::as_str);
                let shape = read(0x28ec0);
                // Keep room for title and attract passes after the repeated startup draws.
                static DISPLAY_LOGGED: OnceLock<Mutex<std::collections::HashSet<(u64, u64, u64, u32, u32, String)>>> = OnceLock::new();
                let mut seen = DISPLAY_LOGGED.get_or_init(Default::default).lock().unwrap();
                if seen.len() < 128 && seen.insert((base, es, ps, shape, count, outcome.into())) {
                    let words: Vec<_> = [0x28040, 0x28044, 0x28238, 0x2823c, 0x286cc, 0x286d0, 0x286d8,
                        0x28714, 0x28800, 0x28808, 0x28c70, 0x28c78, 0x28ec0, 0x28ee0, 0x30908]
                        .into_iter().map(|reg| format!("{reg:x}={:x}", read(reg))).collect();
                    eprintln!("gfx1201 display draw at {at:#x} dst {base:#x} ES {es:#x} PS {ps:#x} count {count}: {outcome} ({})", words.join(" "));
                }
            }
            return result.map_err(|why| format!("{at:#x}: {why}"));
        }
        let gs_wave = if read(0x28B54) & 1 << 22 != 0 { 32 } else { 64 };
        let ps_wave = if read(0x286D8) & 1 << 15 != 0 { 32 } else { 64 };
        let t0 = Instant::now();
        let es = self.gfx_stage(GraphicsStage::Primitive, ES, gs_wave, &sh, &read, None).map_err(|e| format!("{at:#x}: ES: {e}"))?;
        super::time("draw: ES stage", t0.elapsed());
        let t0 = Instant::now();
        let noop_ps = self.noop_ps(ps_wave, &sh, &read);
        let ps = match &noop_ps {
            Some(stage) => (Some(Vec::new()), stage.clone()),
            None => self.gfx_stage(GraphicsStage::Pixel, PS, ps_wave, &sh, &read, None).map_err(|e| format!("{at:#x}: PS: {e}"))?,
        };
        super::time("draw: PS stage", t0.elapsed());
        let t_state = Instant::now();
        let ring = self.graphics.ring.get_or_init(|| GpuBuf::new(&self.dev, attr_ring_bytes(self.dev.info.num_se), false, false)).as_ref().map_err(|e| format!("attribute ring: {e}"))?;

        let granule = |v: u32, wave: u8| (v.max(1) - 1) / if wave == 32 { 8 } else { 4 };
        let user_sgprs = |rsrc2: u32, n: u32| (rsrc2 & !(0x3e | 1 << 27)) | (n & 31) << 1 | (n >> 5 & 1) << 27;
        let stage_user = |(_, rsrc, user): (usize, usize, usize)| {
            let rsrc2 = sh(rsrc + 1);
            let n = (((rsrc2 >> 1) & 31) | ((rsrc2 >> 27) & 1) << 5) as usize;
            ((0..n).map(|i| sh(user + i)).collect::<Vec<u32>>(), sh(rsrc), rsrc2)
        };
        let (mut es_user, es_rsrc1, mut es_rsrc2) = stage_user(ES);
        if let Some(r) = es.1.ring {
            es_user.resize(r.user_sgpr as usize, 0);
            let mut d = attr_ring_descriptor(ring.va, attr_ring_bytes(self.dev.info.num_se) as u32);
            d[1] |= (r.param_exports * 16) << 16;
            es_user.extend_from_slice(&d);
            es_rsrc2 = user_sgprs(es_rsrc2, r.host_user_sgprs);
        }
        let (mut ps_user, ps_rsrc1, mut ps_rsrc2) = stage_user(PS);
        if noop_ps.is_some() {
            ps_user.clear();
            ps_rsrc2 = user_sgprs(ps_rsrc2, 0);
        }
        if let Some(t) = &ps.1.table {
            let t0 = Instant::now();
            let va = draw_run::table(&t.views, t.slots, None, || self.table_for(&t.views, t.slots).map(|t| t.0)).map_err(|e| format!("{at:#x}: PS image table: {e}"))?;
            super::time("draw: PS image table", t0.elapsed());
            ps_user.resize(t.user_sgpr as usize, 0);
            ps_user.extend_from_slice(&[va as u32, (va >> 32) as u32]);
            ps_rsrc2 = user_sgprs(ps_rsrc2, u32::from(t.host_user));
            self.graphics.table_draws.fetch_add(1, Ordering::Relaxed);
        }

        // DB_RENDER_CONTROL depth/stencil clear, copy or RESUMMARIZE: a depth-metadata pass. With no
        // native depth yet it has nothing to do (run with the bits stripped, title draw 13 with its
        // six leftover colour targets hung the GFX ring).
        match depth_pass(read(0x28000)) {
            DepthPass::Draw => {}
            // HTILE is off for native depth: rebuilding it has nothing to do.
            DepthPass::Resummarize => return Ok((Item::Raw(Vec::new()), super::Access { reads: Some(Vec::new()), writes: Some(Vec::new()) }, None)),
            DepthPass::NeedsHtile(bits) => return Err(format!("{at:#x}: depth metadata pass (DB_RENDER_CONTROL {bits:#x}; no native depth yet)")),
        }
        // (First picture, MAIN 19:5x: no hang above all.) The admission the in-process replace
        // path proved, and its overlay: colour targets at their guest addresses with the guest
        // swizzle but no DCC/CMASK/FMASK. Conversion and admission are memoized (StateCache).
        let t0 = Instant::now();
        let mut s = self.graphics.states.lock().unwrap().convert(regs).map_err(|e| format!("{at:#x}: state: {e}"))?;
        super::time("draw: state convert", t0.elapsed());
        let t0 = Instant::now();
        // Only the targets the PS really writes (R2 21:30: an export-free PS with CB_TARGET_MASK
        // all ones over six aliased targets hung the GFX ring and forced a MODE2 reset).
        let effective = effective_target_mask(read(0x28238), read(0x2823c), read(0x28714));
        let mut targets = [None; 8];
        for (i, t) in targets.iter_mut().enumerate() {
            if (effective >> (4 * i)) & 15 == 0 {
                continue;
            }
            let r = 0x3c * i as u32;
            let info = read(0x28c70 + r);
            let base = (read(0x28c60 + r) as u64) << 8 | (read(0x28e40 + 4 * i as u32) as u64 & 0xff) << 40;
            if (info >> 2) & 0x1f != 0 && base != 0 {
                let mut attrib3 = s.regs.get(&(0x28ee0 + 4 * i as u32)).copied().unwrap_or(0);
                // Display buffers are read by the presenter, linearly: render them linear.
                if self.host.is_display_buffer(base) {
                    attrib3 &= !(0x1f << 14);
                }
                // Keep the swizzle mode (14..18), dimension and resource type; drop metadata.
                *t = Some(reemit::ColorTarget { va: base, attrib3: attrib3 & (0x1f << 14 | 3 << 24 | 0x1fff) });
                // A surface whose latest bytes are in a written native shadow (a compute pass
                // wrote it through the image table): render into the shadow, linear, so its
                // readers (which take the shadow) see this draw too.
                if let Some(image) = self.written_shadow_at(base) {
                    let va = image.colour_target_va().ok_or_else(|| format!("{at:#x}: colour target {i} is a written shadow that cannot be rendered"))?;
                    *t = Some(reemit::ColorTarget { va, attrib3: attrib3 & (3 << 24 | 0x1fff) });
                    super::native_table::PENDING.with(|p| p.borrow_mut().push(super::native_table::Keep::Image(image, true)));
                }
            }
        }
        super::time("draw: state targets", t0.elapsed());
        let es_p = reemit::Program { va: es.1.va, rsrc1: (es_rsrc1 & !0x3f) | granule(es.1.vgprs, gs_wave), rsrc2: es_rsrc2, user: es_user };
        let es_user_words = es_p.user.len();
        let ps_p = reemit::Program { va: ps.1.va, rsrc1: (ps_rsrc1 & !0x3f) | match noop_ps {
            // (The hardware still loads the inputs the guest's registers name.)
            Some(_) => (ps_rsrc1 & 0x3f).max(granule(ps.1.vgprs, ps_wave)),
            None => granule(ps.1.vgprs, ps_wave),
        }, rsrc2: ps_rsrc2, user: ps_user };
        s.overlay(&es_p, &ps_p, &targets);
        s.set(0x28238, &[effective]);
        if noop_ps.is_some() {
            // It exports nothing, so no export formats: SPI_SHADER_Z_FORMAT, _COL_FORMAT, CB_SHADER_MASK.
            s.set(0x28710, &[0, 0]);
            s.set(0x2823c, &[0]);
        }
        if let Some(t) = depth_target(&read) {
            s.depth(&t);
        }
        // No depth yet: DB_RENDER_CONTROL's depth/stencil clear, copy and RESUMMARIZE (an HTILE
        // pass with no depth surface hangs the GFX ring, draw 13 of the title) go too.
        if let Some(v) = s.regs.get_mut(&0x28000) {
            *v &= !0x1f;
        }
        static MAX: OnceLock<u64> = OnceLock::new();
        let max = *MAX.get_or_init(|| std::env::var("DS_NATIVE_DRAW_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(u64::MAX));
        if self.graphics.draws.load(Ordering::Relaxed) >= max {
            return Err("over DS_NATIVE_DRAW_MAX".into());
        }

        // DS_NATIVE_DRAW_LOG=display: draws into a display buffer, with their PS resources (the
        // first 64 such draws after 20 s, so a menu's composite shows up).
        static DISPLAY_LOG: OnceLock<(bool, Instant)> = OnceLock::new();
        static DISPLAY_LOGGED: AtomicU64 = AtomicU64::new(0);
        let (display_log, started) = *DISPLAY_LOG.get_or_init(|| (std::env::var("DS_NATIVE_DRAW_LOG").as_deref() == Ok("display"), Instant::now()));
        static AFTER: OnceLock<u64> = OnceLock::new();
        let after = *AFTER.get_or_init(|| std::env::var("DS_NATIVE_DRAW_LOG_AFTER").ok().and_then(|v| v.parse().ok()).unwrap_or(20));
        if display_log && started.elapsed() > Duration::from_secs(after)
            && targets.iter().flatten().any(|t| match std::env::var("DS_NATIVE_DRAW_LOG_TARGET").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()) {
                Some(va) => t.va == va,
                None => self.host.is_display_buffer(t.va),
            })
            && DISPLAY_LOGGED.load(Ordering::Relaxed) < 256
            && {
                // One line per distinct composite (PS and its first views), not the first draws only.
                static SEEN: OnceLock<Mutex<std::collections::HashSet<(u64, Vec<u64>)>>> = OnceLock::new();
                let mut views: Vec<u64> = ps.1.table.as_ref().map_or_else(Vec::new, |t| t.views.iter().map(|v| rdna::reenc::tsharp_base(&v.1)).collect());
                views.push(LAST_PS_KEY.with(|k| k.get()));
                SEEN.get_or_init(Default::default).lock().unwrap().insert((ps.1.va, views))
            }
            && DISPLAY_LOGGED.fetch_add(1, Ordering::Relaxed) < 256
        {
            let regs: Vec<String> = [0x28c70u32, 0x28c74, 0x28ee0, 0x28780, 0x28784, 0x28788, 0x28714, 0x2823c, 0x28238, 0x28808, 0x28b54, 0x286d8, 0x286cc]
                .iter().map(|a| format!("{a:x}={:x}/{:x}", read(*a), s.regs.get(a).copied().unwrap_or(0))).collect();
            let table = ps.1.table.as_ref().map(|t| t.views.iter().map(|&(slot, w, written)| {
                let base = rdna::reenc::tsharp_base(&w);
                let sw = (w[3] >> 20) & 31;
                format!("slot {slot} {base:#x} sw {sw} written {written} shadowed {} host_tiled {} in_place {}",
                    rdna::reenc::shadowed(base), rdna::reenc::host_tiled(base, sw), rdna::reenc::in_place_view(NativeGfx::Gfx11, &w, written))
            }).collect::<Vec<_>>().join("; "));
            eprintln!("native display draw at {at:#x}: ps {:#x} count {count} table {table:?} guest/host {}\n  {}", ps.1.va, regs.join(" "), LAST_PS.with(|l| l.borrow().clone()));
        }
        static LOG: OnceLock<bool> = OnceLock::new();
        if *LOG.get_or_init(|| std::env::var("DS_NATIVE_DRAW_LOG").as_deref() == Ok("1")) {
            let n = self.graphics.draws.load(Ordering::Relaxed);
            let tg: Vec<String> = targets.iter().enumerate().filter_map(|(i, t)| t.map(|t| format!("{i}:{:#x} info {:#x} attrib3 {:#x}", t.va, read(0x28c70 + 0x3c * i as u32), t.attrib3))).collect();
            eprintln!("native draw {n} at {at:#x}: es {:#x} ps {:#x} count {count} index {index:x?} inst {} prim {:#x} stages {:#x} ps_in {:#x} es ring {:?} targets [{}]",
                es.1.va, ps.1.va, control.num_instances, read(0x30908), read(0x28b54), read(0x286d8), es.1.ring, tg.join(", "));
            if n < 32 {
                let regs: Vec<String> = s.regs.iter().map(|(a, v)| format!("{a:x}={v:x}")).collect();
                eprintln!("native draw {n} host regs: {}", regs.join(" "));
            }
        }
        super::time("draw: state", t_state.elapsed());
        let t_emit = Instant::now();
        let mut ib = crate::pm4::Ib::new(false);
        reemit::clear_state(&mut ib);
        preamble_gfx11(&mut ib, es.1.va, ring.va);
        s.emit(&mut ib);
        emit_draw_gfx11(&mut ib, indirect.as_ref(), native_index, count, control.num_instances.max(1), es_user_words);
        let n = self.end_draw_gfx11(&mut ib);
        if probe_on() {
            {
                ISSUED.store(n, Ordering::Relaxed);
                let tg: Vec<String> = targets.iter().enumerate().filter_map(|(i, t)| t.map(|t| format!("{i}:{:#x} info {:#x}", t.va, read(0x28c70 + 0x3c * i as u32)))).collect();
                let mut r = RECENT.lock().unwrap();
                r.push_back((n, format!("at {at:#x} es {:#x} ps {:#x} count {count} index {index:x?} prim {:#x} db_render {:#x} db_depth {:#x} cb_control {:#x} targets [{}]", es.1.va, ps.1.va, read(0x30908), read(0x28000), read(0x28800), read(0x28808), tg.join(", "))));
                if r.len() > 4096 {
                    r.pop_front();
                }
            }
        }
        super::time("draw: emit", t_emit.elapsed());
        // What the draw writes (for the walker's LOAD_*_REG seals, ARCH): its targets and its
        // stages' storage. Reads are checked against the VM above, not listed.
        let writes = target_writes(&read, effective).and_then(|mut w| {
            w.extend(es.0.as_ref()?);
            w.extend(ps.0.as_ref()?);
            Some(w)
        });
        Ok((Item::Raw(ib.w), super::Access { reads: Some(indirect.as_ref().map_or_else(Vec::new, indirect_reads)), writes }, Some(Some(es_user_words))))
    }

    /// Each draw ends with an end-of-pipe write of its number (with GL2 write-back): without it the
    /// next draw's CLEAR_STATE and preamble meet this one in flight and the GFX ring hangs (title,
    /// flip 3). DS_NATIVE_DRAW_PROBE=1 also watches the number from the CPU.
    fn end_draw_gfx11(&self, ib: &mut crate::pm4::Ib) -> u64 {
        ib.flush_cb();
        let n = self.graphics.draws.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(p) = self.graphics.probe.get_or_init(|| {
            let b = GpuBuf::new(&self.dev, 4096, false, false).ok()?;
            if probe_on() {
                monitor(b.cpu as usize);
            }
            Some(b)
        }) {
            ib.release(p.va, Some(n), false, true);
        }
        n
    }

    /// The program that does nothing, for a draw whose pixel stage the hardware leaves out and
    /// whose program registers name none, or one that stores nothing.
    fn noop_ps(&self, wave: u8, sh: &dyn Fn(usize) -> u32, read: &dyn Fn(u32) -> u32) -> Option<Stage> {
        if !draw_run::noop_ps_on() || draw_run::ps_runs(read(0x28238), read(0x2823c), read(0x2880c), read(0x28b70)) {
            return None;
        }
        let code_base = u64::from(sh(PS.0)) << 8 | u64::from(sh(PS.0 + 1) & 255) << 40;
        if code_base != 0 {
            let program = self.stage_program(GraphicsStage::Pixel, code_base, sh(PS.1), sh(PS.1 + 1), wave).ok()?;
            if !program.plan.as_ref().is_ok_and(|p| p.stores_nothing) {
                return None;
            }
        }
        let stage = self.graphics.noop_ps[usize::from(wave == 64)].get_or_init(|| {
            let made = self.bridge.lift_graphics(self.gfx, wave, aco::GraphicsStage::Pixel, "s_endpgm\n", 0).and_then(|program| {
                let placed = self.place(&program, Access::default())?;
                Ok(Stage { va: placed.va, vgprs: program.vgprs, bytes: (program.code.len() * 4) as u32, ring: None, table: None })
            });
            if let Err(e) = &made {
                eprintln!("native draws: no empty pixel program (wave{wave}): {e}; such draws keep their own");
            }
            made
        }).clone().ok()?;
        super::time("draw: no pixel stage", Duration::ZERO);
        Some(stage)
    }

    fn gfx12_colour_shadow(&self, key: Gfx12ColourKey, layout: ColorLayout) -> Result<ColorTarget, String> {
        let (_, width, height, bytes_per_pixel) = key;
        let mut shadows = self.graphics.gfx12_colours.lock().unwrap();
        let shadow = match shadows.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let bytes = u64::from(width) * u64::from(height) * bytes_per_pixel;
                let buffer = GpuBuf::shader_data(&self.dev, bytes, false)?;
                // The first draw may blend. Clear the newly allocated backing before binding it.
                // SAFETY: the CPU mapping has no other users and has not been submitted.
                unsafe { buffer.cpu.write_bytes(0, buffer.size as usize) };
                gfx12_state::warn_bringup(format!("binding owned linear {bytes_per_pixel}-byte colour target {:#x}", key.0));
                entry.insert(Gfx12ColourShadow { buffer, rendered: false, logged_sample: false })
            }
        };
        Ok(ColorTarget { va: shadow.buffer.va, width, height, layout })
    }

    pub(super) fn gfx12_colour_sample(&self, words: [u32; 8], render_targets: &[u64]) -> Option<[u32; 8]> {
        let (key @ (base, width, height, bytes), format) = gfx12_colour_sample_key(words)?;
        if render_targets.contains(&base) {
            return None;
        }
        let mut shadows = self.graphics.gfx12_colours.lock().unwrap();
        let shadow = shadows.get_mut(&key).filter(|shadow| shadow.rendered)?;
        let descriptor = graphics::host_image_2d_descriptor(GfxLevel::Gfx12, graphics::HostImage2d {
            va: shadow.buffer.va, size: shadow.buffer.size, width, height,
            row_pitch: u64::from(width) * bytes, modifier: 0,
            format, dst_sel: (words[3] & 4095) as u16,
        })?;
        static TRACE: OnceLock<bool> = OnceLock::new();
        if !shadow.logged_sample && *TRACE.get_or_init(|| std::env::var("DS_NATIVE_DRAW_LOG").as_deref() == Ok("display")) {
            shadow.logged_sample = true;
            eprintln!("gfx1201 sampled colour {base:#x} from owned linear backing ({width}x{height})");
        }
        Some(descriptor)
    }

    pub(super) fn invalidate_gfx12_colours(&self, start: u64, end: u64) {
        if self.gfx.is_gfx12() {
            for (&(base, _, _, _), shadow) in self.graphics.gfx12_colours.lock().unwrap().iter_mut() {
                if start < base.saturating_add(shadow.buffer.size) && base < end {
                    shadow.rendered = false;
                }
            }
        }
    }

    /// A positive empty write set can be established before any descriptor
    /// reads if neither stage contains a storage-writing instruction.
    fn no_attachment_draw_writes(&self, sh: &dyn Fn(usize) -> u32, read: &dyn Fn(u32) -> u32) -> Option<Vec<(u64, u64)>> {
        for (stage, (lo, rsrc, _), wave) in [
            (GraphicsStage::Primitive, ES, if read(0x28b54) & (1 << 22) != 0 { 32 } else { 64 }),
            (GraphicsStage::Pixel, PS, if read(0x286d8) & (1 << 15) != 0 { 32 } else { 64 }),
        ] {
            let code_base = u64::from(sh(lo)) << 8 | u64::from(sh(lo + 1) & 255) << 40;
            if code_base == 0 && matches!(stage, GraphicsStage::Pixel) {
                continue;
            }
            if !self.stage_program(stage, code_base, sh(rsrc), sh(rsrc + 1), wave).ok()?.plan.as_ref().is_ok_and(|p| p.stores_nothing) {
                return None;
            }
        }
        Some(Vec::new())
    }

    /// Submit a best-effort draw with only the attachment backing we can bind.
    fn draw_gfx12(&self, regs: &[(u32, u32)], read: &dyn Fn(u32) -> u32, sh: &dyn Fn(usize) -> u32, count: u32,
        instances: u32, index: Option<(u64, u32, u32)>,
        indirect: Option<gfx12_state::BringupIndirect>) -> Result<(Item, Access, Option<Option<usize>>), String> {
        let exports = read(0x28714);
        let shader_mask = effective_target_mask(u32::MAX, read(0x2823c), exports);
        let target_mask = read(0x28238) & shader_mask;
        let mut spans = Access { reads: Some(Vec::new()), writes: Some(Vec::new()) };
        let mut rendered_shadows = Vec::new();
        let mut render_targets = Vec::new();
        let mut unbound_colours = Vec::new();
        let colours = std::array::from_fn(|slot| {
            if target_mask >> (slot * 4) & 15 == 0 {
                return None;
            }
            let guest = color_regs(read, slot as u32);
            if !self.host.is_display_buffer(guest.base) {
                if let Some((key @ (base, width, height, bytes), layout)) = gfx12_colour_key(guest) {
                    match self.gfx12_colour_shadow(key, layout) {
                        Ok(target) => {
                            rendered_shadows.push(key);
                            render_targets.push(base);
                            spans.writes.as_mut().unwrap().push((base, u64::from(width) * u64::from(height) * bytes));
                            return Some(target);
                        }
                        Err(error) => {
                            gfx12_state::warn_bringup(format!("colour slot {slot} shadow: {error}"));
                            unbound_colours.push(format!("CB slot unbound: shadow allocation: {error}, slot {slot}"));
                            return None;
                        }
                    }
                }
            }
            let target = match gfx12_linear_target(read, slot as u32, |va| self.host.is_display_buffer(va)) {
                Ok(target) => target,
                Err(error) => {
                    gfx12_state::warn_bringup(format!("colour slot {slot}: {error}"));
                    unbound_colours.push(format!("CB slot unbound: {error}, slot {slot}"));
                    return None;
                }
            };
            let row_bytes = (u64::from(target.width) * target.bytes_per_pixel()).next_multiple_of(128);
            let bytes = row_bytes * u64::from(target.height);
            if !self.queues.vm().gpu_live(target.va, bytes) {
                gfx12_state::warn_bringup(format!("colour slot {slot}: linear range outside live VM"));
                unbound_colours.push(format!("CB slot unbound: linear range outside live VM, slot {slot}"));
                return None;
            }
            spans.writes.as_mut().unwrap().push((target.va, bytes));
            render_targets.push(target.va);
            Some(target)
        });
        let target = colours.iter().flatten().next().copied().unwrap_or_else(|| {
            let dims = read(0x28ec0);
            ColorTarget { va: 0, width: (dims >> 14 & 0x3fff) + 1,
                height: (dims & 0x3fff) + 1, layout: ColorLayout::Linear }
        });
        let template = gfx12_state::prepare_bringup_draw(regs, target, count)?;
        let (_, es) = self.gfx_stage(GraphicsStage::Primitive, ES, 64, sh, read, Some((&mut spans, false)))?;
        let (_, ps) = self.gfx_stage(GraphicsStage::Pixel, PS, 64, sh, read, Some((&mut spans, true)))?;
        if let (Some(reads), Some(writes)) = (&spans.reads, &spans.writes) {
            if writes.iter().any(|&(va, bytes)| reads.iter().any(|&(start, len)| {
                start < va.saturating_add(bytes) && va < start.saturating_add(len)
            })) {
                gfx12_state::warn_bringup("draw aliases colour target and shader input".into());
            }
        }
        let ps_rsrc2 = sh(PS.1 + 1);
        let ps_count = gfx12_state::ps_user_sgprs(ps_rsrc2);
        if ps.ring.is_some() || ps_count > 32 {
            return Err("GFX12 draw has no executable pixel user-data ABI".into());
        }
        let mut ps_user: Vec<_> = (0..ps_count as usize).map(|i| sh(PS.2 + i)).collect();
        if let Some(table) = &ps.table {
            let ptr = draw_run::table(&table.views, table.slots, Some(&render_targets), || {
                self.table_for_gfx12_draw(&table.views, table.slots, &render_targets).map(|t| t.0)
            })
                .map_err(|e| format!("GFX12 display PS table: {e}"))?;
            ps_user.resize(table.user_sgpr as usize, 0);
            ps_user.extend([ptr as u32, (ptr >> 32) as u32]);
        }
        let backing = self.graphics.gfx12.get_or_init(|| Gfx12Backing::new(&self.dev)).as_ref().map_err(Clone::clone)?;
        let es_user = gfx12_es_user_data(es.ring, sh(ES.1 + 1), |i| sh(ES.2 + i), backing.ring_desc)?;
        let es_count = es_user.len() as u32;
        let es_rsrc2 = ((es_count & 31) << 1) | ((es_count & 32) << 22);
        let es_p = reemit::Program { va: es.va, rsrc1: (es.vgprs - 1) / 4, rsrc2: es_rsrc2, user: es_user };
        let ps_count = ps_user.len() as u32;
        let ps_rsrc2 = ((ps_count & 31) << 1) | ((ps_count & 32) << 22);
        let ps_p = reemit::Program { va: ps.va, rsrc1: (ps.vgprs - 1) / 4, rsrc2: ps_rsrc2, user: ps_user };
        let n = self.graphics.draws.load(Ordering::Relaxed);
        let first_label = u32::try_from(n + 1).map_err(|_| "GFX12 draw sequence exhausted")?;
        let ctx = PreallocatedPieceContext {
            code_va: es.va, table_va: backing.table.va, ring_va: backing.ring.va,
            label_va: backing.label.va, first_label,
        };
        let draw = PreallocatedPieceDraw { template: &template, target, es: &es_p, ps: &ps_p, es_bytes: es.bytes, ps_bytes: ps.bytes };
        if indirect.is_some() {
            // CP reads the records at execution, including records prior GPU work writes.
            spans.reads = None;
        }
        let bindings = gfx12_state::BringupBindings {
            colours, target_mask, shader_mask, exports, instances, index, indirect,
            param_exports: es.ring.map_or(0, |ring| ring.param_exports),
        };
        let (mut ib, label) = gfx12_state::encode_bringup_draw(ctx, draw, backing.rings, &bindings)?;
        // (A draw with an unbound slot is counted each time.)
        let repeat = unbound_colours.is_empty().then_some(Some(es_count as usize));
        for reason in unbound_colours {
            self.skipped.note_unbound_colour(&reason);
        }
        ib.wait_mem(ctx.label_va, label, u32::MAX, crate::pm4::Cmp::Equal);
        // This queue orders the raster writes before any later draw's sampling.
        let mut shadows = self.graphics.gfx12_colours.lock().unwrap();
        let mut moved = false;
        for key in rendered_shadows {
            moved |= !std::mem::replace(&mut shadows.get_mut(&key).unwrap().rendered, true);
        }
        drop(shadows);
        if moved {
            // (Samples of it now take the backing drawn into.)
            draw_run::images_moved();
        }
        self.graphics.draws.fetch_add(1, Ordering::Relaxed);
        Ok((Item::Raw(ib.w), spans, repeat))
    }

    /// The program at `code_base`, analysed for this launch (the analysis was most of a cached
    /// stage's CPU time). Its words are compared with the guest's once a run: code rewritten in
    /// place is analysed again, under another id.
    fn stage_program(&self, stage: GraphicsStage, code_base: u64, rsrc1: u32, rsrc2: u32, wave: u8) -> Result<Arc<StageProgram>, String> {
        let key = (stage as u8, code_base, rsrc1, rsrc2, wave);
        if let Some(p) = draw_run::program(&key) {
            return Ok(p);
        }
        let t0 = Instant::now();
        let cached = self.graphics.programs.lock().unwrap().get(&key).cloned();
        let p = match cached.filter(|p| self.host.program_matches(code_base, &p.words)) {
            Some(p) => p,
            None => {
                let words = self.host.program(code_base).ok_or("program code not readable")?;
                let host = if self.gfx.is_gfx12() { NativeGfx::Gfx12 } else { NativeGfx::Gfx11 };
                let plan = StagePlan::new(&words, GraphicsLaunch { code_base, rsrc1, rsrc2, wave, host, stage });
                let p = Arc::new(StageProgram { id: self.graphics.next_program.fetch_add(1, Ordering::Relaxed), words, plan });
                let mut programs = self.graphics.programs.lock().unwrap();
                if programs.len() > 16384 {
                    programs.clear();
                }
                programs.insert(key, p.clone());
                p
            }
        };
        draw_run::note_program(key, &p);
        super::time("draw stage: program", t0.elapsed());
        Ok(p)
    }

    /// The prepared, placed program of one stage, as an earlier draw of the run found it if every
    /// register it depends on is the same.
    #[allow(clippy::type_complexity)]
    fn gfx_stage(&self, stage: GraphicsStage, at: (usize, usize, usize), wave: u8, sh: &dyn Fn(usize) -> u32, read: &dyn Fn(u32) -> u32, gfx12_access: Option<(&mut Access, bool)>) -> Result<(Option<Vec<(u64, u64)>>, Stage), String> {
        let (lo, rsrc, user_at) = at;
        let store_stage = match stage {
            GraphicsStage::Pixel => store::Stage::Pixel,
            GraphicsStage::Primitive => store::Stage::Geometry,
        };
        let key = draw_run::StageInputs {
            launch: (stage as u8, u64::from(sh(lo)) << 8 | u64::from(sh(lo + 1) & 0xff) << 40, sh(rsrc), sh(rsrc + 1), wave),
            user: std::array::from_fn(|i| sh(user_at + i)),
            regs: store::graphics_key_regs(store_stage).iter().chain(&[0x286cc, 0x286d0]).map(|&a| read(a)).collect(),
        };
        let (found, result) = match draw_run::stage(&key) {
            Some(hit) => {
                super::time("draw: stage reused", Duration::ZERO);
                hit
            }
            None => {
                let mut found = Access { reads: Some(Vec::new()), writes: Some(Vec::new()) };
                let display = gfx12_access.as_ref().map(|a| a.1);
                let result = self.gfx_stage_new(stage, at, wave, sh, read, display.map(|display| (&mut found, display)));
                draw_run::note_stage(key, &found, &result);
                (found, result)
            }
        };
        if let Some((access, _)) = gfx12_access {
            access.add(&found);
        }
        result
    }

    #[allow(clippy::type_complexity)]
    fn gfx_stage_new(&self, stage: GraphicsStage, (lo, rsrc, user_at): (usize, usize, usize), wave: u8, sh: &dyn Fn(usize) -> u32, read: &dyn Fn(u32) -> u32, gfx12_access: Option<(&mut Access, bool)>) -> Result<(Option<Vec<(u64, u64)>>, Stage), String> {
        let code_base = (sh(lo) as u64) << 8 | (sh(lo + 1) as u64 & 0xFF) << 40;
        if code_base == 0 {
            return Err("no program".into());
        }
        let (rsrc1, rsrc2) = (sh(rsrc), sh(rsrc + 1));
        let user: Vec<u32> = (0..32).map(|i| sh(user_at + i)).collect();
        let program = self.stage_program(stage, code_base, rsrc1, rsrc2, wave)?;
        let plan = program.plan.as_ref().map_err(Clone::clone)?;
        let words = &program.words;
        let host = if self.gfx.is_gfx12() { NativeGfx::Gfx12 } else { NativeGfx::Gfx11 };
        let launch = GraphicsLaunch { code_base, rsrc1, rsrc2, wave, host, stage };
        let resources = &plan.plan.resources().resources[..];
        let code = gfx12_access.is_some().then_some(plan.plan.code());
        let scalar_loads = code.and(plan.scalar_loads.as_deref());
        let t0 = Instant::now();
        let (descriptors, _, scalar_reads) = descriptor_snapshot(self.host.as_ref(), resources, scalar_loads, &user, code_base, &mut None)?;
        super::time("draw stage: snapshot", t0.elapsed());
        if let Some((access, display)) = gfx12_access {
            let checked = (|| -> Result<(), String> {
                if plan.plan.pixel_writes_memory() || (!display && !plan.plan.resources().loads.is_empty()) {
                    return Err("GFX12 draw uses shader writes or indirect scalar memory".into());
                }
                let reads = access.reads.as_mut().ok_or("GFX12 draw requires known shader reads")?;
                let scalar = scalar_reads.ok_or("GFX12 draw has unproved scalar reads")?;
                reads.extend(scalar);
                for (resource, words) in resources.iter().zip(&descriptors) {
                    if display && !resource.written && !resource.runtime && !resource.picked {
                        if resource.kind == ResKind::Sampler && words.as_ref().is_some_and(|w| w.len() == 4) {
                            continue;
                        }
                        if resource.kind == ResKind::Image {
                            let raw = words.as_deref().and_then(|w| w.try_into().ok()).ok_or("GFX12 display PS image is unresolved")?;
                            let texture = crate::native_images::GuestTexture::decode(raw);
                            let surface = crate::native_images::GuestSurface::plan(texture, Some(super::native_table::GUEST_PIPES_LOG2))
                                .map_err(|why| format!("GFX12 display PS source: {why}"))?;
                            let range = surface.range();
                            reads.push((range.start, range.end - range.start));
                            continue;
                        }
                    }
                    let Some([lo, hi, records, flags]) = words.as_deref() else {
                        return Err("GFX12 draw needs a direct buffer descriptor".into());
                    };
                    let stride = (hi >> 16) & 0x3fff;
                    if resource.kind != ResKind::Buffer || resource.written || resource.runtime || resource.open || resource.picked
                        || hi >> 30 != 0 || flags & ((1 << 23) | (3 << 30)) != 0
                        || !matches!(((flags >> 28) & 3, stride), (0, 1..) | (3, 0))
                    {
                        return Err("GFX12 draw needs a closed un-swizzled read-only V#".into());
                    }
                    let base = u64::from(*lo) | u64::from(hi & 0xffff) << 32;
                    let len = u64::from(stride.max(1)) * u64::from(*records) + 15;
                    if base == 0 || *records == 0 || !self.queues.vm().gpu_live(base, len) {
                        return Err("GFX12 draw V# lies outside the live VM".into());
                    }
                    reads.push((base, len));
                }
                for inst in plan.plan.code() {
                    if inst.enc == rdna::Enc::Mubuf && inst.buf_soffset() != rdna::OP_NULL && inst.buf_soffset() != 128 {
                        return Err("GFX12 draw V# uses an unproved scalar offset".into());
                    }
                }
                if outside_vm(reads, |va, len| self.queues.vm().gpu_live(va, len)).is_some() {
                    return Err("GFX12 draw shader input lies outside the live VM".into());
                }
                Ok(())
            })();
            if let Err(error) = checked {
                gfx12_state::warn_bringup(error);
                *access = Access::default();
            }
        }
        if tsharp_liveness_guarded(host, rdna::reenc::native_owned()) {
            // Hang guard D4 (R2 20:04): every passed-through T# extent is live in the VM, checked
            // per draw (the stage cache below keys on descriptors, not on the VM). Both hosts: on
            // gfx12 the checks above only warn, and a sample of a VA the guest has just unmapped
            // never returns where the GPU retries faults.
            let t0 = Instant::now();
            let images: Vec<Option<[u32; 8]>> = resources.iter().zip(&descriptors)
                .map(|(r, d)| if r.kind == ResKind::Image { d.as_ref().and_then(|d| d.as_slice().try_into().ok()) } else { None })
                .collect();
            let extents = texture_extents(&images).map_err(|(i, why)| format!("T# {i} extent: {why} (hang guard)"))?;
            if let Some((a, n)) = outside_vm(&extents, |a, n| self.queues.vm().gpu_live(a, n)) {
                // (The words let MEM check the extent decode; the skip table strips hex words.)
                let words = extents.iter().position(|e| *e == (a, n)).and_then(|k| images.iter().flatten().nth(k));
                let words = words.map_or(String::new(), |w| w.iter().map(|w| format!(" {w:#010x}")).collect());
                // Which 64 KiB pages are dead: the whole texture, or only its larger mips (streamed).
                let vm = self.queues.vm();
                let dead = dead_span(a, n, |va, len| vm.gpu_live(va, len));
                return Err(format!("T# {a:#x}+{n:#x} is outside the live GPU VM (hang guard; {dead}):{words}"));
            }
            super::time("draw stage: extents", t0.elapsed());
        }
        let store_stage = match stage {
            GraphicsStage::Pixel => store::Stage::Pixel,
            GraphicsStage::Primitive => store::Stage::Geometry,
        };
        // What the stage writes (storage buffers and images), from its descriptors: None when
        // a written resource's extent is unknown.
        let stage_writes = super::access(resources, &descriptors, &[]).writes;
        let key_regs: Vec<(u32, u32)> = store::graphics_key_regs(store_stage).iter().map(|&a| (a, read(a))).collect();
        // A guest linear view can still name a target whose current writes
        // went to private native CB backing. It must bind that allocation too.
        let owned_colour_input = host == NativeGfx::Gfx12 && matches!(stage, GraphicsStage::Pixel)
            && [read(0x286cc), read(0x286d0)] == [2; 2]
            && {
                let colours = self.graphics.gfx12_colours.lock().unwrap();
                resources.iter().zip(&descriptors).filter(|(res, _)| res.kind == ResKind::Image && !res.written)
                    .filter_map(|(_, words)| words.as_deref()?.try_into().ok())
                    .filter_map(gfx12_colour_sample_key)
                    .any(|(key, _)| colours.get(&key).is_some_and(|image| image.rendered))
            };
        let key: StageKey = (stage as u8, program.id, code_base, rsrc1, rsrc2, wave, owned_colour_input, descriptors.clone(), key_regs.clone());
        // A PS view whose bytes are newest in a written native shadow reads it through the table
        // (not the cached in-place stage); the result is not cached under the plain key.
        let shadowed = matches!(stage, GraphicsStage::Pixel) && host == NativeGfx::Gfx11 && resources.iter().zip(&descriptors).any(|(r, d)| {
            r.kind == ResKind::Image && d.as_deref().and_then(|d| <[u32; 8]>::try_from(d).ok()).is_some_and(|w| rdna::reenc::shadowed(rdna::reenc::tsharp_base(&w)))
        });
        let cache = if shadowed { &self.graphics.shadowed_stages } else { &self.graphics.stages };
        if let Some(v) = cache.lock().unwrap().get(&key) {
            return v.clone().map(|s| (stage_writes, s));
        }
        let t_prepare = Instant::now();
        let (mut buffers, mut samplers, mut images) = (vec![None; resources.len()], vec![None; resources.len()], vec![None; resources.len()]);
        for (i, (r, d)) in resources.iter().zip(&descriptors).enumerate() {
            let Some(d) = d else { continue };
            match r.kind {
                ResKind::Buffer => buffers[i] = d.as_slice().try_into().ok(),
                ResKind::Sampler => samplers[i] = d.as_slice().try_into().ok(),
                ResKind::Image => images[i] = d.as_slice().try_into().ok(),
                _ => {}
            }
        }
        let snap = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
        let log_mode = std::env::var("DS_NATIVE_DRAW_LOG").ok();
        if matches!(log_mode.as_deref(), Some("1" | "display")) {
            let mut line = format!("native stage {stage:?} code {code_base:#x}:");
            for (i, (r, d)) in resources.iter().zip(&descriptors).enumerate() {
                let base = match (r.kind, d.as_deref()) {
                    (ResKind::Image, Some([w0, w1, ..])) => Some(((*w0 as u64) | ((*w1 as u64) & 0xff) << 32) << 8),
                    (ResKind::Buffer, Some([w0, w1, ..])) => Some((*w0 as u64) | ((*w1 as u64) & 0xffff) << 32),
                    _ => None,
                };
                let head: Vec<String> = base.map(|b| (0..4).map(|k| self.host.read_u32(b + 4 * k).map_or("--".into(), |v| format!("{v:08x}"))).collect()).unwrap_or_default();
                line += &format!(" [{i} {:?} {:x?} at {base:x?}: {}]", r.kind, d, head.join(" "));
            }
            if log_mode.as_deref() == Some("1") {
                eprintln!("{line}");
            } else if matches!(stage, GraphicsStage::Pixel) {
                LAST_PS.with(|l| *l.borrow_mut() = line);
                LAST_PS_KEY.with(|k| k.set({
                    use std::hash::{Hash, Hasher};
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    (code_base, &descriptors).hash(&mut h);
                    h.finish()
                }));
            }
        }
        let atlas_input = host == NativeGfx::Gfx12 && matches!(stage, GraphicsStage::Pixel)
            && images.iter().flatten().count() == 1
            && images.iter().flatten().any(|words| gfx12_atlas_view(*words))
            && resources.iter().all(|resource| !resource.written)
            && code.as_ref().is_some_and(|instructions| instructions.iter().filter(|i| i.enc == rdna::Enc::Mimg)
                .all(|i| i.base_name() == Some("image_sample") && i.mimg_dim() == 5));
        let is_image: Vec<bool> = resources.iter().map(|r| r.kind == ResKind::Image).collect();
        let written: Vec<bool> = resources.iter().map(|r| r.kind == ResKind::Image && r.written).collect();
        // (Taken by a class hit too: a table names each draw's own views.)
        let views = || -> Vec<(usize, [u32; 8], bool)> {
            images.iter().enumerate().filter_map(|(i, w)| w.map(|w| (i, w, written[i]))).collect()
        };
        let prepare = || {
            let snap = || DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
            let prepared = if shadowed {
                Err("PS T# requires a nontrivial host image layout (shadowed by a written native shadow)".to_string())
            } else if owned_colour_input {
                Err("GFX12 draw needs its owned colour input".into())
            } else if host == NativeGfx::Gfx12 && matches!(stage, GraphicsStage::Primitive) {
                graphics::prepare_gfx12_single_instance_cached(&self.store, self.bridge, words, launch,
                    Descriptors::Guest(snap()), 1, 0, None, &user, read)
            } else {
                graphics::prepare_cached(&self.store, self.bridge, self.gfx, words, launch, Descriptors::Guest(snap()), read)
            };
            let result = prepared.and_then(|p| {
                let placed = self.place(&p.program, Access { reads: None, writes: None })?;
                Ok(Stage {
                    va: placed.va, vgprs: p.program.vgprs, bytes: (p.program.code.len() * 4) as u32,
                    ring: p.program.attribute_ring, table: None,
                })
            });
            // A PS whose views cannot be used in place reads them through a host image table:
            // shadows for those, converted T#s for the rest (one PRIM_MASK system SGPR).
            match result {
                Err(e) if matches!(stage, GraphicsStage::Pixel)
                    && (host == NativeGfx::Gfx11 || [read(0x286cc), read(0x286d0)] == [2; 2])
                    && (owned_colour_input || e.contains("nontrivial host image layout")
                        || atlas_input && e.contains("is not converted for Gfx12")) => {
                    let proof = rdna::reenc::HostImageTableProof { resources: &is_image, writable_resources: &written, ps_system_sgprs: 1 };
                    graphics::prepare_host_images_cached(&self.store, self.bridge, self.gfx, words, launch, snap(), proof, read)
                        .map_err(|t| format!("{e}; image table: {t}"))
                        .and_then(|p| {
                            let placed = self.place(&p.graphics.program, Access { reads: None, writes: None })?;
                            let table = PsTable { user_sgpr: p.table_user_sgpr, host_user: p.host_user_sgprs, slots: p.table_slots, views: views() };
                            Ok(Stage {
                                va: placed.va, vgprs: p.graphics.program.vgprs, bytes: (p.graphics.program.code.len() * 4) as u32,
                                ring: p.graphics.program.attribute_ring, table: Some(table),
                            })
                        })
                }
                r => r,
            }
        };
        let class = (host == NativeGfx::Gfx11 && stage_class_on())
            .then(|| stage_class(plan, stage, shadowed, &snap, &is_image, &written)).flatten()
            .map(|(tabled, class)| (tabled, (program.id, class, key_regs)));
        let known = class.as_ref().and_then(|(_, key)| self.graphics.classes.lock().unwrap().get(key).cloned());
        let result = match known {
            Some(mut stage) => {
                if let Ok(Stage { table: Some(table), .. }) = &mut stage {
                    table.views = views();
                }
                super::time("draw stage: class hit", t_prepare.elapsed());
                stage
            }
            None => {
                let result = prepare();
                // (Only what was made as its class says: a view can become shadowed in between.)
                if let (Some((tabled, key)), Ok(made)) = (class, &result) && made.table.is_some() == tabled {
                    let mut classes = self.graphics.classes.lock().unwrap();
                    if classes.len() >= 8192 {
                        classes.clear();
                    }
                    classes.insert(key, result.clone());
                }
                super::time("draw stage: prepare", t_prepare.elapsed());
                result
            }
        };
        let mut stages = cache.lock().unwrap();
        if stages.len() >= 8192 {
            stages.clear();
        }
        stages.insert(key, result.clone());
        drop(stages);
        result.map(|s| (stage_writes, s))
    }
}

/// Whether hang guard D4 (every passed-through T# extent live) refuses a draw stage: on every
/// host when guest memory is native-owned (not only gfx11: the DeS menu hang on gfx12).
fn tsharp_liveness_guarded(_host: NativeGfx, native_owned: bool) -> bool {
    native_owned
}

/// The dead part of `[a, a+n)` in 64 KiB pages, as "dead K of N pages, first at +X, last at +Y"
/// (the skip table strips the numbers; the first-odd line keeps them).
fn dead_span(a: u64, n: u64, live: impl Fn(u64, u64) -> bool) -> String {
    const PAGE: u64 = 0x10000;
    let (start, end) = (a & !(PAGE - 1), (a + n).next_multiple_of(PAGE));
    let pages = (end - start) / PAGE;
    let dead: Vec<u64> = (0..pages).filter(|k| !live(start + k * PAGE, PAGE)).collect();
    match (dead.first(), dead.last()) {
        (Some(f), Some(l)) => format!("dead {} of {pages} pages, first at +{:#x}, last at +{:#x}", dead.len(), f * PAGE, l * PAGE),
        _ => format!("every one of {pages} pages live alone"),
    }
}

/// The class of a gfx11 stage's descriptors and whether its images come from a table, as the
/// preparation would decide it. None: neither way admits them (the preparation says why).
fn stage_class(plan: &StagePlan, stage: GraphicsStage, shadowed: bool, snap: &DescriptorSnapshots<'_>, is_image: &[bool], written: &[bool]) -> Option<(bool, Vec<u32>)> {
    if !shadowed {
        match rdna::reenc::graphics_descriptor_class(&plan.plan, snap, None) {
            Ok(class) => return Some((false, class)),
            Err(e) if !matches!(stage, GraphicsStage::Pixel) || !e.0.contains("nontrivial host image layout") => return None,
            Err(_) => {}
        }
    }
    let proof = rdna::reenc::HostImageTableProof { resources: is_image, writable_resources: written, ps_system_sgprs: 1 };
    rdna::reenc::graphics_descriptor_class(&plan.plan, snap, Some(&proof)).ok().map(|class| (true, class))
}

fn gfx12_colour_sample_key(words: [u32; 8]) -> Option<(Gfx12ColourKey, graphics::HostImageFormat)> {
    let texture = crate::native_images::GuestTexture::decode(words);
    if words[3] >> 28 != 9 || words[3] & 0x000f_f000 != 0
        || words[4] != 0 || words[5] & 0xf0 != 0
    {
        return None;
    }
    let (bytes, format) = match texture.format() {
        56 => (4, graphics::HostImageFormat::Rgba8Unorm),
        71 => (8, graphics::HostImageFormat::Rgba16Float),
        130 => (4, graphics::HostImageFormat::Rgba8Srgb),
        _ => return None,
    };
    let (width, height) = texture.dimensions();
    Some(((texture.base(), width, height, bytes), format))
}

/// The captured atlas is one physical sRGB layer with a complete 2D mip
/// chain. The broad dimension-conversion fallback stays disabled.
fn gfx12_atlas_view(words: [u32; 8]) -> bool {
    let texture = crate::native_images::GuestTexture::decode(words);
    texture.format() == 130 && texture.dimensions() == (2048, 2048)
        && words[3] >> 28 == 13 && (words[3] >> 20) & 31 == 9
        && (words[3] >> 12) & 255 == 0xb0
        && words[4] == 0 && words[5] == 0xb0 && words[6] == 0 && words[7] == 0
}

fn fixed_draw_has_no_effect(read: &dyn Fn(u32) -> u32) -> bool {
    let colour = effective_target_mask(read(0x28238), read(0x2823c), read(0x28714));
    let count = read(0x28004);
    // ZPASS and failure counter enables are independent of DB_DEPTH_CONTROL.
    let counts_occlusion = count & 0x00ff_f000 != 0
        || (count & 0x0000_0f00 != 0 && count & 1 == 0);
    colour == 0 && (read(0x28808) >> 4 & 7) <= 1
        && read(0x28800) == 0 && read(0x28000) & 0x101f == 0
        && read(0x28b94) == 0 && !counts_occlusion
}

fn empty_storage_writes(writes: Option<&[(u64, u64)]>) -> bool {
    writes.is_some_and(<[_]>::is_empty)
}

/// The lift omits an attribute binding when the ES exports no parameters.
fn gfx12_es_user_data(
    ring: Option<crate::program::AttributeRing>, guest_rsrc2: u32,
    user: impl Fn(usize) -> u32, mut ring_desc: [u32; 4],
) -> Result<Vec<u32>, String> {
    let guest_count = gfx12_state::ps_user_sgprs(guest_rsrc2);
    if guest_count > 32 {
        return Err("GFX12 draw has no executable ES user-data ABI".into());
    }
    let Some(ring) = ring else {
        return Ok((0..guest_count).map(user).collect());
    };
    if ring.user_sgpr + 4 != ring.host_user_sgprs || ring.host_user_sgprs > 32
        || (ring.user_sgpr as usize) < guest_count
    {
        return Err("GFX12 draw has no executable attribute-ring ABI".into());
    }
    let mut data: Vec<_> = (0..ring.user_sgpr as usize).map(user).collect();
    ring_desc[1] |= (ring.param_exports * 16) << 16;
    data.extend(ring_desc);
    Ok(data)
}

/// Bytes per index from VGT_INDEX_TYPE.
fn index_size(index_type: u32) -> Result<u32, String> {
    match index_type & 3 {
        0 => Ok(2),
        1 => Ok(4),
        2 => Ok(1),
        t => Err(format!("index type {t}")),
    }
}

/// CB_TARGET_MASK as the hardware should see it: the guest's mask, limited to the channels the
/// PS exports (CB_SHADER_MASK) and to the targets with an export format (SPI_SHADER_COL_FORMAT,
/// 4 bits each; 0 = no export). Vulkan's Exec uses the same intersection (exec/draw.rs).
fn effective_target_mask(target: u32, shader: u32, col_format: u32) -> u32 {
    let formatted = (0..8).filter(|i| (col_format >> (4 * i)) & 15 != 0).fold(0, |m, i| m | 15 << (4 * i));
    target & shader & formatted
}

/// The guest's colour target `n` (gfx10 registers) for MEM's footprint calculation.
fn color_regs(read: &dyn Fn(u32) -> u32, n: u32) -> crate::native_images::attachments::ColorRegs {
    let at = |reg: u32| read(reg + 0x3c * n);
    crate::native_images::attachments::ColorRegs {
        base: u64::from(at(0x28c60)) << 8 | u64::from(read(0x28e40 + 4 * n) & 255) << 40,
        dcc_base: u64::from(at(0x28c94)) << 8 | u64::from(read(0x28ea0 + 4 * n) & 255) << 40,
        info: at(0x28c70),
        attrib: at(0x28c74),
        attrib2: read(0x28ec0 + 4 * n),
        attrib3: read(0x28ee0 + 4 * n),
        view: at(0x28c6c),
        dcc_control: at(0x28c78),
    }
}

/// Hang guard D4 for a draw's targets (R2 20:53): every bound colour target (CB_TARGET_MASK and a
/// format) and the depth/stencil planes use a swizzle mode gfx11 implements (the _S and non-XOR
/// modes are undefined there), and colour memory is live in the VM: MEM's footprint when it can
/// size the target, else its base page.
fn target_refusal(read: &dyn Fn(u32) -> u32, live: impl Fn(u64, u64) -> bool) -> Option<String> {
    let host = |sw: u32| rdna::reenc::host_implements_swizzle_mode(rdna::reenc::NativeGfx::Gfx11, sw);
    let mask = effective_target_mask(read(0x28238), read(0x2823c), read(0x28714));
    for n in 0..8 {
        let c = color_regs(read, n);
        if (mask >> (4 * n)) & 15 == 0 || (c.info >> 2) & 31 == 0 {
            continue;
        }
        let sw = (c.attrib3 >> 14) & 31;
        if !host(sw) {
            return Some(format!("colour target {n} swizzle mode {sw} is not implemented on gfx11"));
        }
        // Host-written in its own equation: later in-place reads of this surface match.
        rdna::reenc::mark_host_tiled(c.base, sw);
        let spans: Vec<(u64, u64)> = match c.footprints(None) {
            Ok(r) => r.data.iter().chain(&r.metadata).map(|r| (r.start, r.end - r.start)).collect(),
            Err(_) => vec![(c.base, 4096)],
        };
        if let Some((a, len)) = super::outside_vm(&spans, &live) {
            return Some(format!("colour target {n} {a:#x}+{len:#x} is outside the live GPU VM"));
        }
    }
    let (z, stencil) = (read(0x28040), read(0x28044));
    for (plane, info, bound) in [("depth", z, z & 3 != 0), ("stencil", stencil, stencil & 1 != 0)] {
        let sw = (info >> 4) & 31;
        if bound && !host(sw) {
            return Some(format!("{plane} target swizzle mode {sw} is not implemented on gfx11"));
        }
    }
    if z & 3 != 0 || stencil & 1 != 0 {
        let d = depth_regs(read);
        for (bases, info, bound) in [(d.depth, z, z & 3 != 0), (d.stencil, stencil, stencil & 1 != 0)] {
            if bound {
                bases.iter().for_each(|&b| rdna::reenc::mark_host_tiled(b, (info >> 4) & 31));
            }
        }
        let spans: Vec<(u64, u64)> = match d.footprints(None) {
            Ok(r) => r.data.iter().chain(&r.metadata).map(|r| (r.start, r.end - r.start)).collect(),
            // (HTILE needs its allocation geometry: the plane bases' pages, then.)
            Err(_) => {
                let mut bases = Vec::new();
                if z & 3 != 0 {
                    bases.extend(d.depth);
                }
                if stencil & 1 != 0 {
                    bases.extend(d.stencil);
                }
                bases.into_iter().map(|b| (b, 4096)).collect()
            }
        };
        if let Some((a, len)) = super::outside_vm(&spans, &live) {
            return Some(format!("depth/stencil target {a:#x}+{len:#x} is outside the live GPU VM"));
        }
    }
    None
}

/// The guest's depth/stencil target (gfx10 registers) for MEM's footprint calculation.
/// The guest's bound depth/stencil target as a native one: planes at their guest addresses (write
/// bases; the guest keeps read and write equal), its format and swizzle mode, no HTILE. None when
/// neither plane is bound. The swizzle mode is checked by `target_refusal` (hang guard D4).
/// The memory a draw's fixed-function outputs write: the colour targets the PS writes
/// (`effective` mask), the bound depth/stencil planes, by MEM's footprints. None (unknown) when a
/// footprint cannot be sized or stream-out is on.
fn target_writes(read: &dyn Fn(u32) -> u32, effective: u32) -> Option<Vec<(u64, u64)>> {
    if read(0x28b94) != 0 {
        return None; // VGT_STRMOUT_CONFIG: stream-out writes buffers this does not size
    }
    let mut w = Vec::new();
    for n in 0..8 {
        let c = color_regs(read, n);
        if (effective >> (4 * n)) & 15 == 0 || (c.info >> 2) & 31 == 0 {
            continue;
        }
        w.extend(c.footprints(None).ok()?.data.iter().map(|r| (r.start, r.end - r.start)));
    }
    let (z, stencil) = (read(0x28040), read(0x28044));
    if z & 3 != 0 || stencil & 1 != 0 {
        w.extend(depth_regs(read).footprints(None).ok()?.data.iter().map(|r| (r.start, r.end - r.start)));
    }
    Some(w)
}

#[derive(Debug, PartialEq)]
enum DepthPass {
    Draw,
    /// RESUMMARIZE only: rebuild HTILE from depth.
    Resummarize,
    /// Depth/stencil clear (fast, through HTILE) or depth/stencil copy: the DB_RENDER_CONTROL bits.
    NeedsHtile(u32),
}

/// What a draw's DB_RENDER_CONTROL asks of the DB (bits 0..4: depth clear, stencil clear,
/// depth copy, stencil copy, RESUMMARIZE).
fn depth_pass(db_render_control: u32) -> DepthPass {
    match db_render_control & 0x1f {
        0 => DepthPass::Draw,
        0x10 => DepthPass::Resummarize,
        bits => DepthPass::NeedsHtile(bits),
    }
}

fn depth_target(read: &dyn Fn(u32) -> u32) -> Option<reemit::DepthTarget> {
    let d = depth_regs(read);
    let z_format = d.z_info & 3;
    let stencil_bound = d.stencil_info & 1 != 0;
    if z_format == 0 && !stencil_bound {
        return None;
    }
    let sw_mode = if z_format != 0 { (d.z_info >> 4) & 31 } else { (d.stencil_info >> 4) & 31 };
    Some(reemit::DepthTarget {
        va: d.depth[1],
        stencil_va: stencil_bound.then_some(d.stencil[1]),
        z_format,
        width: (d.size & 0x3fff) + 1,
        height: ((d.size >> 16) & 0x3fff) + 1,
        sw_mode,
    })
}

fn depth_regs(read: &dyn Fn(u32) -> u32) -> crate::native_images::attachments::DepthRegs {
    let base = |lo: u32, hi: u32| u64::from(read(lo)) << 8 | u64::from(read(hi) & 255) << 40;
    crate::native_images::attachments::DepthRegs {
        depth: [base(0x28048, 0x28068), base(0x28050, 0x28070)],
        stencil: [base(0x2804c, 0x2806c), base(0x28054, 0x28074)],
        htile_base: base(0x28014, 0x28078),
        z_info: read(0x28040),
        stencil_info: read(0x28044),
        size: read(0x2801c),
        view: read(0x28008),
    }
}

#[cfg(test)]
mod target_tests {
    use super::*;

    #[test]
    fn the_tsharp_liveness_guard_covers_both_hosts() {
        for host in [NativeGfx::Gfx11, NativeGfx::Gfx12] {
            assert!(tsharp_liveness_guarded(host, true), "{host:?}");
            assert!(!tsharp_liveness_guarded(host, false), "{host:?}: guest-owned memory is Vulkan's");
        }
    }

    #[test]
    fn dead_span_names_the_dead_pages() {
        // A 2048x2048 RGBA8 texture with 12 mips whose last 0x50000 bytes are unmapped.
        let (a, n) = (0x41a3_00000u64, 0x15c_0000u64);
        let live_below = |limit: u64| move |va: u64, len: u64| va + len <= limit;
        assert_eq!(dead_span(a, n, live_below(a + n - 0x50000)), "dead 5 of 348 pages, first at +0x1570000, last at +0x15b0000");
        assert_eq!(dead_span(a, n, |_, _| false), "dead 348 of 348 pages, first at +0x0, last at +0x15b0000");
        assert_eq!(dead_span(a, n, |_, _| true), "every one of 348 pages live alone");
    }

    #[test]
    fn an_indirect_draw_reads_its_records_and_count() {
        let locations = guest_gpu::ir::Locations { base_vertex: 0, start_instance: 0 };
        let one = gfx12_state::BringupIndirect { args: 0x1000, locations, multi: None };
        assert_eq!(indirect_reads(&one), vec![(0x1000, 20)]);
        let multi = gfx12_state::BringupIndirect { args: 0x1000, locations, multi: Some(gfx12_state::BringupIndirectMulti {
            draw_index: None, max_count: 3, count_address: 0x2000, stride: 32 }) };
        assert_eq!(indirect_reads(&multi), vec![(0x1000, 2 * 32 + 20), (0x2000, 4)]);
    }

    #[test]
    fn resummarize_is_a_no_op_without_htile_and_clears_still_need_it() {
        assert_eq!(depth_pass(0), DepthPass::Draw);
        assert_eq!(depth_pass(0x10 | 0x100), DepthPass::Resummarize);
        assert_eq!(depth_pass(0x1), DepthPass::NeedsHtile(1));
        assert_eq!(depth_pass(0x11), DepthPass::NeedsHtile(0x11));
        assert_eq!(depth_pass(0x4), DepthPass::NeedsHtile(4));
    }

    #[test]
    fn a_draw_writes_its_exported_targets_and_unknown_with_stream_out() {
        // Target 0: 8_8_8_8 (format 10), linear, 64x16 at 0x1_0000_0000; exported (mask 0xf).
        let list = vec![(0x28c70, 10 << 2), (0x28c60, 0x0100_0000), (0x28ec0, 63 << 14 | 15), (0x28ee0, 1 << 24)];
        let read = regs(&list);
        let w = target_writes(&read, 0xf).expect("sized");
        assert!(!w.is_empty() && w.iter().all(|&(a, n)| a >= 0x1_0000_0000 && n > 0), "{w:x?}");
        assert!(w.iter().map(|&(_, n)| n).sum::<u64>() >= 64 * 16 * 4);
        // Not exported: nothing written.
        assert_eq!(target_writes(&read, 0), Some(vec![]));
        // Stream-out on: unknown.
        let mut so = list.clone();
        so.push((0x28b94, 1));
        assert_eq!(target_writes(&regs(&so), 0xf), None);
    }

    #[test]
    fn gfx12_colour_shadow_matches_single_layer_tiled_half_float() {
        let colour = crate::native_images::attachments::ColorRegs {
            base: 0x382e50000,
            dcc_base: 0x3ac3f8000,
            info: 0x10040730,
            attrib: 0,
            attrib2: (3839 << 14) | 2159,
            attrib3: 27 << 14,
            view: 0,
            dcc_control: 0x180028,
        };
        assert_eq!(gfx12_colour_key(colour), Some(((colour.base, 3840, 2160, 8), ColorLayout::Linear)));
        let srgb = crate::native_images::attachments::ColorRegs { info: 0x0000_8628, dcc_base: 0, ..colour };
        assert_eq!(gfx12_colour_key(srgb), Some(((colour.base, 3840, 2160, 4),
            ColorLayout::LinearColour { info: 0x0000_860a, bytes: 4 })));
        let untiled = crate::native_images::attachments::ColorRegs { attrib3: 0, ..srgb };
        assert_eq!(gfx12_colour_key(untiled), None);
        assert_eq!(gfx12_colour_key(crate::native_images::attachments::ColorRegs {
            view: 1, ..colour
        }), None);
        assert_eq!(gfx12_colour_key(crate::native_images::attachments::ColorRegs {
            dcc_base: 0, info: 0x00040730, attrib3: 0, ..colour
        }), None);
    }

    #[test]
    fn the_guest_depth_target_becomes_a_native_one() {
        let none = |_: u32| 0u32;
        assert!(depth_target(&none).is_none());
        // Z_32_FLOAT, SW 24 at 0x1_2345_6700 (write base), stencil bound at 0x2_0000_0000, 1920x1080.
        let list = [
            (0x28040, 3 | 24 << 4 | 1 << 29), (0x28044, 1 | 24 << 4),
            (0x28050, 0x0123_4567), (0x28070, 0), (0x28054, 0x0200_0000), (0x28074, 0),
            (0x2801c, 1919 | 1079 << 16),
        ];
        let read = regs(&list);
        let t = depth_target(&read).unwrap();
        assert_eq!((t.va, t.stencil_va, t.z_format, t.width, t.height, t.sw_mode), (0x1_2345_6700, Some(0x2_0000_0000), 3, 1920, 1080, 24));
        let mut s = reemit::State::default();
        s.depth(&t);
        // No HTILE: TILE_SURFACE_ENABLE (29) is not carried over from the guest.
        assert_eq!(s.regs[&0x28040], 3 | 24 << 4);
        assert_eq!(s.regs[&0x28044], 1 | 24 << 4 | 1 << 29);
        assert_eq!(s.regs[&0x28014], 0);
    }

    fn regs(list: &[(u32, u32)]) -> impl Fn(u32) -> u32 + '_ {
        move |a| list.iter().find(|r| r.0 == a).map_or(0, |r| r.1)
    }

    #[test]
    fn only_targets_the_ps_exports_to_are_enabled() {
        // MEM's draw #73 / the evo MRT hang: TARGET_MASK all ones, PS exports nothing.
        assert_eq!(effective_target_mask(0xffff_ffff, 0, 0), 0);
        // One target exported (format 4 on MRT0), shader writes RGBA there.
        assert_eq!(effective_target_mask(0xffff_ffff, 0xf, 4), 0xf);
        // The guest's own mask still limits channels.
        assert_eq!(effective_target_mask(0x3, 0xff, 0x44), 0x3);
        // MRT1 exported but MRT0 not formatted.
        assert_eq!(effective_target_mask(0xff, 0xff, 0x40), 0xf0);
    }

    #[test]
    fn a_target_in_a_mode_gfx11_lacks_or_outside_the_vm_is_refused() {
        let all = |_: u64, _: u64| true;
        // Target 0 bound, format 10 (8_8_8_8), base 0x1_0000_0000.
        let bound = |sw: u32| vec![(0x28238, 0xf), (0x2823c, 0xf), (0x28714, 4), (0x28c70, 10 << 2), (0x28c60, 0x0100_0000), (0x28ee0, sw << 14 | 1 << 24)];
        let ok = bound(27);
        assert_eq!(target_refusal(&regs(&ok), all), None);
        let standard = bound(9);
        assert!(target_refusal(&regs(&standard), all).unwrap().contains("swizzle mode 9"));
        // Masked off, a bad mode doesn't matter.
        let masked = [(0x28238, 0xf0), (0x2823c, 0xff), (0x28714, 0x44), (0x28c70, 10 << 2), (0x28ee0, 9 << 14)];
        assert_eq!(target_refusal(&regs(&masked), all), None);
        // Not exported by the PS (COL_FORMAT 0): not a bound target either.
        let unexported = [(0x28238, 0xf), (0x2823c, 0xf), (0x28c70, 10 << 2), (0x28ee0, 9 << 14)];
        assert_eq!(target_refusal(&regs(&unexported), all), None);
        // Not live: refused with the address.
        assert!(target_refusal(&regs(&ok), |_, _| false).unwrap().contains("0x100000000"));
        // Depth in SW5 (4KB_S) is refused; in SW24 (64KB_Z_X) admitted.
        assert!(target_refusal(&regs(&[(0x28040, 3 | 5 << 4)]), all).unwrap().contains("depth"));
        assert_eq!(target_refusal(&regs(&[(0x28040, 3 | 24 << 4)]), all), None);
        // A bound depth plane must be live: read and write bases (with their HI bytes) checked.
        let depth = [(0x28040, 3 | 24 << 4), (0x28048, 0x0100_0000), (0x28050, 0x0100_0000), (0x28070, 1)];
        let only_low = |a: u64, _: u64| a < 1 << 40;
        assert!(target_refusal(&regs(&depth), only_low).unwrap().contains("0x10100000000"));
        assert_eq!(target_refusal(&regs(&depth), all), None);
    }
}

#[cfg(test)]
mod gfx12_draw_tests {
    use super::*;

    #[test]
    fn no_effect_draw_needs_fixed_state_and_a_known_empty_write_set() {
        let mut regs = HashMap::from([(0x28238, u32::MAX), (0x28808, 0x00cc_0000), (0x28000, 0x60)]);
        assert!(fixed_draw_has_no_effect(&|addr| regs.get(&addr).copied().unwrap_or(0)));
        assert!(empty_storage_writes(Some(&[])));
        assert!(!empty_storage_writes(None));
        assert!(!empty_storage_writes(Some(&[(0x1000, 4)])));
        for (addr, value) in [(0x28800, 1), (0x28000, 1), (0x28b94, 1), (0x28808, 0x20),
            (0x28004, 0x1100_0100), (0x28004, 0x0000_1001)] {
            let previous = regs.insert(addr, value);
            assert!(!fixed_draw_has_no_effect(&|key| regs.get(&key).copied().unwrap_or(0)));
            if let Some(previous) = previous {
                regs.insert(addr, previous);
            } else {
                regs.remove(&addr);
            }
        }
    }

    #[test]
    fn gfx12_atlas_fallback_requires_the_captured_single_layer_view() {
        let words = [0x0445_0000, 0xc820_0000, 0x81ff_c1ff, 0xd09b_0fac, 0, 0xb0, 0, 0];
        assert!(gfx12_atlas_view(words));
        for (index, bit) in [(3, 1 << 12), (3, 1 << 20), (4, 1), (5, 1 << 4), (6, 1 << 21)] {
            let mut variant = words;
            variant[index] ^= bit;
            assert!(!gfx12_atlas_view(variant));
        }
        let tiled = [0x0382_e500, 0xc470_0000, 0x021b_c3bf, 0x91b0_0fac, 0, 0x0070_0000, 0x807b_0000, 0x0003_ac3f];
        let mut linear = tiled;
        linear[3] &= !(31 << 20);
        linear[6] = 0;
        linear[7] = 0;
        assert_eq!(gfx12_colour_sample_key(tiled),
            Some(((0x3_82e5_0000, 3840, 2160, 8), graphics::HostImageFormat::Rgba16Float)));
        assert_eq!(gfx12_colour_sample_key(tiled), gfx12_colour_sample_key(linear));
        let mut srgb = tiled;
        srgb[1] = (srgb[1] & !(511 << 20)) | (130 << 20);
        assert_eq!(gfx12_colour_sample_key(srgb),
            Some(((0x3_82e5_0000, 3840, 2160, 4), graphics::HostImageFormat::Rgba8Srgb)));
    }

    #[test]
    fn gfx12_zero_parameter_exports_keep_the_es_user_data() {
        use crate::program::AttributeRing;
        assert_eq!(gfx12_es_user_data(None, 6, |i| 90 + i as u32, [1; 4]).unwrap(), [90, 91, 92]);
        let ring = AttributeRing { user_sgpr: 4, host_user_sgprs: 8, param_exports: 1 };
        assert_eq!(gfx12_es_user_data(Some(ring), 6, |i| 90 + i as u32, [1; 4]).unwrap(),
            [90, 91, 92, 93, 1, 0x0010_0001, 1, 1]);
    }

    #[test]
    fn gfx12_does_not_bind_unsupported_tiled_colour_at_its_guest_base() {
        let regs = HashMap::from([(0x28c60, 0x0300_0000), (0x28c70, 0x8024),
            (0x28ec0, (3839 << 14) | 2159), (0x28ee0, 27 << 14)]);
        let read = |addr| regs.get(&addr).copied().unwrap_or(0);
        assert_eq!(gfx12_linear_target(&read, 0, |_| false).unwrap_err(), "tiled target, no private layout");
        assert_eq!(gfx12_linear_target(&read, 0, |_| true).unwrap().layout, ColorLayout::LinearRgb10);
    }

    #[test]
    fn standalone_gfx12_keeps_dcc_quarantined_and_selects_rgb10() {
        let mut regs = HashMap::from([
            (0x28238, u32::MAX), (0x2823c, 0xf), (0x28714, 4),
            (0x28c60, 0x0300_0000), (0x28c70, 0x0004_0730), (0x28ec0, (1919 << 14) | 539),
        ]);
        let target = gfx12_linear_target(&|addr| regs.get(&addr).copied().unwrap_or(0), 0, |_| false).unwrap();
        assert!(matches!(target.layout, ColorLayout::Linear));
        assert_eq!((target.va, target.width, target.height), (0x3_0000_0000, 1920, 540));
        regs.insert(0x28c70, 0x8024);
        let display = gfx12_linear_target(&|addr| regs.get(&addr).copied().unwrap_or(0), 0, |_| true).unwrap();
        assert_eq!(display.layout, ColorLayout::LinearRgb10);
        assert_eq!(display.bytes_per_pixel(), 4);
        regs.insert(0x28c70, 1 << 28);
        assert!(gfx12_linear_target(&|addr| regs.get(&addr).copied().unwrap_or(0), 0, |_| false).unwrap_err().contains("quarantined"));
        regs.insert(0x28c70, 0x0004_0730);
        regs.insert(0x28714, 0);
        assert!(gfx12_linear_target(&|addr| regs.get(&addr).copied().unwrap_or(0), 0, |_| false).is_ok());
    }
}
