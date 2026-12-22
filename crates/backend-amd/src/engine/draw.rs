//! Native draws in the standalone backend (overhaul, NATIVEC A2–A5).
//!
//! The guest's register state at the draw goes to the host through `regmap` unchanged, render
//! targets and depth included: memory is native-owned (only the host GPU touches it), so the
//! guest's addresses, swizzle modes and metadata stay self-consistent. The backend adds what it
//! owns: the lifted ES (NGG primitive) and PS programs, their user data with the attribute ring,
//! and the graphics preamble. One PM4 sequence per draw on the graphics lane.
mod array_cb;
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
    movie_uv: OnceLock<Result<Stage, String>>,
    gfx12_colours: Mutex<HashMap<Gfx12ColourKey, Gfx12ColourShadow>>,
    pub(super) gfx12_depths: Mutex<HashMap<super::depth::Key, super::depth::Surface>>,
    /// The program that fills a depth plane: its address and VGPRs.
    pub(super) depth_fill: OnceLock<Result<(u64, u32), String>>,
    /// Colour targets with guest DCC metadata, by guest base (`colour_dcc`), and the program
    /// passes that check a metadata clear and fill, with their flags.
    pub(super) colour_dcc: Mutex<HashMap<u64, super::colour_dcc::Dcc>>,
    #[allow(clippy::type_complexity)]
    pub(super) colour_dcc_fill: OnceLock<Result<((u64, u32), (u64, u32), GpuBuf), String>>,
    /// Placed stages and refusals, in memory for this process only: every admission switch
    /// (DS_NATIVE_GFX12_*, DS_NATIVE_DIAG_OFF) and the bridge are fixed for the process, so a
    /// result cannot outlive its setting. A switch made changeable at run time must clear this
    /// (R2 06:08).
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
    /// GFX12 fixed-function templates by the registers they are made from.
    templates: Mutex<gfx12_state::TemplateCache>,
    /// The guest programs in use, by address.
    codes: Mutex<ProgramCodes>,
    /// What a program does, by (stage, code base, rsrc1, rsrc2, wave, code identity).
    plans: Mutex<HashMap<(u8, u64, u32, u32, u8, u64), Result<Arc<StagePlan>, String>>>,
    /// Draws whose PS reads its images through a host image table.
    pub(super) table_draws: AtomicU64,
    /// Draw progress probe (DS_NATIVE_DRAW_PROBE=1): each draw's number written at its end.
    probe: OnceLock<Option<GpuBuf>>,
}

thread_local! {
    /// Private colour targets the current node rendered, marked rendered when it is accepted.
    static NODE_RENDERED: std::cell::RefCell<Vec<Gfx12ColourKey>> = const { std::cell::RefCell::new(Vec::new()) };

    /// DS_NATIVE_DRAW_LOG=display: the current draw's PS resource line.
    static LAST_PS: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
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

/// Guest programs by address, each with an identity that is new whenever its words are
/// (REUSE-MAP P10/P11: Vulkan's decoded program by address and registration number). A program
/// was copied, hashed twice and compared for each stage of each draw.
/// Vulkan's trap: it does not notice code overwritten in place under one registration. Here the
/// words are compared again at the first use in each flip, and at every use of a program no
/// shader object names.
#[derive(Default)]
struct ProgramCodes {
    known: HashMap<u64, ProgramCode>,
    next: u64,
}

struct ProgramCode {
    registration: Option<u64>,
    flip: u64,
    id: u64,
    words: Arc<[u32]>,
}

impl ProgramCodes {
    /// The words at `code_base` and their identity (None: not readable).
    fn get(&mut self, host: &dyn super::NativeHost, code_base: u64, flip: u64) -> Option<(u64, Arc<[u32]>)> {
        let registration = host.program_registration(code_base);
        if let Some(code) = self.known.get_mut(&code_base) {
            let current = registration.is_some() && (code.registration, code.flip) == (registration, flip);
            if current || host.program_matches(code_base, &code.words) {
                (code.registration, code.flip) = (registration, flip);
                return Some((code.id, code.words.clone()));
            }
        }
        let words = host.program(code_base)?;
        if self.known.len() >= 65536 {
            self.known.clear();
        }
        let id = self.next;
        self.next += 1;
        self.known.insert(code_base, ProgramCode { registration, flip, id, words: words.clone() });
        Some((id, words))
    }
}

/// An identity as a stage key's code part.
fn code_part(id: u64) -> [u32; 2] {
    [id as u32, (id >> 32) as u32]
}

type StageKey = (u8, u64, u32, u32, u8, bool, Vec<Option<Vec<u32>>>, Vec<(u32, u32)>);

#[derive(Clone)]
struct Stage {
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
        // SAFETY: the engine keeps this backing (`Gfx::gfx12`) for the life of the process.
        unsafe { crate::watchdog::note_own_labels(label.va, label.cpu, 4096) };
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
    let (bytes, layout) = match (info, info >> 2 & 31) {
        (0x0004_0730, _) => (8, ColorLayout::Linear),
        // Every single-plane colour format (GFX11/12 keep the GFX10 CB format numbers): its
        // number type, swap and clamp bits move as for 8_8_8_8.
        (_, format) if info & 3 == 0 => {
            let bytes = cb_format_bytes(format)?;
            (bytes, ColorLayout::LinearColour { info: format | (info & 0x0007_9f00), bytes: bytes as u8 })
        }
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
        return Err(format!("tiled target, no private layout ({}x{} INFO {guest_info:#x} VIEW {:#x} ATTRIB {:#x} ATTRIB2 {dims:#x} ATTRIB3 {:#x})",
            (dims >> 14 & 0x3fff) + 1, (dims & 0x3fff) + 1, colour.view, colour.attrib, colour.attrib3));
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

/// SH bank indices of the stage registers: (PGM_LO, RSRC1, USER_DATA_0).
const ES: (usize, usize, usize) = (0xC8, 0x8A, 0x8C);
const PS: (usize, usize, usize) = (0x08, 0x0A, 0x0C);

/// RSRC1's VGPRS field for a program using `vgprs`. One block is the least there is: a depth-only
/// draw's pixel shader may use none, and a field that wrapped to its maximum asks for more than a
/// wave can have, so the wave never starts and the draw never ends.
fn vgpr_blocks(vgprs: u32, wave: u8) -> u32 {
    (vgprs.max(1) - 1) / if wave == 32 { 8 } else { 4 }
}

/// SPI writes the addressed inputs before the first PS instruction. The
/// lifted code can leave some of those registers unused. Allocate for both.
fn pixel_vgpr_blocks(used: u32, input_addr: u32, wave: u8) -> u32 {
    // Perspective and linear barycentrics take pairs, pull model takes a
    // triple. Line stipple and the position/coverage inputs take one each.
    let inputs = 2 * (input_addr & 0x77).count_ones()
        + 3 * ((input_addr >> 3) & 1)
        + (input_addr & 0xff80).count_ones();
    vgpr_blocks(used.max(inputs), wave)
}

/// The first resolved input of a stage that is not wholly live in the VM: a wave reading unmapped
/// memory may never end, and the queue then waits for it for good. Null descriptors read nothing;
/// of an image only the first page is checked (its views may be read through a host copy).
fn dead_input(resources: &[rdna::analysis::Resource], descriptors: &[Option<Vec<u32>>], scalar: &[(u64, u64)],
    live: impl Fn(u64, u64) -> bool) -> Option<(&'static str, u64, u64)> {
    if let Some((va, len)) = super::outside_vm(scalar, &live) {
        return Some(("scalar load", va, len));
    }
    resources.iter().zip(descriptors).find_map(|(resource, words)| {
        let words = words.as_deref()?;
        let (what, va, len) = match (resource.kind, words) {
            (ResKind::Buffer, &[lo, hi, records, _]) => {
                let stride = u64::from((hi >> 16) & 0x3fff).max(1);
                ("V#", u64::from(lo) | u64::from(hi & 0xffff) << 32, stride * u64::from(records))
            }
            (ResKind::Image, words) if words.len() == 8 => ("T#", rdna::reenc::tsharp_base(words.try_into().unwrap()), 4096),
            _ => return None,
        };
        (va != 0 && len != 0 && !live(va, len)).then_some((what, va, len))
    })
}

/// Sampled 2D views of memory the guest maps nothing of become the constant zero texel, as Vulkan
/// gives such a texture an image of zeros (images.rs, partial_residency_note; R2 09:13Z). The
/// texel's layout is one no stage reads in place, so the stage reads it through its image table
/// or is refused as before. A partly mapped view, a written one and other dimensions stay as
/// they are (refused). Returns how many.
fn null_unmapped_views(resources: &[rdna::analysis::Resource], descriptors: &mut [Option<Vec<u32>>], empty: impl Fn(u64, u64) -> bool) -> usize {
    let mut nulls = 0;
    for (resource, words) in resources.iter().zip(descriptors) {
        if resource.kind != ResKind::Image || resource.written || resource.runtime || resource.picked || resource.open {
            continue;
        }
        let Some(raw) = words.as_deref().and_then(|w| <[u32; 8]>::try_from(w).ok()) else { continue };
        if raw[3] >> 28 != 9 || rdna::reenc::tsharp_base(&raw) == 0 || super::native_table::gfx12_constant_texel(raw).is_some()
            || !empty(rdna::reenc::tsharp_base(&raw), 4096)
        {
            continue;
        }
        let texture = crate::native_images::GuestTexture::decode(raw);
        let Ok(surface) = crate::native_images::GuestSurface::plan(texture, Some(super::native_table::GUEST_PIPES_LOG2)) else { continue };
        let range = surface.range();
        if empty(range.start, range.end - range.start) {
            *words = Some(ZERO_TEXEL.to_vec());
            nulls += 1;
        }
    }
    nulls
}

/// `gfx12_constant_texel`'s descriptor with every channel zero, at no address.
const ZERO_TEXEL: [u32; 8] = [0, 0x0010_0000, 0, 0x9050_0000, 0, 0x0070_0000, 0, 0];

/// Why a range is not live: the guest maps it and the GPU VM does not (ours to fix), or the
/// guest itself has nothing there (or has unmapped it).
fn dead_why(unbacked: &[(u64, u64)]) -> &'static str {
    if unbacked.is_empty() { "not mapped by the guest" } else { "mapped by the guest, not in the GPU VM" }
}

// The table relocates PRIM_MASK in scalar registers. On the direct GFX12
// path the guest SPI_PS_INPUT masks are emitted unchanged, so interpolants
// and position retain their VGPRs. Leave room for the aligned table pointer.
fn gfx12_ps_table_entry([ena, addr]: [u32; 2], wave: u8, rsrc2: u32) -> bool {
    wave == 64 && rsrc2 & 1 == 0 && gfx12_state::ps_user_sgprs(rsrc2) <= 30
        && ena != 0 && ena & !addr == 0 && addr <= 0xffff
}

// A 2D reader can also sample a volume. The existing GFX12 shadow can
// represent one mip of a volume, and still validates format and extent.
fn gfx12_static_view(words: Option<&[u32]>) -> bool {
    words.is_some_and(|w| w.len() == 8 && match w[3] >> 28 {
        9 => w[4] == 0,
        10 => w[4] >> 13 == 0 && w[5] & 0xf0 == 0 && w[3] & 0xff000 == 0,
        _ => false,
    })
}

// One ordinary array storage resource, with every other image instruction
// addressing a 2D view. In particular, no untracked buffer/global writes,
// atomics or stores through a second handle. Verify instruction dimensions
// from the code: static image resources do not retain their DIM field.
fn ps_array_store(code: &[rdna::Inst], plan: &rdna::analysis::Plan) -> Option<usize> {
    let mut writers = plan.resources.iter().enumerate().filter(|(_, r)| r.written);
    let (slot, writer) = writers.next()?;
    if writers.next().is_some() || writer.kind != ResKind::Image || writer.atomic {
        return None;
    }
    let mut stored = false;
    for i in code {
        if i.enc != rdna::Enc::Mimg {
            if rdna::translate::writes_memory(std::slice::from_ref(i)) { return None; }
            continue;
        }
        let &(index, _) = plan.inst_res.get(&i.pc)?;
        let name = i.base_name()?;
        if index == slot {
            if i.mimg_dim() != 5 || !matches!(name, "image_load" | "image_store") { return None; }
            stored |= name == "image_store";
        } else if i.mimg_dim() != 1 || !(name == "image_load" || name.starts_with("image_sample")) {
            return None;
        }
    }
    stored.then_some(slot)
}

/// (resource, DIM) of every image instruction; None when one is not a plain read or its
/// resource is not known. Static image resources do not retain their DIM field.
fn image_reads(code: &[rdna::Inst], plan: &rdna::analysis::Plan) -> Option<Vec<(usize, u32)>> {
    code.iter().filter(|i| i.enc == rdna::Enc::Mimg).map(|i| {
        let &(index, _) = plan.inst_res.get(&i.pc)?;
        let name = i.base_name()?;
        ["image_sample", "image_load", "image_gather4", "image_get_lod"].iter().any(|read| name.starts_with(read))
            .then_some((index, i.mimg_dim()))
    }).collect()
}

/// Whether every image a stage reads is a 2D, volume or 2D-array view the image table can
/// produce, read with that view's own dimension (a volume also as 2D, its first slice).
fn gfx12_table_views(reads: &[(usize, u32)], descriptors: &[Option<Vec<u32>>]) -> bool {
    !reads.is_empty() && reads.iter().all(|&(slot, dim)| {
        let words = descriptors.get(slot).and_then(|d| d.as_deref());
        match dim {
            1 => gfx12_static_view(words),
            2 => words.is_some_and(|w| w.get(3).is_some_and(|w| w >> 28 == 10)) && gfx12_static_view(words),
            5 => words.and_then(|w| w.try_into().ok()).is_some_and(gfx12_sampled_array),
            _ => false,
        }
    })
}

/// The guest ranges a GFX12 draw stage reads directly, per resource: V#s always, and with
/// `images` the surfaces of its read-only images (samplers read nothing). A written image of
/// a PS storage draw is its table's (its own writer ticket), neither a read nor a write here.
fn gfx12_direct_reads(images: bool, storage: bool, buffer_ends: &[u64], resources: &[rdna::analysis::Resource], descriptors: &[Option<Vec<u32>>],
    live: impl Fn(u64, u64) -> bool) -> Result<Vec<(u64, u64)>, String> {
    let mut reads = Vec::new();
    for (slot, (resource, words)) in resources.iter().zip(descriptors).enumerate() {
        if storage && resource.written {
            continue;
        }
        if images && !resource.written && !resource.runtime && !resource.picked {
            if resource.kind == ResKind::Sampler && words.as_ref().is_some_and(|w| w.len() == 4) {
                continue;
            }
            if resource.kind == ResKind::Image {
                let raw = words.as_deref().and_then(|w| w.try_into().ok()).ok_or("GFX12 draw image is unresolved")?;
                if super::native_table::gfx12_constant_texel(raw).is_some() {
                    continue;
                }
                let texture = crate::native_images::GuestTexture::decode(raw);
                let surface = crate::native_images::GuestSurface::plan(texture, Some(super::native_table::GUEST_PIPES_LOG2))
                    .map_err(|why| format!("GFX12 draw image source: {why}"))?;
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
        let extent = u64::from(stride.max(1)) * u64::from(*records);
        if buffer_ends.get(slot).is_some_and(|&end| end > extent) {
            return Err("GFX12 scalar buffer read exceeds its V#".into());
        }
        let len = extent + 15;
        if base == 0 || *records == 0 || !live(base, len) {
            return Err("GFX12 draw V# lies outside the live VM".into());
        }
        reads.push((base, len));
    }
    Ok(reads)
}

/// As `gfx12_table_views`, with at least one view that has no in-place form on GFX12.
fn gfx12_reads_arrays(reads: &[(usize, u32)], descriptors: &[Option<Vec<u32>>]) -> bool {
    reads.iter().any(|&(_, dim)| dim != 1) && gfx12_table_views(reads, descriptors)
}

/// Puts the image table's address in the user SGPR pair the primitive stage reads it from:
/// after the guest's own user data, and before the attribute ring's V# when there is one.
fn put_es_table(user: &mut Vec<u32>, guest: usize, ring: Option<u32>, at: u16, host_user: u16, va: u64) -> Result<(), String> {
    let at = at as usize;
    if at < guest || at + 2 != host_user as usize || ring.is_some_and(|ring| (ring as usize) < at + 2) {
        return Err("GFX12 draw has no executable ES image-table ABI".into());
    }
    if ring.is_none() {
        user.resize(at + 2, 0);
    }
    user[at..at + 2].copy_from_slice(&[va as u32, (va >> 32) as u32]);
    Ok(())
}

fn ps_storage_surface(words: [u32; 8]) -> Option<std::ops::Range<u64>> {
    let texture = crate::native_images::GuestTexture::decode(words);
    // Full, single-mip R32_UINT array. Require identity R, no metadata
    // or slice offset. Keep the same linear shadow as the compute path.
    if texture.format() != 20 || words[3] >> 28 != 13 || words[3] & 0xfffff != 0x204
        || words[4] >> 13 != 0 || words[5] & 0xf0 != 0 || words[1] & 0xfff00 != 0
    {
        return None;
    }
    let plan = crate::native_images::LinearImagePlan::new(GfxLevel::Gfx12, texture, Some(super::native_table::GUEST_PIPES_LOG2)).ok()?;
    Some(plan.guest_range())
}

// A private table store is visible to a later indirect command read once
// written back. Track it separately from direct VM destinations, as for CS.
fn note_ps_storage_writes(views: &[(usize, [u32; 8], bool)]) {
    for &(_, words, written) in views {
        if written {
            match ps_storage_surface(words) {
                Some(r) => super::note_shader_writes(Some(&[(r.start, r.end - r.start)])),
                None => super::note_shader_writes(None),
            }
        }
    }
}

/// A non-display stage that loads descriptors from memory without a proof of those loads.
fn memory_loads_unproved(display: bool, plan: &StagePlan) -> bool {
    !display && plan.loads_memory && plan.scalar_loads.is_none()
}

fn ps_storage_enabled() -> bool {
    static PS_STORAGE: OnceLock<bool> = OnceLock::new();
    *PS_STORAGE.get_or_init(|| std::env::var("DS_NATIVE_GFX12_PS_STORAGE").as_deref() == Ok("1"))
}

// A storage draw needs both stages' reads for the array alias check. Plain
// S_LOADs go through descriptor_snapshot. Immediate S_BUFFER_LOADs use the
// same closed V# ranges as vector reads, provided the full load fits.
fn storage_draw_loads(plan: &rdna::analysis::Plan, code: &[rdna::Inst], ends: &mut [u64])
    -> Option<Vec<super::ScalarLoad>>
{
    let mut loads = Vec::new();
    for i in code.iter().filter(|i| i.enc == rdna::Enc::Smem) {
        let bytes = match i.base_name()? {
            "s_buffer_load_dword" => 4,
            "s_buffer_load_dwordx2" => 8,
            "s_buffer_load_dwordx4" => 16,
            "s_buffer_load_dwordx8" => 32,
            "s_buffer_load_dwordx16" => 64,
            _ => {
                loads.push(super::plain_scalar_load(i, plan).ok()?.clone());
                continue;
            }
        };
        let offset = u64::try_from(i.smem_offset()).ok()?;
        if offset % 4 != 0 || i.smem_soffset() != rdna::OP_NULL || rdna::bits(i.w0, 13, 5) != 0 {
            return None;
        }
        let &(slot, _) = plan.inst_res.get(&i.pc)?;
        if plan.resources.get(slot)?.kind != ResKind::Buffer { return None; }
        let end = ends.get_mut(slot)?;
        *end = (*end).max(offset + bytes);
    }
    Some(loads)
}

/// What a draw needs to know of a stage's program besides its words: decoding and analysing it
/// takes far longer than the rest of a draw, and a title's programs are few.
struct StagePlan {
    resources: Vec<rdna::analysis::Resource>,
    buffer_ends: Vec<u64>,
    scalar_loads: Option<Vec<super::ScalarLoad>>,
    pixel_writes_memory: bool,
    array_store: Option<usize>,
    /// Every instruction is known and none stores, and no resource is written.
    writes_nothing: bool,
    /// Reads memory through addresses that are not in a descriptor.
    loads_memory: bool,
    /// A buffer access adds a scalar register to its address.
    register_offset: bool,
    /// The image resource and dimension of every image instruction, when all only read
    /// through one known view each (`image_reads`).
    image_reads: Option<Vec<(usize, u32)>>,
    /// For descriptor classes (GFX12 primitive stages: placed stages keyed by class).
    classes: rdna::reenc::GraphicsClassPlan,
}

impl StagePlan {
    // Run before either stage cache. Even the [2, 2] colour-reader path
    // must never supply a writable table proof from resource.written alone.
    fn ps_storage(&self, descriptors: &[Option<Vec<u32>>], enabled: bool)
        -> Result<Option<std::ops::Range<u64>>, String>
    {
        if !self.resources.iter().any(|r| r.written && matches!(r.kind, ResKind::Image | ResKind::ImageTable)) {
            return Ok(None);
        }
        let allowed = enabled && self.resources.len() == descriptors.len()
            && self.resources.iter().zip(descriptors).all(|(r, d)| !r.runtime && !r.picked && !r.open
                && match r.kind {
                    ResKind::Buffer | ResKind::Sampler => !r.written,
                    ResKind::Image => r.written || d.as_deref().is_some_and(|w| w.len() == 8 && w[3] >> 28 == 9 && w[4] == 0),
                    _ => false,
                });
        let surface = self.array_store.filter(|_| allowed).and_then(|slot|
            ps_storage_surface(descriptors.get(slot)?.as_deref()?.try_into().ok()?));
        surface.map(Some).ok_or_else(|| "GFX12 PS image write lacks storage admission".into())
    }

    fn new(words: &[u32], launch: GraphicsLaunch) -> Result<Self, String> {
        let plan = GraphicsPlan::new(words, launch).map_err(|e| e.0)?;
        let code = rdna::decode_words(words).map_err(|e| e.0)?;
        let mut buffer_ends = Vec::new();
        // (CODEX 07:01: the load proof on every GFX12 draw, storage on or off: a vertex
        // stage whose descriptor is loaded from memory keeps its known ranges.)
        let scalar_loads = if launch.host == NativeGfx::Gfx12 {
            buffer_ends.resize(plan.resources().resources.len(), 0);
            storage_draw_loads(plan.resources(), &code, &mut buffer_ends)
        } else {
            scalar_read_uses(plan.resources(), &code)
        };
        Ok(Self {
            scalar_loads,
            buffer_ends,
            pixel_writes_memory: plan.pixel_writes_memory(),
            array_store: ps_array_store(&code, plan.resources()),
            writes_nothing: !code.is_empty() && !rdna::translate::writes_memory(&code)
                && !code.iter().any(|i| i.name().is_none_or(|name| name.contains("_store") || name.contains("_atomic")))
                && !plan.resources().resources.iter().any(|resource| resource.written),
            loads_memory: !plan.resources().loads.is_empty(),
            register_offset: code.iter().any(|i| i.enc == rdna::Enc::Mubuf && i.buf_soffset() != rdna::OP_NULL && i.buf_soffset() != 128),
            image_reads: image_reads(&code, plan.resources()),
            resources: plan.resources().resources.clone(),
            classes: plan.class_plan(),
        })
    }
}

impl NativeBackend {
    pub(super) fn draw(&self, list: &WorkList, work: &guest_gpu::worklist::Work, draw: Draw, lane: sync::QueueId) -> Result<(Item, super::Access), String> {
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
        let read = |a: u32| {
            let (k, base, words) = match a {
                0x28000..0x29000 => (0, 0x28000, 0x400),
                0xB000..0xB800 => (1, 0xB000, 0x200),
                0x30000..0x31000 => (2, 0x30000, 0x400),
                _ => return 0,
            };
            let i = ((a - base) / 4) as usize;
            if i < words { dense[k][i] } else { 0 }
        };
        super::time("draw: registers", t_start.elapsed());
        let sh = |i: usize| list.register(state, Bank::Shader, i);
        if fixed_draw_has_no_effect(&read) {
            let stage_writes = self.no_attachment_draw_writes(&sh, &read);
            if empty_storage_writes(stage_writes.as_deref()) {
                self.graphics.no_ops.fetch_add(1, Ordering::Relaxed);
                return Ok((Item::Raw(Vec::new()), Access { reads: Some(Vec::new()), writes: stage_writes }));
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
            if crate::watchdog::diag_off("draws") {
                return Err(format!("{at:#x}: refused by DS_NATIVE_DIAG_OFF"));
            }
            if work.node.predicated() {
                gfx12_state::warn_bringup("draw predication approximated as enabled".into());
            }
            if control.num_instances > 1 {
                gfx12_state::warn_bringup("instanced draw uses bring-up shader ABI".into());
            }
            let result = self.draw_gfx12(&regs, &read, &sh, count, control.num_instances.max(1), native_index, indirect);
            let base = u64::from(read(0x28c60)) << 8 | u64::from(read(0x28e40) & 0xff) << 40;
            let code = |i: usize| u64::from(sh(i)) << 8 | u64::from(sh(i + 1) & 0xff) << 40;
            let (es, ps) = (code(ES.0), code(PS.0));
            static LOG_DISPLAY: OnceLock<bool> = OnceLock::new();
            static LOG_PS: OnceLock<Option<u64>> = OnceLock::new();
            let display = *LOG_DISPLAY.get_or_init(|| std::env::var("DS_NATIVE_DRAW_LOG").as_deref() == Ok("display"))
                && self.host.is_display_buffer(base);
            let targeted = *LOG_PS.get_or_init(|| std::env::var("DS_NATIVE_DRAW_LOG_PS").ok()
                .and_then(|value| u64::from_str_radix(value.trim_start_matches("0x"), 16).ok())) == Some(ps);
            if display || targeted {
                let outcome = result.as_ref().err().map_or("emitted", String::as_str);
                let shape = read(0x28ec0);
                // Keep room for title and attract passes after the repeated startup draws.
                static DISPLAY_LOGGED: OnceLock<Mutex<std::collections::HashSet<(u64, u64, u64, u32, u32, String)>>> = OnceLock::new();
                let mut seen = DISPLAY_LOGGED.get_or_init(Default::default).lock().unwrap();
                if seen.len() < 128 && seen.insert((base, es, ps, shape, count, outcome.into())) {
                    let words: Vec<_> = [0x28040, 0x28044, 0x28238, 0x2823c, 0x286cc, 0x286d0, 0x286d8,
                        0x28714, 0x28800, 0x28808, 0x28c70, 0x28c78, 0x28ec0, 0x28ee0, 0x30908]
                        .into_iter().map(|reg| format!("{reg:x}={:x}", read(reg))).collect();
                    let pass = if display { "display" } else { "targeted" };
                    eprintln!("gfx1201 {pass} draw at {at:#x} dst {base:#x} ES {es:#x} PS {ps:#x} count {count}: {outcome} ({})", words.join(" "));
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
        let ps = self.gfx_stage(GraphicsStage::Pixel, PS, ps_wave, &sh, &read, None).map_err(|e| format!("{at:#x}: PS: {e}"))?;
        super::time("draw: PS stage", t0.elapsed());
        let t_state = Instant::now();
        let ring = self.graphics.ring.get_or_init(|| GpuBuf::new(&self.dev, attr_ring_bytes(self.dev.info.num_se), false, false)).as_ref().map_err(|e| format!("attribute ring: {e}"))?;

        let granule = vgpr_blocks;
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
        if let Some(t) = &ps.1.table {
            let t0 = Instant::now();
            let (va, _) = self.table_for(&t.views, t.slots).map_err(|e| format!("{at:#x}: PS image table: {e}"))?;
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
            DepthPass::Resummarize => return Ok((Item::Raw(Vec::new()), super::Access { reads: Some(Vec::new()), writes: Some(Vec::new()) })),
            DepthPass::NeedsHtile(bits) => return Err(format!("{at:#x}: depth metadata pass (DB_RENDER_CONTROL {bits:#x}; no native depth yet)")),
        }
        // (First picture, MAIN 19:5x: no hang above all.) The admission the in-process replace
        // path proved, and its overlay: colour targets at their guest addresses with the guest
        // swizzle but no DCC/CMASK/FMASK. Conversion and admission are memoized (StateCache).
        let t0 = Instant::now();
        let mut s = self.graphics.states.lock().unwrap().convert(&regs).map_err(|e| format!("{at:#x}: state: {e}"))?;
        super::time("draw: state convert", t0.elapsed());
        let t0 = Instant::now();
        // Only the targets the PS really writes (R2 21:30: an export-free PS with CB_TARGET_MASK
        // all ones over six aliased targets hung the GFX ring and forced a MODE2 reset).
        let effective = effective_target_mask(read(0x28238), read(0x2823c), read(0x28714));
        let display = self.host.display_buffers().ok_or(DISPLAY_UNKNOWN)?;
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
                if display.contains(&base) {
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
        let ps_p = reemit::Program { va: ps.1.va, rsrc1: (ps_rsrc1 & !0x3f) | pixel_vgpr_blocks(ps.1.vgprs, read(0x286d0), ps_wave), rsrc2: ps_rsrc2, user: ps_user };
        s.overlay(&es_p, &ps_p, &targets);
        s.set(0x28238, &[effective]);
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
        if display_log && started.elapsed() > Duration::from_secs(20)
            && targets.iter().flatten().any(|t| match std::env::var("DS_NATIVE_DRAW_LOG_TARGET").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()) {
                Some(va) => t.va == va,
                None => self.host.is_display_buffer(t.va),
            })
            && DISPLAY_LOGGED.fetch_add(1, Ordering::Relaxed) < 64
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
        let instances = control.num_instances.max(1);
        match (&indirect, index) {
            // The CP reads the counts from the guest's arguments (ES user data sits at the same
            // host registers as the guest's, so the base-vertex/instance locations carry over).
            (Some(indirect), _) => indirect.emit(&mut ib, native_index, es_user_words),
            (None, Some((va, max))) => {
                let size = index_size(list.register(state, Bank::Uconfig, guest_gpu::opcodes::REG_VGT_INDEX_TYPE as usize))?;
                ib.draw_indexed(va, max, count, size, instances)
            }
            (None, None) => ib.draw_auto(count, instances),
        }
        ib.flush_cb();
        let n = self.graphics.draws.fetch_add(1, Ordering::Relaxed) + 1;
        // Each draw ends with an end-of-pipe write of its number (with GL2 write-back): without
        // it the next draw's CLEAR_STATE and preamble meet this one in flight and the GFX ring
        // hangs (title, flip 3). DS_NATIVE_DRAW_PROBE=1 also watches the number from the CPU.
        if let Some(p) = self.graphics.probe.get_or_init(|| {
            let b = GpuBuf::new(&self.dev, 4096, false, false).ok()?;
            if probe_on() {
                monitor(b.cpu as usize);
            }
            Some(b)
        }) {
            ib.release(p.va, Some(n), false, true);
        }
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
        if !self.gfx.is_gfx12() {
            mark_host_tiled_targets(&read);
        }
        Ok((Item::Raw(ib.w), super::Access { reads: Some(indirect.as_ref().map_or_else(Vec::new, indirect_reads)), writes }))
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

    /// `DS_NATIVE_DUMP_TARGETS=FLIP[,FLIP...]:DIR` (diagnosis): the bytes of every private colour
    /// and depth surface at those flips, as DIR/FLIP-colour-BASE-WxHxBYTES.raw (rows without
    /// padding) and DIR/FLIP-depth-BASE-WxHxFORMATxLAYERS.raw (64 KiB 2D). Draws still running
    /// may be half in them. `heavy=N` for the flips: the 2nd, 8th and 16th flip of more than N
    /// draws (a level's first frames, whose flip numbers differ from run to run). `cs=ADDR` first
    /// in a list of flips (hex): also the first flip whose image-table dispatches run that
    /// program, and the 2nd and 10th after it (what a history holds at its very first use).
    pub(super) fn dump_private_targets(&self, flip: u64) {
        static AT: OnceLock<Option<(DumpFlips, std::path::PathBuf)>> = OnceLock::new();
        let Some((flips, dir)) = AT.get_or_init(|| {
            let value = std::env::var("DS_NATIVE_DUMP_TARGETS").ok()?;
            let (flips, dir) = value.split_once(':')?;
            let flips = DumpFlips::parse(flips);
            if let DumpFlips::Program(program, ..) = &flips {
                DUMP_PROGRAM.store(*program, Ordering::Relaxed);
            }
            Some((flips, dir.into()))
        }) else { return };
        if !flips.due(flip, self.graphics.draws.load(Ordering::Relaxed), DUMP_PROGRAM_RAN.load(Ordering::Relaxed)) {
            return;
        }
        let write = |name: String, buffer: &GpuBuf, bytes: u64| {
            let mut data = vec![0; bytes.min(buffer.size) as usize];
            buffer.read(0, &mut data);
            if let Err(e) = std::fs::create_dir_all(dir).and_then(|_| std::fs::write(dir.join(&name), data)) {
                eprintln!("native target dump {name}: {e}");
            }
        };
        for (&(base, w, h, bytes), shadow) in self.graphics.gfx12_colours.lock().unwrap().iter() {
            write(format!("{flip}-colour-{base:x}-{w}x{h}x{bytes}{}.raw", if shadow.rendered { "" } else { "-outdated" }),
                &shadow.buffer, u64::from(w) * u64::from(h) * bytes);
        }
        for (&(z, s, w, h, format), surface) in self.graphics.gfx12_depths.lock().unwrap().iter() {
            write(format!("{flip}-depth-{:x}-{w}x{h}x{format}x{}.raw", if z != 0 { z } else { s }, surface.layers()), surface.buffer(), u64::MAX);
        }
        self.dump_shadows(flip, dir);
        eprintln!("native target dump at flip {flip}: done");
    }

    /// The node that rendered `NODE_RENDERED`'s private colour targets was accepted.
    pub(super) fn commit_node_rendered(&self) {
        let keys = NODE_RENDERED.with(|r| std::mem::take(&mut *r.borrow_mut()));
        if keys.is_empty() {
            return;
        }
        let mut shadows = self.graphics.gfx12_colours.lock().unwrap();
        for key in keys {
            if let Some(shadow) = shadows.get_mut(&key) {
                shadow.rendered = true;
            }
        }
    }

    pub(super) fn invalidate_gfx12_colours(&self, start: u64, end: u64) {
        if self.gfx.is_gfx12() {
            for (&(base, _, _, _), shadow) in self.graphics.gfx12_colours.lock().unwrap().iter_mut() {
                if colour_overwritten(base, shadow.buffer.size, start, end) {
                    shadow.rendered = false;
                }
            }
        }
    }

    /// A positive empty write set can be established before any descriptor
    /// reads if neither stage contains a storage-writing instruction.
    fn no_attachment_draw_writes(&self, sh: &dyn Fn(usize) -> u32, read: &dyn Fn(u32) -> u32) -> Option<Vec<(u64, u64)>> {
        let host = if self.gfx.is_gfx12() { NativeGfx::Gfx12 } else { NativeGfx::Gfx11 };
        for (stage, (lo, rsrc, _), wave) in [
            (GraphicsStage::Primitive, ES, if read(0x28b54) & (1 << 22) != 0 { 32 } else { 64 }),
            (GraphicsStage::Pixel, PS, if read(0x286d8) & (1 << 15) != 0 { 32 } else { 64 }),
        ] {
            let code_base = u64::from(sh(lo)) << 8 | u64::from(sh(lo + 1) & 255) << 40;
            if code_base == 0 && matches!(stage, GraphicsStage::Pixel) {
                continue;
            }
            let (id, words) = self.program_code(code_base)?;
            let launch = GraphicsLaunch { code_base, rsrc1: sh(rsrc), rsrc2: sh(rsrc + 1), wave, host, stage };
            if !self.stage_plan(id, &words, launch).ok()?.writes_nothing {
                return None;
            }
        }
        Some(Vec::new())
    }

    /// Submit a best-effort draw with only the attachment backing we can bind.
    fn draw_gfx12(&self, regs: &[(u32, u32)], read: &dyn Fn(u32) -> u32, sh: &dyn Fn(usize) -> u32, count: u32,
        instances: u32, index: Option<(u64, u32, u32)>,
        indirect: Option<gfx12_state::BringupIndirect>) -> Result<(Item, Access), String> {
        let mut start = Instant::now();
        let mut lap = |name: &'static str| {
            super::time(name, start.elapsed());
            start = Instant::now();
        };
        let exports = read(0x28714);
        let shader_mask = effective_target_mask(u32::MAX, read(0x2823c), exports);
        let target_mask = read(0x28238) & shader_mask;
        let mut spans = Access { reads: Some(Vec::new()), writes: Some(Vec::new()) };
        let mut rendered_shadows = Vec::new();
        let mut into_shadows = Vec::new();
        let mut render_targets = Vec::new();
        let mut unbound_colours = Vec::new();
        // (Guest base, backing, bytes) of the targets with a private layout: a metadata clear.
        let mut dcc_bound: Vec<(u64, u64, u64)> = Vec::new();
        // (MAIN 08:11: a busy video port is no answer; the draw waits for one.)
        let display = self.host.display_buffers().ok_or(DISPLAY_UNKNOWN)?;
        let array = array_cb::ArrayCb::find(read, target_mask)
            .filter(|a| !display.contains(&a.base()));
        let mut colours = std::array::from_fn(|slot| {
            if array.as_ref().is_some_and(|a| a.contains(slot)) {
                return None;
            }
            let guest = color_regs(read, slot as u32);
            if !colour_slot_bound(target_mask, guest.info, slot as u32) {
                return None;
            }
            if !display.contains(&guest.base) {
                if let Some((key @ (base, width, height, bytes), layout)) = gfx12_colour_key(guest) {
                    // (R2 07:12, NATIVE 07:12: the zero lit targets.) A surface whose newest
                    // texels are in a native shadow (a compute pass wrote it through the image
                    // table) is rendered there, as on GFX11: a blend adds to the compute's result,
                    // and the shadow's readers see the draw. The private backing is then outdated,
                    // so samplers take the shadow too. (Without such a shadow: the private backing.)
                    // (Its write is a shader write published after encoding, as an array colour's,
                    // not a raw guest write: that would write the shadow back and leave it
                    // clean before this draw runs. MEM/R2 07:16.)
                    let data = u64::from(width) * u64::from(height) * bytes;
                    self.gfx12_colour_dcc_bound(base, guest.info, guest.dcc_base, data);
                    if !crate::watchdog::diag_off("colour-into-shadow")
                        && let Some(image) = self.latest_written_shadow(base)
                        && let Some(va) = image.linear_colour_va(width, height, bytes)
                    {
                        dcc_bound.push((base, va, data));
                        render_targets.push(base);
                        into_shadows.push(image);
                        return Some(ColorTarget { va, width, height, layout });
                    }
                    // (R2 08:24, aliasing: DS_NATIVE_COLOUR_AS_SHADOW=1, a colour target is a shadow
                    // of its guest surface like any written view, so copies over the same bytes
                    // follow one owner: overlap write-backs, refreshes, writers. Opt-in, measured.)
                    if colour_as_shadow()
                        && let Some(words) = colour_tsharp(base, width, height, bytes, guest.attrib3 >> 14 & 31)
                    {
                        match self.array_colour_shadow(words) {
                            Ok(image) => if let Some(va) = image.linear_colour_va(width, height, bytes) {
                                super::time("draw: colour target as a shadow", Duration::ZERO);
                                render_targets.push(base);
                                into_shadows.push(image);
                                return Some(ColorTarget { va, width, height, layout });
                            },
                            Err(e) => gfx12_state::warn_bringup(format!("colour slot {slot} as a shadow: {e}")),
                        }
                    }
                    if self.graphics.gfx12_colours.lock().unwrap().get(&key).is_some_and(|c| !c.rendered) {
                        super::time("draw: colour backing outdated, no shadow", Duration::ZERO);
                    }
                    match self.gfx12_colour_shadow(key, layout) {
                        Ok(target) => {
                            dcc_bound.push((base, target.va, data));
                            rendered_shadows.push(key);
                            render_targets.push(base);
                            let span = (base, u64::from(width) * u64::from(height) * bytes);
                            spans.writes.as_mut().unwrap().push(span);
                            // (Ordered as a write, but not a raw write of the guest's bytes there:
                            // `private_colour_span`.)
                            super::native_table::private_colour_span(span);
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
            let target = match gfx12_linear_target(read, slot as u32, |va| display.contains(&va)) {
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
        let depth = if crate::watchdog::diag_off("depth") { None } else {
            self.gfx12_depth(read, &depth_regs(read)).unwrap_or_else(|why| {
                gfx12_state::warn_bringup(why.clone());
                unbound_colours.push(format!("depth unbound: {why}"));
                None
            })
        };
        // (Its writes stay in the private surface: the guest's bytes there are as they were, and a
        // native shadow over them needs no write-back.)
        let prepare = |colours: &[Option<ColorTarget>; 8]| {
            let target = colours.iter().flatten().next().copied().unwrap_or_else(|| {
                // (A depth-only draw is as large as its depth surface.)
                if let Some((_, depth, _)) = &depth {
                    return ColorTarget { va: 0, width: depth.width, height: depth.height, layout: ColorLayout::Linear };
                }
                let dims = read(0x28ec0);
                ColorTarget { va: 0, width: (dims >> 14 & 0x3fff) + 1,
                    height: (dims & 0x3fff) + 1, layout: ColorLayout::Linear }
            });
            let template = self.graphics.templates.lock().unwrap().get(regs, target, count)?;
            Ok::<_, String>((target, template))
        };
        let prepared = if array.is_none() { Some(prepare(&colours)?) } else { None };
        lap("draw12: targets and state");
        let (_, es) = self.gfx_stage(GraphicsStage::Primitive, ES, 64, sh, read, Some((&mut spans, false)))?;
        lap("draw12: ES");
        static PROBE_MOVIE_UV: OnceLock<bool> = OnceLock::new();
        static FIRST_MOVIE_DRAW: OnceLock<Instant> = OnceLock::new();
        let probe_movie_uv = *PROBE_MOVIE_UV.get_or_init(|| std::env::var("DS_NATIVE_GFX12_MOVIE_UV").as_deref() == Ok("1"))
            && (u64::from(sh(ES.0)) << 8 | u64::from(sh(ES.0 + 1) & 255) << 40) == 0x308a26600
            && (u64::from(sh(PS.0)) << 8 | u64::from(sh(PS.0 + 1) & 255) << 40) == 0x308a26c00
            && count == 4 && exports == 4 && [read(0x286cc), read(0x286d0)] == [2; 2]
            // Preserve the initial movie frames for the usual picture check.
            && (4..6).contains(&FIRST_MOVIE_DRAW.get_or_init(Instant::now).elapsed().as_secs());
        let param_exports = es.ring.map_or(0, |ring| ring.param_exports);
        let ps = if probe_movie_uv {
            self.graphics.movie_uv.get_or_init(|| {
                eprintln!("gfx1201 movie UV probe: guest PS 0x308a26c00, NUM_INTERP {}, INPUT_CNTL_0 {:#x}, ES parameter exports {param_exports}",
                    read(0x286d8) & 63, read(0x28644));
                // Preserve the movie draw's ES, raster state, colour backing
                // and successor draws. Only replace the movie PS with a UV export.
                let listing = "
v_interp_p1_f32_e32 v2, v0, attr0.x
v_interp_p1_f32_e32 v3, v0, attr0.y
v_interp_p2_f32_e32 v2, v1, attr0.x
v_interp_p2_f32_e32 v3, v1, attr0.y
v_cvt_pkrtz_f16_f32_e32 v2, v2, v3
v_mov_b32_e32 v3, 0x3c000000
exp mrt0 v2, v2, v3, v3 done compr vm
s_endpgm
";
                let program = self.bridge.lift_graphics(self.gfx, 64, aco::GraphicsStage::Pixel, listing, 0)?;
                let placed = self.place(&program, Access::default())?;
                Ok(Stage { va: placed.va, vgprs: program.vgprs, bytes: (program.code.len() * 4) as u32,
                    ring: None, table: None })
            }).clone()?
        } else {
            self.gfx_stage(GraphicsStage::Pixel, PS, 64, sh, read, Some((&mut spans, true)))?.1
        };
        lap("draw12: PS");
        // Delay the full-array upload until both stages have been admitted.
        let array_image = if let Some(array) = array {
            render_targets.push(array.base());
            Some(array.bind(self, &mut colours, ps.table.as_ref(), &spans)?)
        } else {
            None
        };
        let (target, template) = match prepared {
            Some(pair) => pair,
            None => prepare(&colours)?,
        };
        if let (Some(reads), Some(writes)) = (&spans.reads, &spans.writes) {
            if writes.iter().any(|&(va, bytes)| reads.iter().any(|&(start, len)| {
                start < va.saturating_add(bytes) && va < start.saturating_add(len)
            })) {
                gfx12_state::warn_bringup("draw aliases colour target and shader input".into());
            }
        }
        let ps_rsrc2 = sh(PS.1 + 1);
        let ps_count = if probe_movie_uv { 0 } else { gfx12_state::ps_user_sgprs(ps_rsrc2) };
        if ps.ring.is_some() || ps_count > 32 {
            return Err("GFX12 draw has no executable pixel user-data ABI".into());
        }
        let mut ps_user: Vec<_> = (0..ps_count as usize).map(|i| sh(PS.2 + i)).collect();
        if let Some(table) = &ps.table {
            let (ptr, _) = self.table_for_gfx12_draw(&table.views, table.slots, &render_targets)
                .map_err(|e| format!("GFX12 display PS table: {e}"))?;
            ps_user.resize(table.user_sgpr as usize, 0);
            ps_user.extend([ptr as u32, (ptr >> 32) as u32]);
        }
        lap("draw12: PS table");
        let backing = self.graphics.gfx12.get_or_init(|| Gfx12Backing::new(&self.dev)).as_ref().map_err(Clone::clone)?;
        let mut es_user = gfx12_es_user_data(es.ring, sh(ES.1 + 1), |i| sh(ES.2 + i), backing.ring_desc)?;
        if let Some(table) = &es.table {
            let (ptr, _) = self.table_for_gfx12_draw(&table.views, table.slots, &render_targets)
                .map_err(|e| format!("GFX12 display ES table: {e}"))?;
            put_es_table(&mut es_user, gfx12_state::ps_user_sgprs(sh(ES.1 + 1)) as usize, es.ring.map(|r| r.user_sgpr),
                table.user_sgpr, table.host_user, ptr)?;
        }
        let es_count = es_user.len() as u32;
        let es_rsrc2 = ((es_count & 31) << 1) | ((es_count & 32) << 22);
        let es_p = reemit::Program { va: es.va, rsrc1: vgpr_blocks(es.vgprs, 64), rsrc2: es_rsrc2, user: es_user };
        let ps_count = ps_user.len() as u32;
        let ps_rsrc2 = ((ps_count & 31) << 1) | ((ps_count & 32) << 22);
        let ps_p = reemit::Program { va: ps.va, rsrc1: pixel_vgpr_blocks(ps.vgprs, read(0x286d0), 64), rsrc2: ps_rsrc2, user: ps_user };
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
        let (depth_key, depth, clears) = depth.map_or((None, None, Vec::new()), |(key, target, clears)| (Some(key), Some(target), clears));
        let bindings = gfx12_state::BringupBindings {
            depth,
            colours, target_mask, shader_mask, exports, instances, index, indirect,
            param_exports,
        };
        let (mut ib, label) = gfx12_state::encode_bringup_draw(ctx, draw, backing.rings, &bindings)?;
        lap("draw12: encode");
        // DS_NATIVE_DRAW_LOG=display and DS_NATIVE_DRAW_LOG_TARGET=VA (diagnosis, MAIN 07:32: the
        // NaN lit target): the first 64 GFX12 draws whose colour target is at VA, with their
        // ES/PS code, the bound target and the PS's resources.
        static TARGET_LOG: OnceLock<Option<u64>> = OnceLock::new();
        static TARGET_LOGGED: AtomicU64 = AtomicU64::new(0);
        // Also every draw onto a DS_NATIVE_DUMP_SHADOWS address in the flip after a dump.
        if self.logging_dumped() {
            for &base in render_targets.iter().filter(|&&base| native_table::dumped(base)) {
                let code = |at: usize| u64::from(sh(at)) << 8 | u64::from(sh(at + 1) & 255) << 40;
                eprintln!("native draw onto {base:#x}: es {:#x} ps {:#x} count {count} x {instances} blend0 {:#x} mask {target_mask:#x} into shadow {}\n  {}",
                    code(ES.0), code(PS.0), read(0x28780), !into_shadows.is_empty(), LAST_PS.with(|l| l.borrow().clone()));
            }
        }
        if let Some(va) = *TARGET_LOG.get_or_init(|| (std::env::var("DS_NATIVE_DRAW_LOG").as_deref() == Ok("display"))
            .then(|| std::env::var("DS_NATIVE_DRAW_LOG_TARGET").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())).flatten())
            && render_targets.contains(&va) && TARGET_LOGGED.fetch_add(1, Ordering::Relaxed) < 64
        {
            let code = |at: usize| u64::from(sh(at)) << 8 | u64::from(sh(at + 1) & 255) << 40;
            eprintln!("native gfx12 target draw {va:#x}: es {:#x} ps {:#x} count {count} targets {render_targets:x?} blend0 {:#x} cb_info0 {:#x}\n  {}",
                code(ES.0), code(PS.0), read(0x28780), read(0x28c70), LAST_PS.with(|l| l.borrow().clone()));
        }
        if let Some(image) = array_image {
            self.publish_array_colour(image);
        }
        for image in into_shadows {
            super::time("draw: colour rendered into its shadow", Duration::ZERO);
            self.publish_array_colour(image);
        }
        if let Some(table) = &ps.table {
            note_ps_storage_writes(&table.views);
        }
        for reason in unbound_colours {
            self.skipped.note_unbound_colour(&reason);
        }
        ib.wait_mem(ctx.label_va, label, u32::MAX, crate::pm4::Cmp::Equal);
        // (A check that cannot be made leaves the backing as it was, and is tried again.)
        let (colour_clears, checked, metadata_reads) = self.gfx12_colour_dcc_fills(&dcc_bound).unwrap_or_else(|why| {
            gfx12_state::warn_bringup(format!("colour metadata clear check: {why}"));
            (Vec::new(), Vec::new(), Vec::new())
        });
        if let Some(reads) = &mut spans.reads {
            reads.extend(metadata_reads);
        }
        if !clears.is_empty() {
            ib.w.splice(0..0, clears);
        }
        if !colour_clears.is_empty() {
            ib.w.splice(0..0, colour_clears);
        }
        self.gfx12_colour_dcc_drawn(&checked);
        if let (Some(key), Some(target)) = (depth_key, &bindings.depth) {
            self.gfx12_depth_drawn(key, target.slices);
        }
        // This queue orders the raster writes before any later draw's sampling. (Marked
        // rendered when the node is accepted: `commit_node_rendered`, MEM 07:41.)
        NODE_RENDERED.with(|r| r.borrow_mut().extend(rendered_shadows));
        self.graphics.draws.fetch_add(1, Ordering::Relaxed);
        Ok((Item::Raw(ib.w), spans))
    }

    /// The guest program at `code_base` and its identity (`ProgramCodes`).
    fn program_code(&self, code_base: u64) -> Option<(u64, Arc<[u32]>)> {
        let flip = self.skipped.flips.load(Ordering::Relaxed);
        self.graphics.codes.lock().unwrap().get(self.host.as_ref(), code_base, flip)
    }

    /// The graphics plan's resources, memoized by launch and code identity (the analysis was most
    /// of a cached stage's CPU time): code rewritten in place has another identity.
    /// The facts of the program `words`, worked out once for each program and launch.
    fn stage_plan(&self, id: u64, words: &[u32], launch: GraphicsLaunch) -> Result<Arc<StagePlan>, String> {
        let key = (launch.stage as u8, launch.code_base, launch.rsrc1, launch.rsrc2, launch.wave, id);
        if let Some(r) = self.graphics.plans.lock().unwrap().get(&key).cloned() {
            return r;
        }
        let r = StagePlan::new(words, launch).map(Arc::new);
        let mut plans = self.graphics.plans.lock().unwrap();
        if plans.len() > 16384 {
            plans.clear();
        }
        plans.insert(key, r.clone());
        r
    }

    fn gfx_stage(&self, stage: GraphicsStage, (lo, rsrc, user_at): (usize, usize, usize), wave: u8, sh: &dyn Fn(usize) -> u32, read: &dyn Fn(u32) -> u32, gfx12_access: Option<(&mut Access, bool)>) -> Result<(Option<Vec<(u64, u64)>>, Stage), String> {
        let plain_call = gfx12_access.is_none();
        let code_base = (sh(lo) as u64) << 8 | (sh(lo + 1) as u64 & 0xFF) << 40;
        if code_base == 0 {
            return Err("no program".into());
        }
        let (rsrc1, rsrc2) = (sh(rsrc), sh(rsrc + 1));
        let user: Vec<u32> = (0..32).map(|i| sh(user_at + i)).collect();
        // DS_NATIVE_DRAW_TIMES=1 (diagnosis): the steps of a stage in the CPU report.
        static TIMES: OnceLock<bool> = OnceLock::new();
        let times = *TIMES.get_or_init(|| std::env::var("DS_NATIVE_DRAW_TIMES").as_deref() == Ok("1"));
        let mut start = (times || super::FINE.with(|fine| fine.get())).then(Instant::now);
        let mut lap = |name: &'static str| {
            if let Some(begin) = &mut start {
                let elapsed = begin.elapsed();
                if times {
                    super::time(name, elapsed);
                } else if super::show_step(elapsed) {
                    super::step(&format!("stage {code_base:#x} {name}"), elapsed);
                }
                *begin = Instant::now();
            }
        };
        let (code_id, words) = self.program_code(code_base).ok_or("program code not readable")?;
        let host = if self.gfx.is_gfx12() { NativeGfx::Gfx12 } else { NativeGfx::Gfx11 };
        let launch = GraphicsLaunch { code_base, rsrc1, rsrc2, wave, host, stage };
        lap("snapshot");
        let plan = self.stage_plan(code_id, &words, launch)?;
        let resources = &plan.resources[..];
        let scalar_loads = if gfx12_access.is_some() { plan.scalar_loads.as_deref() } else { None };
        lap("plan");
        let (mut descriptors, _, scalar_reads) = descriptor_snapshot(self.host.as_ref(), resources, scalar_loads, &user, code_base, &mut None)?;
        lap("descriptors");
        if host == NativeGfx::Gfx12 {
            if null_unmapped_views(resources, &mut descriptors, |va, len| self.queues.vm().empty(va, len)) != 0 {
                super::time("draw: null view (unmapped texture)", Duration::ZERO);
            }
            // (Before the access checks: those stop at the first input they cannot describe.)
            let live = |va, len| self.queues.vm().gpu_live(va, len);
            if let Some((what, va, len)) = dead_input(resources, &descriptors, scalar_reads.as_deref().unwrap_or(&[]), live) {
                let why = dead_why(&self.queues.vm().unbacked_in(va, len));
                return Err(format!("GFX12 draw input is outside the live GPU VM (hang guard): {stage:?} {what} {va:#x}+{len:#x} ({why}), code {code_base:#x}"));
            }
        }
        let gfx12_access_checked = gfx12_access.is_some();
        let storage = if host == NativeGfx::Gfx12 && matches!(stage, GraphicsStage::Pixel) {
            plan.ps_storage(&descriptors, gfx12_access_checked && ps_storage_enabled()
                && gfx12_ps_table_entry([read(0x286cc), read(0x286d0)], wave, rsrc2)
                && !crate::watchdog::diag_off("ps-table"))?
        } else { None };
        if let Some((access, display)) = gfx12_access {
            let checked = (|| -> Result<(), String> {
                if (plan.pixel_writes_memory && storage.is_none()) || memory_loads_unproved(display, &plan) {
                    return Err("GFX12 draw uses shader writes or indirect scalar memory".into());
                }
                let reads = access.reads.as_mut().ok_or("GFX12 draw requires known shader reads")?;
                let scalar = scalar_reads.ok_or("GFX12 draw has unproved scalar reads")?;
                let earlier = reads.len();
                reads.extend(scalar);
                let direct = reads.len();
                // (CODEX 06:39: images and samplers of a primitive stage, read through its image
                // table, are its reads too, not an unproved V#: refusing them cleared the draw's
                // known ranges for the rest of the submission.)
                reads.extend(gfx12_direct_reads(display || matches!(stage, GraphicsStage::Primitive), storage.is_some(),
                    &plan.buffer_ends, resources, &descriptors, |va, len| self.queues.vm().gpu_live(va, len))?);
                if plan.register_offset {
                    return Err("GFX12 draw V# uses an unproved scalar offset".into());
                }
                if let Some(range) = &storage {
                    if !self.queues.vm().gpu_live(range.start, range.end - range.start)
                        || reads.iter().chain(access.writes.iter().flatten()).any(|&(va, n)|
                            range.start < va.saturating_add(n) && va < range.end)
                    {
                        return Err("GFX12 PS storage array overlaps another view or lies outside the live VM".into());
                    }
                }
                if let Some((va, len)) = outside_vm(reads, |va, len| self.queues.vm().gpu_live(va, len)) {
                    // (A PS storage draw is refused for it: the skip table's example names the range.)
                    let at = storage.as_ref().map_or(String::new(), |_| {
                        let from = match reads.iter().position(|&r| r == (va, len)) {
                            Some(i) if i < earlier => "earlier stage",
                            Some(i) if i < direct => "scalar load",
                            _ => "V# or T# range",
                        };
                        let why = dead_why(&self.queues.vm().unbacked_in(va, len));
                        format!(" ({from} {va:#x}+{len:#x}, {why}, code {code_base:#x})")
                    });
                    return Err(format!("GFX12 draw shader input lies outside the live VM{at}"));
                }
                Ok(())
            })();
            if let Err(error) = checked {
                if storage.is_some() { return Err(format!("GFX12 PS storage: {error}")); }
                gfx12_state::warn_bringup(error);
                *access = Access::default();
            }
        }
        if host == NativeGfx::Gfx11 && rdna::reenc::native_owned() {
            // Hang guard D4 (R2 20:04): every passed-through T# extent is live in the VM, checked
            // per draw (the stage cache below keys on descriptors, not on the VM).
            let images: Vec<Option<[u32; 8]>> = resources.iter().zip(&descriptors)
                .map(|(r, d)| if r.kind == ResKind::Image { d.as_ref().and_then(|d| d.as_slice().try_into().ok()) } else { None })
                .collect();
            let extents = texture_extents(&images).map_err(|(i, why)| format!("T# {i} extent: {why} (hang guard)"))?;
            if let Some((a, n)) = outside_vm(&extents, |a, n| self.queues.vm().gpu_live(a, n)) {
                // (The words let MEM check the extent decode; the skip table strips hex words.)
                let words = extents.iter().position(|e| *e == (a, n)).and_then(|k| images.iter().flatten().nth(k));
                let words = words.map_or(String::new(), |w| w.iter().map(|w| format!(" {w:#010x}")).collect());
                return Err(format!("T# {a:#x}+{n:#x} is outside the live GPU VM (hang guard):{words}"));
            }
        }
        lap("access checks");
        let store_stage = match stage {
            GraphicsStage::Pixel => store::Stage::Pixel,
            GraphicsStage::Primitive => store::Stage::Geometry,
        };
        // What the stage writes (storage buffers and images), from its descriptors: None when
        // a written resource's extent is unknown.
        let stage_writes = super::access(resources, &descriptors, &[]).writes;
        let key_regs: Vec<(u32, u32)> = store::graphics_key_regs(store_stage).iter().map(|&a| (a, read(a))).collect();
        static PS_2D: OnceLock<bool> = OnceLock::new();
        let inputs = [read(0x286cc), read(0x286d0)];
        // DS_NATIVE_GFX12_PS_ARRAYS=0 refuses 2D-array inputs (hang isolation).
        static PS_ARRAYS: OnceLock<bool> = OnceLock::new();
        let sampled_array_input = host == NativeGfx::Gfx12 && matches!(stage, GraphicsStage::Pixel)
            && *PS_ARRAYS.get_or_init(|| std::env::var("DS_NATIVE_GFX12_PS_ARRAYS").as_deref() != Ok("0"))
            && gfx12_access_checked && resources.iter().all(|resource| !resource.written)
            && plan.image_reads.as_ref().is_some_and(|reads| gfx12_reads_arrays(reads, &descriptors));
        let table_entry = host == NativeGfx::Gfx11 || inputs == [2; 2] || storage.is_some()
            || (matches!(stage, GraphicsStage::Pixel) && gfx12_access_checked
                && *PS_2D.get_or_init(|| std::env::var("DS_NATIVE_GFX12_PS_2D").as_deref() == Ok("1"))
                && gfx12_ps_table_entry(inputs, wave, rsrc2) && !plan.pixel_writes_memory
                && (sampled_array_input || resources.iter().zip(&descriptors).any(|(r, d)| r.kind == ResKind::Image
                    && d.as_deref().is_some_and(|w| w.len() == 8 && w[3] >> 28 == 9)))
                && resources.iter().zip(&descriptors).all(|(r, d)| !r.written && r.kind != ResKind::ImageTable
                    && (r.kind != ResKind::Image || (!r.runtime && !r.open && !r.picked && (sampled_array_input || gfx12_static_view(d.as_deref()))))));
        // A guest linear view can still name a target whose current writes
        // went to private native CB backing. It must bind that allocation too.
        let owned_colour_input = storage.is_some() || !crate::watchdog::diag_off("ps-owned") && host == NativeGfx::Gfx12 && matches!(stage, GraphicsStage::Pixel)
            && table_entry
            && {
                let colours = self.graphics.gfx12_colours.lock().unwrap();
                resources.iter().zip(&descriptors).filter(|(res, _)| res.kind == ResKind::Image && !res.written)
                    .filter_map(|(_, words)| words.as_deref()?.try_into().ok())
                    .any(|words| self.gfx12_depth_sample(words).is_some() || gfx12_colour_sample_key(words)
                        .is_some_and(|(key, _)| colours.get(&key).is_some_and(|image| image.rendered)))
            };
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
        // A GFX12 primitive stage is prepared from its descriptors' class only (the GFX12
        // passthrough below: prepare_graphics's descriptor uses; no image table), so its
        // placed stage is keyed by that class, not by addresses that move every draw
        // (MEM 06:02: ES 19 ms a flip of re-preparation on successful draws). Stage tag | 0x80.
        // A refused class refuses the preparation too (the same descriptor_uses call), so it is
        // keyed by its reason (address stripped): WRIG 06:33, 1,752 ES a flip sampling 3D images
        // were refused again at every moved V#.
        // With a refusal, the image-table arm below may admit it (28343d6f): the key then holds
        // what that arm branches on (es_table_entry) and its host-image class, and a hit
        // rebuilds the table's views from this draw's descriptors.
        let es_table_entry = host == NativeGfx::Gfx12 && matches!(stage, GraphicsStage::Primitive) && gfx12_access_checked
            && !crate::watchdog::diag_off("es-table")
            && resources.iter().all(|resource| !resource.written)
            && plan.image_reads.as_ref().is_some_and(|reads| gfx12_table_views(reads, &descriptors));
        let class = (host == NativeGfx::Gfx12 && matches!(stage, GraphicsStage::Primitive) && !crate::watchdog::diag_off("es-class"))
            .then(|| {
                let snap = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
                es_class_key(plan.classes.class(&snap).map_err(|e| e.0), es_table_entry,
                    || plan.classes.host_image_class(&snap).map_err(|e| e.0))
            });
        // A GFX12 pixel stage likewise (R2 06:06: refusals by class too, MEM 06:05: PS
        // 309730800 and 30cf03f00 re-prepared ~9 ms per draw, then skipped): its in-place
        // preparation reads descriptors only through the plain class, its image-table one
        // through the host-image class, and the table's views are rebuilt from this draw's
        // descriptors on a hit. A refused class keeps what the fallback below branches on.
        // (PS storage keeps the word key: its storage range is this draw's descriptor.)
        let ps_class = (host == NativeGfx::Gfx12 && matches!(stage, GraphicsStage::Pixel) && storage.is_none() && !crate::watchdog::diag_off("ps-class"))
            .then(|| {
                let snap = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
                ps_class_key(plan.classes.class(&snap).map_err(|e| e.0), plan.classes.host_image_class(&snap).map_err(|e| e.0), sampled_array_input, table_entry)
            });
        let key = stage_key((stage as u8, code_base, rsrc1, rsrc2, wave), &code_part(code_id), owned_colour_input, class.or(ps_class), &descriptors, key_regs);
        // A PS view whose bytes are newest in a written native shadow reads it through the table
        // (not the cached in-place stage); the result is not cached under the plain key.
        let shadowed = matches!(stage, GraphicsStage::Pixel) && host == NativeGfx::Gfx11 && resources.iter().zip(&descriptors).any(|(r, d)| {
            r.kind == ResKind::Image && d.as_deref().and_then(|d| <[u32; 8]>::try_from(d).ok()).is_some_and(|w| rdna::reenc::shadowed(rdna::reenc::tsharp_base(&w)))
        });
        let cache = if shadowed { &self.graphics.shadowed_stages } else { &self.graphics.stages };
        lap("stage key");
        let es = matches!(stage, GraphicsStage::Primitive);
        if let Some(v) = cache.lock().unwrap().get(&key) {
            super::time(if es { "draw: ES placed hit" } else { "draw: PS placed hit" }, Duration::ZERO);
            return v.clone().map(|mut s| {
                // (Keyed by class: the table's views are this draw's.)
                if key.0 & 0x80 != 0 && let Some(table) = &mut s.table {
                    table.views = images.iter().enumerate()
                        .filter_map(|(i, w)| w.map(|w| (i, w, resources[i].kind == ResKind::Image && resources[i].written))).collect();
                }
                (stage_writes, s)
            });
        }
        let t_miss = Instant::now();
        note_stage_miss(&key, resources);
        let snap = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
        let log_mode = std::env::var("DS_NATIVE_DRAW_LOG").ok();
        if matches!(log_mode.as_deref(), Some("1" | "display")) || self.logging_dumped() {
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
            }
        }
        let prepared = if shadowed {
            Err("PS T# requires a nontrivial host image layout (shadowed by a written native shadow)".to_string())
        } else if owned_colour_input {
            Err("GFX12 draw needs its owned colour input".into())
        } else if host == NativeGfx::Gfx12 && matches!(stage, GraphicsStage::Primitive) {
            graphics::prepare_gfx12_single_instance_cached(&self.store, self.bridge, &words, launch,
                Descriptors::Guest(snap), 1, 0, None, &user, read)
        } else {
            graphics::prepare_cached(&self.store, self.bridge, self.gfx, &words, launch, Descriptors::Guest(snap), read)
        };
        super::time(if es { "draw: ES miss prepare" } else { "draw: PS miss prepare" }, t_miss.elapsed());
        let result = prepared.and_then(|p| {
                let placed = self.place(&p.program, Access { reads: None, writes: None })?;
                crate::watchdog::note_program(placed.va, || format!("{stage:?} guest {:#x}", launch.code_base));
                Ok(Stage {
                    va: placed.va, vgprs: p.program.vgprs, bytes: (p.program.code.len() * 4) as u32,
                    ring: p.program.attribute_ring, table: None,
                })
            });
        // A PS whose views cannot be used in place reads them through a host image table:
        // shadows for those, converted T#s for the rest (one PRIM_MASK system SGPR).
        let result = match result {
            Err(e) if matches!(stage, GraphicsStage::Pixel)
                && !crate::watchdog::diag_off("ps-table")
                && table_entry
                && (owned_colour_input || e.contains("nontrivial host image layout")
                    || sampled_array_input && e.contains("is not converted for Gfx12")) => {
                let is_image: Vec<bool> = resources.iter().map(|r| r.kind == ResKind::Image).collect();
                let written: Vec<bool> = resources.iter().map(|r| r.kind == ResKind::Image && r.written).collect();
                let views: Vec<(usize, [u32; 8], bool)> = images.iter().enumerate()
                    .filter_map(|(i, w)| w.map(|w| (i, w, written[i]))).collect();
                let snap = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
                let proof = rdna::reenc::HostImageTableProof { resources: &is_image, writable_resources: &written, ps_system_sgprs: 1 };
                graphics::prepare_host_images_cached(&self.store, self.bridge, self.gfx, &words, launch, snap, proof, read)
                    .map_err(|t| format!("{e}; image table: {t}"))
                    .and_then(|p| {
                        let placed = self.place(&p.graphics.program, Access { reads: None, writes: None })?;
                        crate::watchdog::note_program(placed.va, || format!("{stage:?} guest {:#x} (image table)", launch.code_base));
                        let table = PsTable { user_sgpr: p.table_user_sgpr, host_user: p.host_user_sgprs, slots: p.table_slots, views };
                        Ok(Stage {
                            va: placed.va, vgprs: p.graphics.program.vgprs, bytes: (p.graphics.program.code.len() * 4) as u32,
                            ring: p.graphics.program.attribute_ring, table: Some(table),
                        })
                    })
            }
            // A primitive stage likewise: the vertex shaders of a level sample wind and light volumes.
            Err(e) if host == NativeGfx::Gfx12 && matches!(stage, GraphicsStage::Primitive) && gfx12_access_checked
                && !crate::watchdog::diag_off("es-table")
                && (e.contains("nontrivial host image layout") || e.contains("is not converted for Gfx12"))
                && resources.iter().all(|resource| !resource.written)
                && plan.image_reads.as_ref().is_some_and(|reads| gfx12_table_views(reads, &descriptors)) => {
                let is_image: Vec<bool> = resources.iter().map(|r| r.kind == ResKind::Image).collect();
                let views: Vec<(usize, [u32; 8], bool)> = images.iter().enumerate().filter_map(|(i, w)| w.map(|w| (i, w, false))).collect();
                let snap = DescriptorSnapshots { buffers: &buffers, samplers: &samplers, images: &images, ..Default::default() };
                graphics::prepare_gfx12_single_instance_host_images_cached(&self.store, self.bridge, &words, launch, snap, &is_image, read)
                    .map_err(|t| format!("{e}; image table: {t}"))
                    .and_then(|p| {
                        let placed = self.place(&p.graphics.program, Access { reads: None, writes: None })?;
                        crate::watchdog::note_program(placed.va, || format!("{stage:?} guest {:#x} (image table)", launch.code_base));
                        Ok(Stage {
                            va: placed.va, vgprs: p.graphics.program.vgprs, bytes: (p.graphics.program.code.len() * 4) as u32,
                            ring: p.graphics.program.attribute_ring,
                            table: Some(PsTable { user_sgpr: p.table_user_sgpr, host_user: p.host_user_sgprs, slots: p.table_slots, views }),
                        })
                    })
            }
            r => r,
        };
        // The aggregate skip report strips register values and stage identity.
        static LOG_LAYOUT: OnceLock<bool> = OnceLock::new();
        if host == NativeGfx::Gfx12 && *LOG_LAYOUT.get_or_init(|| std::env::var("DS_NATIVE_LAYOUT_LOG").as_deref() == Ok("1")) {
            if let Err(e) = &result {
                if e.contains("nontrivial host image layout") || e.contains("image table:") || e.contains("is not converted for") {
                    static SEEN: Mutex<Option<std::collections::HashSet<(u8, u64, [u32; 2], bool)>>> = Mutex::new(None);
                    let mut seen = SEEN.lock().unwrap();
                    let seen = seen.get_or_insert_with(Default::default);
                    if seen.len() < 128 && seen.insert((stage as u8, code_base, inputs, table_entry)) {
                        eprintln!("native layout {stage:?} {code_base:#x} inputs={inputs:x?} rsrc2={rsrc2:#x} table_entry={table_entry} images={images:08x?}: {e}");
                    }
                }
            }
        }
        if shadowed && result.is_err() {
            if plain_call {
                // The table cannot take it: the written shadows go back to the guest's bytes
                // (their writers finish first) and the in-place stage reads them.
                let bases: Vec<u64> = resources.iter().zip(&descriptors)
                    .filter(|(r, _)| r.kind == ResKind::Image)
                    .filter_map(|(_, d)| d.as_deref().and_then(|d| <[u32; 8]>::try_from(d).ok()))
                    .map(|w| rdna::reenc::tsharp_base(&w)).filter(|&b| rdna::reenc::shadowed(b)).collect();
                self.table_flush_shadowed(&bases);
                if !bases.iter().any(|&b| rdna::reenc::shadowed(b)) {
                    return self.gfx_stage(stage, (lo, rsrc, user_at), wave, sh, read, None);
                }
            }
            // (Not cached: the next call tries the write-back fallback again.)
            return result.map(|s| (stage_writes, s));
        }
        super::time(if es { "draw: ES placed miss" } else { "draw: PS placed miss" }, t_miss.elapsed());
        let mut stages = cache.lock().unwrap();
        if stages.len() >= 8192 {
            stages.clear();
        }
        stages.insert(key, result.clone());
        result.map(|s| (stage_writes, s))
    }
}

/// DS_NATIVE_COLOUR_AS_SHADOW=1: GFX12 colour targets render into shadows (`colour_tsharp`).
fn colour_as_shadow() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_COLOUR_AS_SHADOW").as_deref() == Ok("1"))
}

/// A GFX12 2D T# over a tiled colour target's guest bytes (`base`, `width` x `height`,
/// `bytes` a texel, swizzle mode `sw`): one mip, one layer, an integer format of the texel's
/// size, so the shadow moves its bytes exactly (R2 08:24: the colour target and any other view
/// of those bytes are one memory). None: linear targets (their pitch is not in the CB) and
/// sizes with no integer format.
fn colour_tsharp(base: u64, width: u32, height: u32, bytes: u64, sw: u32) -> Option<[u32; 8]> {
    let format: u32 = match bytes { 1 => 5, 2 => 11, 4 => 20, 8 => 62, 16 => 75, _ => return None };
    if sw == 0 || base & 255 != 0 || width == 0 || height == 0 || width > 16384 || height > 16384 {
        return None;
    }
    let (w, h) = (width - 1, height - 1);
    Some([
        (base >> 8) as u32,
        (base >> 40) as u32 & 255 | format << 20 | (w & 3) << 30,
        w >> 2 & 4095 | h << 14,
        // dst_sel x, y, z, w; one mip; the swizzle mode; a 2D resource.
        0xfac | sw << 20 | 9 << 28,
        0,
        0x0070_0000,
        0,
        0,
    ])
}

/// A draw's refusal when the display buffers cannot be known (the video port stayed busy).
const DISPLAY_UNKNOWN: &str = "display buffers unknown: video port busy";

/// The flips `dump_private_targets` writes at.
enum DumpFlips {
    At(Vec<u64>),
    /// More draws than this in the flip; (draws at the last flip, such flips so far).
    Heavy(u64, Mutex<(u64, u32)>),
    /// The flips listed, and 0, 2 and 10 after the first one that ran this program (that flip).
    Program(u64, Vec<u64>, OnceLock<u64>),
}

/// The program `DumpFlips::Program` waits for (0: none), and whether a dispatch bound it.
static DUMP_PROGRAM: AtomicU64 = AtomicU64::new(0);
static DUMP_PROGRAM_RAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// An image-table dispatch of the guest program at `code` was bound.
pub(super) fn note_dump_program(code: u64) {
    let wanted = DUMP_PROGRAM.load(Ordering::Relaxed);
    if wanted != 0 && wanted == code {
        DUMP_PROGRAM_RAN.store(true, Ordering::Relaxed);
    }
}

impl DumpFlips {
    fn parse(text: &str) -> Self {
        if let Some(n) = text.strip_prefix("heavy=").and_then(|n| n.parse().ok()) {
            return Self::Heavy(n, Mutex::new((0, 0)));
        }
        let flips = text.split(',').filter_map(|f| f.parse().ok()).collect();
        let program = text.strip_prefix("cs=").and_then(|t| t.split(',').next())
            .and_then(|t| u64::from_str_radix(t.trim_start_matches("0x"), 16).ok());
        match program {
            Some(program) => Self::Program(program, flips, OnceLock::new()),
            None => Self::At(flips),
        }
    }

    /// Asked once a flip, with the draws so far and whether the awaited program has run.
    fn due(&self, flip: u64, draws: u64, ran: bool) -> bool {
        match self {
            Self::Program(_, flips, first) => {
                if ran {
                    first.get_or_init(|| flip);
                }
                flips.contains(&flip) || first.get().is_some_and(|first| matches!(flip.checked_sub(*first), Some(0 | 2 | 10)))
            }
            Self::At(flips) => flips.contains(&flip),
            Self::Heavy(more, seen) => {
                let mut seen = seen.lock().unwrap();
                let heavy = draws.saturating_sub(seen.0) > *more;
                *seen = (draws, seen.1 + u32::from(heavy));
                heavy && matches!(seen.1, 2 | 8 | 16)
            }
        }
    }
}

/// Bytes per element of a single-plane CB colour format (COLOR_*), None for the rest.
fn cb_format_bytes(format: u32) -> Option<u64> {
    Some(match format {
        1 => 1,                         // 8
        2 | 3 => 2,                     // 16, 8_8
        4..=10 => 4,                    // 32, 16_16, 10_11_11, 11_11_10, 10_10_10_2, 2_10_10_10, 8_8_8_8
        11 | 12 => 8,                   // 32_32, 16_16_16_16
        14 => 16,                       // 32_32_32_32
        _ => return None,
    })
}

/// Whether a write of `[start, end)` reaches a private colour target of `size` bytes at `base`.
fn colour_overwritten(base: u64, size: u64, start: u64, end: u64) -> bool {
    start < base.saturating_add(size) && base < end
}

/// A placed stage's key: its launch and exact code (CODEX 06:05: code rewritten at the same
/// address must not reuse placed instructions or a cached refusal), then its descriptor class
/// (tag 0x80) or, without one, its descriptor words.
fn stage_key(launch: (u8, u64, u32, u32, u8), code: &[u32], owned_colour_input: bool, class: Option<Vec<u32>>, descriptors: &[Option<Vec<u32>>], key_regs: Vec<(u32, u32)>) -> StageKey {
    let (stage, code_base, rsrc1, rsrc2, wave) = launch;
    let (tag, mut parts) = match class {
        Some(class) => (stage | 0x80, vec![Some(class)]),
        None => (stage, descriptors.to_vec()),
    };
    parts.push(Some(code.to_vec()));
    (tag, code_base, rsrc1, rsrc2, wave, owned_colour_input, parts, key_regs)
}

/// The placed-stage key part of a GFX12 primitive stage: its class, or for a refused class the
/// refusal's reason without its instruction address (each reason keeps its own skip text).
/// A refusal also keeps whether the image-table arm can be entered and, when it can, that
/// arm's host-image class (or that it is refused).
fn es_class_key(class: Result<Vec<u32>, String>, table_entry: bool, table: impl FnOnce() -> Result<Vec<u32>, String>) -> Vec<u32> {
    match class {
        Ok(class) => {
            let mut key = vec![0, class.len() as u32];
            key.extend(class);
            key
        }
        Err(why) => {
            use std::hash::{Hash, Hasher};
            let reason = why.split_once(": ").filter(|(pc, _)| pc.starts_with("0x")).map_or(why.as_str(), |(_, rest)| rest);
            let mut h = std::collections::hash_map::DefaultHasher::new();
            reason.hash(&mut h);
            let h = h.finish();
            let mut key = vec![1, h as u32, (h >> 32) as u32, u32::from(table_entry)];
            if table_entry {
                match table() {
                    Ok(class) => {
                        key.extend([0, class.len() as u32]);
                        key.extend(class);
                    }
                    Err(_) => key.push(1),
                }
            }
            key
        }
    }
}

/// The current node was refused: what it rendered is not newer than anything.
pub(super) fn refuse_node_rendered() {
    NODE_RENDERED.with(|r| r.borrow_mut().clear());
}

/// The placed-stage key part of a GFX12 pixel stage: its in-place class, or of a refusal only
/// what the image-table fallback branches on (its text's kind), then its host-image class or
/// that it is refused, and whether a sampled array admits the fallback and the table can be
/// entered (`table_entry`: from the T# words and the PS input registers).
fn ps_class_key(in_place: Result<Vec<u32>, String>, table: Result<Vec<u32>, String>, sampled_array_input: bool, table_entry: bool) -> Vec<u32> {
    let mut key = vec![u32::from(sampled_array_input), u32::from(table_entry)];
    match in_place {
        Ok(class) => {
            key.extend([0, class.len() as u32]);
            key.extend(class);
        }
        Err(why) => key.extend([1, if why.contains("nontrivial host image layout") { 1 }
            else if why.contains("is not converted for Gfx12") { 2 } else { 3 }]),
    }
    match table {
        Ok(class) => {
            key.extend([0, class.len() as u32]);
            key.extend(class);
        }
        Err(_) => key.push(1),
    }
    key
}

/// Counts what changed in a placed-stage key that missed, against the last key of the same
/// stage and code (CODEX 05:21: ES time outside every timed step). Counters only; the first
/// 24 misses that are not a program's first use are also printed with their changed parts.
fn note_stage_miss(key: &StageKey, resources: &[rdna::analysis::Resource]) {
    static LAST: Mutex<Option<HashMap<(u8, u64), StageKey>>> = Mutex::new(None);
    static PRINTED: AtomicU64 = AtomicU64::new(0);
    let es = key.0 & 0x7f == GraphicsStage::Primitive as u8;
    let mut last = LAST.lock().unwrap();
    let last = last.get_or_insert_with(Default::default);
    if last.len() > 65536 {
        last.clear();
    }
    let Some(before) = last.insert((key.0, key.1), key.clone()) else {
        super::time(if es { "ES miss: first use of code" } else { "PS miss: first use of code" }, Duration::ZERO);
        return;
    };
    let mut why = Vec::new();
    if (before.2, before.3, before.4) != (key.2, key.3, key.4) {
        why.push("rsrc/wave".to_string());
    }
    if before.5 != key.5 {
        why.push("owned colour".to_string());
    }
    if before.6.len() != key.6.len() {
        why.push("descriptor count".to_string());
    } else {
        for (i, (a, b)) in before.6.iter().zip(&key.6).enumerate() {
            if a == b {
                continue;
            }
            let kind = resources.get(i).map(|r| r.kind);
            let part = match (kind, a.as_deref(), b.as_deref()) {
                // A V#'s base is w0 and w1's low 16 bits; a T#'s is w0 and w1's low 8.
                (Some(ResKind::Buffer), Some(a), Some(b)) if a.len() == 4 && b.len() == 4
                    && a[1] >> 16 == b[1] >> 16 && a[2..] == b[2..] => "V# base",
                (Some(ResKind::Buffer), Some(a), Some(b)) if a.len() == 4 && b.len() == 4
                    && a[..2] == b[..2] && a[3] == b[3] => "V# records",
                (Some(ResKind::Buffer), ..) => "V# other",
                (Some(ResKind::Image), Some(a), Some(b)) if a.len() == b.len() && a.len() >= 2
                    && a[1] >> 8 == b[1] >> 8 && a[2..] == b[2..] => "T# base",
                (Some(ResKind::Image), ..) => "T# other",
                (Some(ResKind::Sampler), ..) => "S#",
                _ => "other descriptor",
            };
            why.push(format!("{part} {i}"));
        }
    }
    for ((reg, a), (_, b)) in before.7.iter().zip(&key.7) {
        if a != b {
            why.push(format!("reg {reg:#x}"));
        }
    }
    let counter = |part: &str| -> &'static str {
        match (es, part.split(' ').next().unwrap_or("")) {
            (true, "rsrc/wave") => "ES miss: rsrc/wave",
            (true, "owned") => "ES miss: owned colour",
            (true, "descriptor") => "ES miss: descriptor count",
            (true, "V#") if part.starts_with("V# base") => "ES miss: V# base",
            (true, "V#") if part.starts_with("V# records") => "ES miss: V# records",
            (true, "V#") => "ES miss: V# other",
            (true, "T#") if part.starts_with("T# base") => "ES miss: T# base",
            (true, "T#") => "ES miss: T# other",
            (true, "S#") => "ES miss: S#",
            (true, "reg") => "ES miss: NGG register",
            (true, _) => "ES miss: other",
            (false, "reg") => "PS miss: register",
            (false, "T#") if part.starts_with("T# base") => "PS miss: T# base",
            (false, "T#") => "PS miss: T# other",
            (false, "V#") => "PS miss: V#",
            (false, "S#") => "PS miss: S#",
            (false, _) => "PS miss: other",
        }
    };
    if why.is_empty() {
        // The same key as the last miss of this code: it was evicted or never cached.
        super::time(if es { "ES miss: same key (evicted or uncached)" } else { "PS miss: same key (evicted or uncached)" }, Duration::ZERO);
    }
    let mut seen = std::collections::HashSet::new();
    for part in &why {
        let c = counter(part);
        if seen.insert(c) {
            super::time(c, Duration::ZERO);
        }
    }
    if PRINTED.fetch_add(1, Ordering::Relaxed) < 24 {
        eprintln!("native placed-stage miss: {} code {:#x}: {}", if es { "ES" } else { "PS" }, key.1, if why.is_empty() { "same key".into() } else { why.join(", ") });
    }
}

fn gfx12_colour_sample_key(words: [u32; 8]) -> Option<(Gfx12ColourKey, graphics::HostImageFormat)> {
    let texture = crate::native_images::GuestTexture::decode(words);
    if words[3] >> 28 != 9 || words[3] & 0x000f_f000 != 0
        || words[4] != 0 || words[5] & 0xf0 != 0
    {
        return None;
    }
    // (Any format the native shadows map: a reader of an owned backing keys by its bytes per
    // texel, as the CB does.)
    let format = crate::native_images::host_format(texture.format())?;
    let bytes = format.texel_bytes();
    let (width, height) = texture.dimensions();
    Some(((texture.base(), width, height, bytes), format))
}

/// Admit a 2D-array sample when the table can produce matching guest and host
/// layouts, including the view's actual mip and layer windows.
fn gfx12_sampled_array(words: [u32; 8]) -> bool {
    if words[3] >> 28 != 13 {
        return false;
    }
    let texture = crate::native_images::GuestTexture::decode(words);
    crate::native_images::LinearImagePlan::new(GfxLevel::Gfx12, texture, Some(super::native_table::GUEST_PIPES_LOG2)).is_ok()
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

/// Whether colour slot `n` is drawn to: written by the mask and given a format. A slot whose
/// CB_COLORn_INFO.FORMAT is COLOR_INVALID (0) is off in the hardware, whatever its base, on
/// both hosts (the gfx12 path counted such slots as "colour target has no backing").
/// Every guest range a draw with these registers could write through its attachments (bound
/// colour planes and their DCC, depth and stencil planes and their HTILE), generously for the
/// metadata: none when a footprint is not known (CMASK, samples, an odd layout). For the
/// open-list Load proof (DS_NATIVE_BATCH_LOAD_DRAWS): a Load disjoint from all of them, of a draw
/// whose stages store nothing, cannot be changed by the draw.
fn draw_attachment_spans(read: &dyn Fn(u32) -> u32) -> Option<Vec<std::ops::Range<u64>>> {
    // (DCC keeps at most a byte for 256 bytes of data, HTILE a dword for 64 texels; both with
    // margin, and a 64 KiB floor for alignment.)
    let meta = |base: u64, data: u64, per: u64| base..base.saturating_add(data / per + (64 << 10));
    let mut spans = Vec::new();
    let mask = read(0x28238);
    for slot in 0..8 {
        let colour = color_regs(read, slot);
        if !colour_slot_bound(mask, colour.info, slot) || colour.base == 0 {
            continue;
        }
        let plain = crate::native_images::attachments::ColorRegs { info: colour.info & !(1 << 28), ..colour };
        let plane = plain.footprints(None).ok()?.data.into_iter().next()?;
        if colour.info & (1 << 28) != 0 {
            spans.push(meta(colour.dcc_base, plane.end - plane.start, 64));
        }
        spans.push(plane);
    }
    let depth = depth_regs(read);
    if depth.z_info & 3 != 0 || depth.stencil_info & 1 != 0 {
        let plain = crate::native_images::attachments::DepthRegs { z_info: depth.z_info & !(1 << 29), ..depth };
        let planes = plain.footprints(None).ok()?.data;
        if depth.z_info & (1 << 29) != 0 {
            let data: u64 = planes.iter().map(|p| p.end - p.start).sum();
            spans.push(meta(depth.htile_base, data, 16));
        }
        spans.extend(planes);
    }
    Some(spans)
}

impl NativeBackend {
    /// Whether the draw at `state` of the open `list` might write `range` (the open-list Load
    /// proof, DS_NATIVE_BATCH_LOAD_DRAWS): yes when a stage stores, an attachment footprint is
    /// unknown, or a footprint overlaps it.
    pub(super) fn draw_load_hazard(&self, list: &WorkList, state: guest_gpu::worklist::StateId, range: super::GuestRange) -> bool {
        let read = |a: u32| if (0x28000..0x29000).contains(&a) { list.register(state, Bank::Context, ((a - 0x28000) / 4) as usize) } else { 0 };
        let sh = |i: usize| list.register(state, Bank::Shader, i);
        if draw_writes_unsized(&read) || self.no_attachment_draw_writes(&sh, &read).is_none_or(|writes| !writes.is_empty()) {
            return true;
        }
        let end = range.start.saturating_add(range.size);
        draw_attachment_spans(&read).is_none_or(|spans| spans.iter().any(|s| s.start < end && range.start < s.end))
    }
}

/// Whether the draw's state arms a write no shader store shows (R2 08:22): stream-out
/// (VGT_STRMOUT_CONFIG, VGT_STRMOUT_BUFFER_CONFIG) or occlusion counting (DB_COUNT_CONTROL,
/// independent of the depth test). Such a draw counts as 'may write' for the Load proof.
fn draw_writes_unsized(read: &dyn Fn(u32) -> u32) -> bool {
    let count = read(0x28004);
    read(0x28b94) != 0 || read(0x28b98) != 0
        || count & 0x00ff_f000 != 0 || (count & 0x0000_0f00 != 0 && count & 1 == 0)
}

fn colour_slot_bound(mask: u32, info: u32, n: u32) -> bool {
    (mask >> (4 * n)) & 15 != 0 && (info >> 2) & 31 != 0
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

/// Marks a GFX11 draw's bound targets as written in the host's own equation (later in-place
/// reads match it; shadows detile with it). Only once the draw is built: a refused draw wrote
/// nothing, and a stale mark would make a shadow detile guest bytes with the host equation.
fn mark_host_tiled_targets(read: &dyn Fn(u32) -> u32) {
    let mask = effective_target_mask(read(0x28238), read(0x2823c), read(0x28714));
    for n in 0..8 {
        let c = color_regs(read, n);
        // (A target redirected into a written shadow left the guest's bytes alone.)
        if (mask >> (4 * n)) & 15 != 0 && (c.info >> 2) & 31 != 0 && !rdna::reenc::shadowed(c.base) {
            rdna::reenc::mark_host_tiled(c.base, (c.attrib3 >> 14) & 31);
        }
    }
    let (z, stencil) = (read(0x28040), read(0x28044));
    if z & 3 != 0 || stencil & 1 != 0 {
        let d = depth_regs(read);
        for (bases, info, bound) in [(d.depth, z, z & 3 != 0), (d.stencil, stencil, stencil & 1 != 0)] {
            if bound {
                bases.iter().for_each(|&b| rdna::reenc::mark_host_tiled(b, (info >> 4) & 31));
            }
        }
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
        if !colour_slot_bound(mask, c.info, n) {
            continue;
        }
        let sw = (c.attrib3 >> 14) & 31;
        if !host(sw) {
            return Some(format!("colour target {n} swizzle mode {sw} is not implemented on gfx11"));
        }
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

    /// DS_NATIVE_BATCH_LOAD_DRAWS: a draw's attachment spans, its DCC generously, and none
    /// for a footprint it cannot know (a CMASK fast clear).
    #[test]
    fn a_draw_may_write_its_planes_and_their_metadata_only() {
        let regs = |info: u32| move |a: u32| match a {
            0x28238 => 0xf,
            0x28c60 => 0x1000000 >> 8,
            0x28c70 => info,
            0x28c94 => 0x3000000 >> 8,
            0x28ec0 => (3839 << 14) | 2159,
            0x28ee0 => 1 << 24,
            _ => 0,
        };
        let plain = draw_attachment_spans(&regs(8 << 2)).unwrap();
        assert_eq!(plain, [0x1000000..0x2fa4000]);
        let dcc = draw_attachment_spans(&regs(8 << 2 | 1 << 28)).unwrap();
        assert_eq!(dcc[0].start, 0x3000000);
        assert!(dcc[0].end >= 0x3000000 + (0x2fa4000 - 0x1000000) / 256);
        assert_eq!(dcc[1], 0x1000000..0x2fa4000);
        assert_eq!(draw_attachment_spans(&regs(8 << 2 | 1 << 13)), None);
        // A slot the mask leaves out writes nothing.
        let masked = move |a: u32| if a == 0x28238 { 0 } else { regs(8 << 2)(a) };
        assert_eq!(draw_attachment_spans(&masked).unwrap(), []);
    }

    /// R2 08:22: stream-out or occlusion counting armed in the draw's state blocks the merge.
    #[test]
    fn a_streamout_or_counting_draw_may_write_without_a_store() {
        let with = |reg: u32, value: u32| move |a: u32| if a == reg { value } else { 0 };
        assert!(!draw_writes_unsized(&with(0, 0)));
        assert!(draw_writes_unsized(&with(0x28b94, 1)));
        assert!(draw_writes_unsized(&with(0x28b98, 0xf)));
        assert!(draw_writes_unsized(&with(0x28004, 1 << 12)));
        assert!(draw_writes_unsized(&with(0x28004, 1 << 8)));
    }

    #[test]
    fn a_slot_without_a_format_is_not_drawn_to() {
        assert!(colour_slot_bound(0xf, 0x0004_0730, 0), "RGBA16F written");
        assert!(!colour_slot_bound(0xf, 0x0000_0000, 0), "COLOR_INVALID: off whatever the base");
        assert!(!colour_slot_bound(0xf, 0x1000_0000, 0), "DCC bit alone is no format");
        assert!(!colour_slot_bound(0xf0, 0x0004_0730, 0), "masked out");
        assert!(colour_slot_bound(0xf0, 0x0004_0730, 1));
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
        // Other single-plane formats: 11_11_10 float, 16_16 float, 32_32_32_32, 8 (1024 wide).
        for (format, number, bytes) in [(7u32, 7u32, 4u64), (5, 7, 4), (14, 4, 16), (1, 0, 1)] {
            let info = format << 2 | number << 8;
            let regs = crate::native_images::attachments::ColorRegs { info, dcc_base: 0, attrib2: (1023 << 14) | 511, ..colour };
            assert_eq!(gfx12_colour_key(regs), Some(((colour.base, 1024, 512, bytes),
                ColorLayout::LinearColour { info: format | number << 8, bytes: bytes as u8 })), "format {format}");
        }
        // A row that is not 256-byte aligned stays unbound (160 x 1 byte).
        let narrow = crate::native_images::attachments::ColorRegs { info: 1 << 2, dcc_base: 0, attrib2: (159 << 14) | 89, ..colour };
        assert_eq!(gfx12_colour_key(narrow), None);
        // 5_6_5 and other packed formats are not mapped.
        assert_eq!(gfx12_colour_key(crate::native_images::attachments::ColorRegs { info: 16 << 2, dcc_base: 0, ..colour }), None);
        assert_eq!(gfx12_colour_key(crate::native_images::attachments::ColorRegs {
            view: 1, ..colour
        }), None);
        assert_eq!(gfx12_colour_key(crate::native_images::attachments::ColorRegs {
            dcc_base: 0, info: 0x00040730, attrib3: 0, ..colour
        }), None);
    }

    /// R2 08:24: the colour target's T# names exactly its guest bytes: base, size, texel bytes
    /// and swizzle, one 2D mip, so its shadow and any other view of them are one memory.
    #[test]
    fn a_colour_target_tsharp_names_its_guest_surface() {
        use crate::native_images::{GuestTexture, LinearImagePlan};
        for (bytes, format) in [(4u64, 20u16), (8, 62), (16, 75)] {
            let words = colour_tsharp(0x38d0f0000, 1280, 720, bytes, 9).unwrap();
            let t = GuestTexture::decode(words);
            assert_eq!((t.base(), t.dimensions(), t.format()), (0x38d0f0000, (1280, 720), format));
            assert_eq!(words[3] >> 20 & 31, 9);
            let plan = LinearImagePlan::new(crate::device::GfxLevel::Gfx12, t, Some(super::super::native_table::GUEST_PIPES_LOG2)).unwrap();
            let r = plan.guest_range();
            assert_eq!(r.start, 0x38d0f0000);
            assert!(r.end - r.start >= 1280 * 720 * bytes, "covers every texel");
        }
        assert!(colour_tsharp(0x38d0f0000, 1280, 720, 8, 0).is_none(), "linear: no pitch");
        assert!(colour_tsharp(0x38d0f0000, 1280, 720, 3, 9).is_none());
    }

    #[test]
    fn a_write_into_a_private_colour_target_outdates_it() {
        let hit = |start, end| colour_overwritten(0x10_0000, 0x1_0000, start, end);
        assert!(hit(0x10_0000, 0x10_0001) && hit(0x10_ffff, 0x20_0000) && hit(0, u64::MAX));
        assert!(!hit(0xf_0000, 0x10_0000) && !hit(0x11_0000, 0x12_0000));
    }

    #[test]
    fn sampled_readers_key_by_bytes_per_texel() {
        // 1024x512 2D, guest formats R11G11B10_FLOAT (36), RG16_FLOAT (29), RGBA8 (56), R8 (1).
        for (format, bytes) in [(36u32, 4u64), (29, 4), (56, 4), (1, 1), (71, 8)] {
            let words = [0x0300_0000, 0xc000_0000 | format << 20, 0x007f_c0ff, 0x91b0_0fac, 0, 0, 0, 0];
            let ((base, w, h, b), _) = gfx12_colour_sample_key(words).unwrap_or_else(|| panic!("format {format}"));
            assert_eq!((base, w, h, b), (0x3_0000_0000, 1024, 512, bytes), "format {format}");
        }
        // BC1 (169) has no single-plane owned backing.
        assert!(gfx12_colour_sample_key([0x0300_0000, 0xc000_0000 | 169 << 20, 0x007f_c0ff, 0x91b0_0fac, 0, 0, 0, 0]).is_none());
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
    fn direct_ps_table_preserves_guest_inputs_and_needs_two_free_user_sgprs() {
        for inputs in [[0x302, 0x302], [2, 0x8002], [0x20, 0x20]] {
            assert!(gfx12_ps_table_entry(inputs, 64, 30 << 1));
        }
        for inputs in [[0, 0], [0x302, 2], [2, 0x10002]] {
            assert!(!gfx12_ps_table_entry(inputs, 64, 0));
        }
        for rsrc2 in [1, 31 << 1, 1 << 27] {
            assert!(!gfx12_ps_table_entry([0x302; 2], 64, rsrc2));
        }
        assert!(!gfx12_ps_table_entry([0x302; 2], 32, 0));
        let mut w = [0; 8];
        w[3] = 9 << 28;
        assert!(gfx12_static_view(Some(&w)));
        assert!(!gfx12_static_view(None));
        assert!(!gfx12_static_view(Some(&w[..4])));
        w[4] = 1;
        assert!(!gfx12_static_view(Some(&w)));
        w[4] = 0;
        w[3] = 13 << 28;
        assert!(!gfx12_static_view(Some(&w)));
        let mut volume = [0x03b47800, 0x44700000, 0x001dc035, 0xa0900fac, 0x47, 0x700000, 0, 0];
        assert!(gfx12_static_view(Some(&volume)));
        volume[5] |= 1 << 4;
        assert!(!gfx12_static_view(Some(&volume)));
        volume[5] = 0;
        volume[4] |= 1 << 16;
        assert!(!gfx12_static_view(Some(&volume)));
    }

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
    fn gfx12_array_fallback_uses_the_planned_mip_and_layer_windows() {
        let words = [0x0445_0000, 0xc820_0000, 0x81ff_c1ff, 0xd09b_0fac, 0, 0xb0, 0, 0];
        assert!(gfx12_sampled_array(words));
        let mut window = words;
        window[3] |= 1 << 12;
        assert!(gfx12_sampled_array(window));
        for (index, bit) in [(4, 1 << 16), (5, 1 << 4), (6, 1 << 21)] {
            let mut variant = words;
            variant[index] ^= bit;
            assert!(!gfx12_sampled_array(variant));
        }
        let live = [0x0447_9000, 0xc820_0000, 0x83ff_c3ff, 0xd090_0fac, 4, 0, 0, 0];
        assert!(gfx12_sampled_array(live));
        let plan = crate::native_images::LinearImagePlan::new(GfxLevel::Gfx12,
            crate::native_images::GuestTexture::decode(live), Some(super::super::native_table::GUEST_PIPES_LOG2)).unwrap();
        let host = plan.descriptor(GfxLevel::Gfx12, 0x200_0000, plan.size()).unwrap();
        assert_eq!(host[3] >> 28, 13);
        assert_eq!(host[4], 4);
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
        assert!(gfx12_linear_target(&read, 0, |_| false).unwrap_err().starts_with("tiled target, no private layout"));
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

#[cfg(test)]
mod stage_plan_tests {
    use super::*;

    fn launch() -> GraphicsLaunch {
        GraphicsLaunch { code_base: 0x30_0000, rsrc1: 0, rsrc2: 8 << 1, wave: 64, host: NativeGfx::Gfx12, stage: GraphicsStage::Pixel }
    }

    fn plan(build: impl FnOnce(&mut rdna::asm::Asm)) -> StagePlan {
        let mut a = rdna::asm::Asm::new();
        build(&mut a);
        a.end();
        StagePlan::new(&a.words(), launch()).unwrap()
    }

    /// CODEX 06:05: code rewritten at the same address, with the same launch, descriptors or
    /// class, and registers, misses the placed stage on both key paths.
    #[test]
    fn a_rewritten_program_never_shares_a_placed_stage_key() {
        let launch = (GraphicsStage::Primitive as u8, 0x30a556600, 1, 2, 64);
        let regs = vec![(0x28b54, 0)];
        let descriptors = vec![Some(vec![0x1000, 0, 64, 0x30014204])];
        let (old, new) = ([0xbe80_0080u32, 0xbf81_0000], [0xbe80_0081u32, 0xbf81_0000]);
        for class in [Some(vec![7, 8]), None] {
            let a = stage_key(launch, &old, false, class.clone(), &descriptors, regs.clone());
            assert!(a == stage_key(launch, &old, false, class.clone(), &descriptors, regs.clone()));
            assert!(a != stage_key(launch, &new, false, class.clone(), &descriptors, regs.clone()), "class {class:?}");
        }
        // (A class key and a word key never meet.)
        assert!(stage_key(launch, &old, false, Some(vec![]), &[], regs.clone()) != stage_key(launch, &old, false, None, &[], regs));
    }

    /// REUSE-MAP P10 and its trap: one identity while the words stay, another once they change,
    /// at the latest in the next flip, or at once with a new registration or without one.
    #[test]
    fn a_program_keeps_its_identity_until_its_words_change() {
        use std::sync::atomic::AtomicU64;
        struct Host { words: Mutex<Arc<[u32]>>, registration: Mutex<Option<u64>>, reads: AtomicU64 }
        impl super::super::NativeHost for Host {
            fn read_u32(&self, _: u64) -> Option<u32> { None }
            fn program(&self, _: u64) -> Option<Arc<[u32]>> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                Some(self.words.lock().unwrap().clone())
            }
            fn program_registration(&self, _: u64) -> Option<u64> { *self.registration.lock().unwrap() }
            fn present(&self, _: &super::super::FlipItem) -> super::super::PresentResult { unreachable!() }
            fn budget(&self) -> super::super::MemBudget { unreachable!() }
            fn refuse(&self, reason: &str) -> ! { panic!("{reason}") }
        }
        let host = Host { words: Mutex::new([1, 2].into()), registration: Mutex::new(Some(7)), reads: AtomicU64::new(0) };
        let mut codes = ProgramCodes::default();
        let mut id = |flip| codes.get(&host, 0x1000, flip).map(|(id, words)| (id, words[0])).unwrap();
        let first = id(1);
        assert_eq!((first, id(1)), (id(1), first));
        assert_eq!(host.reads.load(Ordering::Relaxed), 1, "read once a flip");
        // The same words under a new registration, or in a later flip, are the same program.
        *host.registration.lock().unwrap() = Some(8);
        assert_eq!((id(1), id(2)), (first, first));
        // Overwritten in place: seen in the next flip.
        *host.words.lock().unwrap() = [3, 2].into();
        let second = id(3);
        assert!(second.0 != first.0 && second.1 == 3);
        // Another shader created there: seen at once.
        *host.words.lock().unwrap() = [4, 2].into();
        *host.registration.lock().unwrap() = Some(9);
        let third = id(3);
        assert!(third.0 != second.0 && third.1 == 4);
        // No shader object: compared at every use.
        *host.registration.lock().unwrap() = None;
        assert_eq!(id(3), third);
        *host.words.lock().unwrap() = [5, 2].into();
        assert!(id(3).0 != third.0);
    }

    /// WRIG 09:16Z: 192 decal draws a flip sample a texture the guest maps nothing of. They read
    /// zeros; a partly mapped, written, buffer or 3D view is left for the guards.
    #[test]
    fn a_wholly_unmapped_texture_reads_zeros() {
        let image = |w: [u32; 8]| Some(w.to_vec());
        // 1024x1024 BC7-like 2D view at 0x113a400000 (type 9, sw 9), as a sampled image.
        let decal = [0x113a_4000, 0xc710_0000, 0x3f_c0ff, 0x9090_0fac, 0, 0x0070_0000, 0, 0];
        let mut volume = decal;
        volume[3] = 0xa090_0fac;
        let resource = |kind, written| rdna::analysis::Resource { kind, dwords: Vec::new(), written, read: true, formatted: false, atomic: false, table: None, extent: None, layout: Default::default(), dim: 0, runtime: false, open: false, picked: false };
        let run = |kind, written, words, empty: &dyn Fn(u64, u64) -> bool| {
            let mut d = [image(words)];
            let n = null_unmapped_views(&[resource(kind, written)], &mut d, empty);
            (n, d[0].clone().unwrap())
        };
        assert!(crate::native_images::GuestSurface::plan(crate::native_images::GuestTexture::decode(decal), Some(4)).is_ok());
        assert_eq!(run(ResKind::Image, false, decal, &|_, _| true), (1, ZERO_TEXEL.to_vec()));
        assert_eq!(super::super::native_table::gfx12_constant_texel(ZERO_TEXEL), Some(0));
        assert_eq!(rdna::reenc::tsharp_base(&ZERO_TEXEL), 0);
        assert!(gfx12_static_view(Some(&ZERO_TEXEL)));
        // Only its first page is unmapped, or it is mapped: untouched.
        for empty in [&(|_: u64, len: u64| len == 4096) as &dyn Fn(u64, u64) -> bool, &|_, _| false] {
            assert_eq!(run(ResKind::Image, false, decal, empty), (0, decal.to_vec()));
        }
        assert_eq!(run(ResKind::Image, true, decal, &|_, _| true).0, 0);
        assert_eq!(run(ResKind::Buffer, false, decal, &|_, _| true).0, 0);
        assert_eq!(run(ResKind::Image, false, volume, &|_, _| true).0, 0);
    }

    /// WRIG 06:33: a refused primitive class is cached by its reason: the same reason at another
    /// instruction or descriptor address shares a key, another reason or a class does not.
    #[test]
    fn a_refused_primitive_class_is_keyed_by_its_reason() {
        let no_table = || -> Result<Vec<u32>, String> { unreachable!("no table entry") };
        let refused = |pc: u32, why: &str| es_class_key(Err(format!("{pc:#x}: {why}")), false, no_table);
        let volume = "T# type 10 with dimension 3 is not converted for Gfx12";
        assert_eq!(refused(0x30, volume), refused(0x7c, volume));
        assert_ne!(refused(0x30, volume), refused(0x30, "T# requires a nontrivial host image layout (type 9 sw 24 read)"));
        assert_ne!(es_class_key(Ok(vec![1]), false, no_table), refused(0x30, volume));
        assert_ne!(es_class_key(Ok(vec![1]), false, no_table), es_class_key(Ok(vec![2]), false, no_table));
        // With the image-table arm open, its entry and host-image class are in the key.
        let tabled = |table: Result<Vec<u32>, String>| es_class_key(Err(format!("0x30: {volume}")), true, move || table);
        assert_ne!(refused(0x30, volume), tabled(Ok(vec![7])));
        assert_eq!(tabled(Ok(vec![7])), tabled(Ok(vec![7])));
        assert_ne!(tabled(Ok(vec![7])), tabled(Ok(vec![8])));
        assert_ne!(tabled(Ok(vec![7])), tabled(Err("refused".into())));
        // R2 06:35: the same reason in different code never shares a placed-stage key.
        let key = |words: &[u32]| stage_key((GraphicsStage::Primitive as u8, 0x1000, 0, 0x10, 64), words, false,
            Some(refused(0x30, volume)), &[], Vec::new());
        assert_eq!(key(&[1, 2, 0xbfb00000]), key(&[1, 2, 0xbfb00000]));
        assert_ne!(key(&[1, 2, 0xbfb00000]), key(&[1, 3, 0xbfb00000]));
    }

    /// R2 06:06: a GFX12 pixel stage's refusal is cached by class. Two refusals of the same kind
    /// (texts naming other addresses) share a key; a kind the fallback branches on differently,
    /// another class, or the sampled-array switch does not.
    #[test]
    fn a_pixel_class_key_keeps_only_what_the_fallback_branches_on() {
        let layout = |va: u32| Err::<Vec<u32>, _>(format!("0x{va:x}: T# requires a nontrivial host image layout (type 9 sw 24 read)"));
        let table = || Ok::<_, String>(vec![1, 2, 3]);
        assert_eq!(ps_class_key(layout(0x30), table(), false, false), ps_class_key(layout(0x78), table(), false, false));
        assert_ne!(ps_class_key(layout(0x30), table(), false, false),
            ps_class_key(Err("T# type 13 with dimension 5 is not converted for Gfx12".into()), table(), false, false));
        assert_ne!(ps_class_key(layout(0x30), table(), false, false), ps_class_key(Err("other".into()), table(), false, false));
        assert_ne!(ps_class_key(layout(0x30), table(), false, false), ps_class_key(layout(0x30), Err("refused".into()), false, false));
        assert_ne!(ps_class_key(layout(0x30), table(), false, false), ps_class_key(layout(0x30), Ok(vec![1, 2, 4]), false, false));
        assert_ne!(ps_class_key(layout(0x30), table(), false, false), ps_class_key(layout(0x30), table(), true, false));
        assert_ne!(ps_class_key(layout(0x30), table(), false, false), ps_class_key(layout(0x30), table(), false, true), "table entry");
        assert_ne!(ps_class_key(Ok(vec![5]), table(), false, false), ps_class_key(Ok(vec![6]), table(), false, false));
        // (A class and a refusal never share a key: [0, len, ..] against [1, kind].)
        assert_ne!(ps_class_key(Ok(vec![1]), table(), false, false), ps_class_key(Err("x".into()), table(), false, false));
    }

    #[test]
    fn owned_colour_input_cannot_bypass_ps_storage_admission() {
        // 2D image_load s[0:7] followed by an array image_store s[8:15].
        let words = [0xf000_0108, 4 << 8, 0xf020_0128, (2 << 16) | (4 << 8), 0xbf81_0000];
        let launch = GraphicsLaunch { rsrc2: 16 << 1, ..launch() };
        let plan = StagePlan::new(&words, launch).unwrap();
        let input = vec![0x03815000, 0xc3800000, 0x0167c27f, 0x91b00fac, 0, 0x00700000, 0, 0];
        let output = vec![0x038d7000, 0xc1400000, 0x0167c27f, 0xd1b00204, 3, 0x00700000, 0, 0];
        let mut views = [Some(input), Some(output)];
        let entry = gfx12_ps_table_entry([2, 2], launch.wave, launch.rsrc2);
        assert!(plan.ps_storage(&views, false).is_err());
        assert_eq!(plan.ps_storage(&views, entry).unwrap().unwrap().start, 0x38d700000);
        views[1].as_mut().unwrap()[3] |= 1 << 12;
        assert!(plan.ps_storage(&views, entry).is_err());
        views[1] = None;
        assert!(plan.ps_storage(&views, entry).is_err());
    }

    #[test]
    fn ps_storage_requires_one_array_writer_and_a_full_typed_view() {
        // image_load + image_store through one s[0:7] array descriptor.
        let words = [0xf000_0128, 4 << 8, 0xf020_0128, 4 << 8, 0xbf81_0000];
        let check = |w: &[u32]| StagePlan::new(w, GraphicsLaunch { rsrc2: 16 << 1, ..launch() }).unwrap().array_store;
        assert_eq!(check(&words), Some(0));
        let mut mixed = vec![0xf000_0108, (2 << 16) | 4 << 8]; // 2D load through s[8:15]
        mixed.extend(words);
        assert_eq!(check(&mixed), Some(1));
        let mut wrong = words;
        wrong[2] ^= 4 << 3; // store uses DIM_2D
        assert_eq!(check(&wrong), None);
        let mut two = words[..4].to_vec();
        two.extend([words[2], words[3] | (2 << 16), words[4]]);
        assert_eq!(check(&two), None);
        let t = [0x038d7000, 0xc1400000, 0x0167c27f, 0xd1b00204, 3, 0x00700000, 0, 0];
        let r = ps_storage_surface(t).unwrap();
        assert_eq!(r.start, 0x38d700000);
        let prior = crate::engine::SHADER_WRITES.with(|w| w.replace(Some(Vec::new())));
        note_ps_storage_writes(&[(0, [0; 8], false), (1, t, true)]);
        let noted = crate::engine::SHADER_WRITES.with(|w| w.replace(prior));
        assert_eq!(noted, Some(vec![(r.start, r.end - r.start)]));
        assert!(r.end - r.start >= 2560 * 1440 * 4 * 4);
        for (i, bit) in [(1, 1 << 20), (3, 1 << 12), (3, 4 << 28), (4, 1 << 16), (5, 16), (6, 1 << 21)] {
            let mut bad = t;
            bad[i] ^= bit;
            assert_eq!(ps_storage_surface(bad), None);
        }
    }

    #[test]
    fn a_stage_mixing_2d_and_array_views_reads_each_with_its_own_dimension() {
        // image_load 2D through s[8:15], then image_load 2D array through s[0:7].
        let words = [0xf000_0108, (2 << 16) | 4 << 8, 0xf000_0128, 4 << 8, 0xbf81_0000];
        let reads = |w: &[u32]| StagePlan::new(w, GraphicsLaunch { rsrc2: 16 << 1, ..launch() }).unwrap().image_reads;
        let mixed = reads(&words).unwrap();
        assert_eq!(mixed.iter().map(|r| r.1).collect::<Vec<_>>(), [1, 5]);
        let array = vec![0x0447_9000, 0xc820_0000, 0x83ff_c3ff, 0xd090_0fac, 4, 0, 0, 0];
        let mut flat = array.clone();
        flat[3] = flat[3] & 0x0fff_ffff | 9 << 28;
        flat[4] = 0;
        let views = |a: &[u32], b: &[u32]| {
            let mut d = vec![None; 2];
            d[mixed[0].0] = Some(a.to_vec());
            d[mixed[1].0] = Some(b.to_vec());
            d
        };
        assert!(gfx12_reads_arrays(&mixed, &views(&flat, &array)));
        // A view of another dimension than its instruction, an unknown view, no array at all.
        assert!(!gfx12_reads_arrays(&mixed, &views(&array, &array)));
        assert!(!gfx12_reads_arrays(&mixed, &views(&flat, &flat)));
        assert!(!gfx12_reads_arrays(&mixed, &[None, None]));
        assert!(!gfx12_reads_arrays(&mixed[..1], &views(&flat, &array)));
        // Volumes: read as volumes or as 2D, never a 2D view read as a volume.
        let volume = vec![0x03b47800, 0x44700000, 0x001dc035, 0xa0900fac, 0x47, 0x700000, 0, 0];
        assert!(gfx12_reads_arrays(&[(0, 2), (1, 1)], &[Some(volume.clone()), Some(flat.clone())]));
        assert!(!gfx12_reads_arrays(&[(0, 2)], &[Some(flat.clone())]));
        assert!(gfx12_table_views(&[(0, 1)], &[Some(volume)]) && !gfx12_table_views(&[], &[]));
        // A store is not a read.
        let mut store = words;
        store[2] = 0xf020_0128;
        assert_eq!(reads(&store), None);
    }

    #[test]
    fn target_dumps_come_at_named_flips_or_at_a_levels_first_heavy_ones() {
        let at = DumpFlips::parse("5,9");
        assert_eq!((1..12).filter(|&f| at.due(f, 0, true)).collect::<Vec<_>>(), [5, 9]);
        let heavy = DumpFlips::parse("heavy=1000");
        // Flips 1..10 of 100 draws, then 3,000 each.
        let mut draws = 0;
        let due: Vec<u64> = (1..40).filter(|&f| { draws += if f <= 10 { 100 } else { 3000 }; heavy.due(f, draws, true) }).collect();
        assert_eq!(due, [12, 18, 26]);
        // The program first runs in flip 7; it may be missing from later flips.
        let program = DumpFlips::parse("cs=0x30892b200,3,30");
        assert!(matches!(&program, DumpFlips::Program(0x3_0892_b200, ..)));
        assert_eq!((1..40).filter(|&f| program.due(f, 0, f >= 7)).collect::<Vec<_>>(), [3, 7, 9, 17, 30]);
        assert_eq!((1..40).filter(|&f| DumpFlips::parse("cs=30892b200,3").due(f, 0, false)).collect::<Vec<_>>(), [3]);
    }

    #[test]
    fn the_primitive_image_table_pointer_sits_between_user_data_and_the_ring() {
        let ring = vec![1, 2, 3, 0, 0, 0, 0, 0, 90, 91, 92, 93];
        let mut user = ring.clone();
        put_es_table(&mut user, 3, Some(8), 4, 6, 0x1_0000_2000).unwrap();
        assert_eq!(user, [1, 2, 3, 0, 0x2000, 1, 0, 0, 90, 91, 92, 93]);
        let mut plain = vec![1, 2, 3];
        put_es_table(&mut plain, 3, None, 4, 6, 0x1_0000_2000).unwrap();
        assert_eq!(plain, [1, 2, 3, 0, 0x2000, 1]);
        // Over the guest's data, over the ring, or a count that does not end at the pointer.
        assert!(put_es_table(&mut ring.clone(), 5, Some(8), 4, 6, 0).is_err());
        assert!(put_es_table(&mut ring.clone(), 3, Some(4), 4, 6, 0).is_err());
        assert!(put_es_table(&mut ring.clone(), 3, Some(8), 4, 8, 0).is_err());
    }

    #[test]
    fn storage_draw_tracks_plain_and_buffer_scalar_reads_separately() {
        let check = |offset| {
            // s_load_dword s8, s[4:5], 0x10; s_buffer_load_dwordx8 s[16:23], s[0:3], offset
            let words = [0xf400_0202, 0xfa00_0010, 0xf42c_0400, offset, 0xbf81_0000];
            let p = GraphicsPlan::new(&words, launch()).unwrap();
            let code = rdna::decode_words(&words).unwrap();
            let mut ends = [0];
            let loads = storage_draw_loads(p.resources(), &code, &mut ends)?;
            Some((loads.len(), ends[0]))
        };
        assert_eq!(check(0xfa00_0030), Some((1, 0x50)));
        assert_eq!(check(0xfa00_0031), None);
        assert_eq!(check(0x0c00_0030), None); // s6 offset
    }

    /// CODEX 07:01: a vertex stage whose V# is loaded from memory (s_load_dwordx4 through a
    /// user-data pointer) has a proved scalar load with the storage switch off.
    #[test]
    fn a_descriptor_loaded_from_memory_is_a_proved_read_with_storage_off() {
        let mut a = rdna::asm::Asm::new();
        a.mubuf("buffer_load_dword", 1, 0, 3, rdna::asm::Src::I(0), 0, true, false);
        a.end();
        // (NGG user data starts at s8.) s_load_dwordx4 s[12:15], s[8:9], 0x0; then
        // buffer_load_dword v1, v0, s[12:15].
        let mut words = vec![0xf408_0304, 0xfa00_0000];
        words.extend(a.words());
        let launch = GraphicsLaunch { stage: GraphicsStage::Primitive, ..launch() };
        let plan = StagePlan::new(&words, launch).unwrap();
        assert!(plan.loads_memory, "the gate this test is for");
        assert_eq!(plan.scalar_loads.as_ref().map(Vec::len), Some(1), "the descriptor load is proved");
        assert!(!memory_loads_unproved(false, &plan), "a vertex stage keeps its known ranges");
    }

    #[test]
    fn a_stage_plan_holds_what_each_draw_checks() {
        use rdna::asm::Src::{I, S};
        let plain = plan(|a| a.mubuf("buffer_load_dword", 1, 0, 0, I(0), 0, true, false));
        assert_eq!(plain.resources.len(), 1);
        assert!(!plain.pixel_writes_memory && !plain.register_offset && !plain.loads_memory);
        assert_eq!(plain.scalar_loads.as_ref().map(Vec::len), Some(0));
        assert!(plan(|a| a.mubuf("buffer_load_dword", 1, 0, 0, S(6), 0, true, false)).register_offset);
        assert!(plan(|a| a.mubuf("buffer_store_dword", 1, 0, 0, I(0), 0, true, false)).pixel_writes_memory);
    }

    /// CODEX 06:39: a primitive stage's volume and sampler (its image table) are reads, kept
    /// beside its V#'s; before, they refused the V# match and cleared the draw's known ranges.
    #[test]
    fn a_primitive_stage_keeps_its_image_and_buffer_reads() {
        use rdna::asm::Src::I;
        let buffer = plan(|a| a.mubuf("buffer_load_dword", 1, 0, 0, I(0), 0, true, false)).resources[0].clone();
        let image = rdna::analysis::Resource { kind: ResKind::Image, ..buffer.clone() };
        let sampler = rdna::analysis::Resource { kind: ResKind::Sampler, ..buffer.clone() };
        let resources = [image.clone(), sampler, buffer.clone()];
        let volume = vec![0x03b47800, 0x44700000, 0x001dc035, 0xa0900fac, 0x47, 0x700000, 0, 0];
        let descriptors = [Some(volume.clone()), Some(vec![0; 4]), Some(vec![0x10_0000, 16 << 16, 0x100, 0])];
        let live = |_: u64, _: u64| true;
        let reads = gfx12_direct_reads(true, false, &[0, 0, 4096], &resources, &descriptors, live).unwrap();
        assert!(gfx12_direct_reads(true, false, &[0, 0, 4097], &resources, &descriptors, live).is_err());
        let surface = crate::native_images::GuestSurface::plan(crate::native_images::GuestTexture::decode(volume.clone().try_into().unwrap()),
            Some(super::super::native_table::GUEST_PIPES_LOG2)).unwrap().range();
        assert_eq!(reads, vec![(surface.start, surface.end - surface.start), (0x10_0000, 16 * 0x100 + 15)]);
        assert!(surface.start == 0x3b4780000 && surface.end > surface.start);
        // Without image reads (the old primitive path) the same draw is refused, never shortened.
        assert!(gfx12_direct_reads(false, false, &[], &resources, &descriptors, live).is_err());
        // A written image is not a read: still refused unless it is a PS storage draw's.
        let written = [rdna::analysis::Resource { written: true, ..image }, buffer];
        assert!(gfx12_direct_reads(true, false, &[], &written, &[Some(volume), descriptors[2].clone()], live).is_err());
        assert_eq!(gfx12_direct_reads(true, true, &[], &written, &[None, descriptors[2].clone()], live).unwrap().len(), 1);
    }

    /// R2 06:53: the ordering half. A node that writes a volume's bytes, then a primitive
    /// stage reading that volume through its table: the draw's Access stays known and holds
    /// the volume, and both orderings find the writer: a dirty shadow over it goes back first
    /// (`overlapping`, as table_make_current_all), and a submitted writer of it is waited for.
    #[test]
    fn a_primitive_stage_reading_a_written_volume_waits_for_its_writer() {
        use super::super::submitted_wait::{SubmittedLabels, Write};
        use crate::sync::{QueueId, Ticket, TicketSet};
        use rdna::asm::Src::I;
        let buffer = plan(|a| a.mubuf("buffer_load_dword", 1, 0, 0, I(0), 0, true, false)).resources[0].clone();
        let resources = [rdna::analysis::Resource { kind: ResKind::Image, ..buffer.clone() },
            rdna::analysis::Resource { kind: ResKind::Sampler, ..buffer.clone() }, buffer];
        let volume = vec![0x03b47800, 0x44700000, 0x001dc035, 0xa0900fac, 0x47, 0x700000, 0, 0];
        let descriptors = [Some(volume), Some(vec![0; 4]), Some(vec![0x10_0000, 16 << 16, 0x100, 0])];
        let reads = gfx12_direct_reads(true, false, &[], &resources, &descriptors, |_, _| true).unwrap();
        let mut access = Access { reads: Some(Vec::new()), writes: Some(Vec::new()) };
        access.add(&Access { reads: Some(reads), writes: Some(Vec::new()) });
        let known = access.reads.clone().expect("the draw's reads stay known");
        let (start, len) = known[0];
        assert!(len > 0 && known.len() == 2);
        // The writer: one compute node that wrote the volume's middle page.
        let written = start + len / 2;
        let dirty = [(start, start..start + len)];
        assert_eq!(super::super::native_table::overlapping(dirty.iter().cloned(), written, written + 4096), vec![start]);
        assert!(known.iter().any(|&(a, n)| a <= written && written < a + n));
        let q = QueueId(0);
        let mut labels = SubmittedLabels::default();
        labels.record(gpu_backend::QueueId(0), Ticket { queue: q, seq: 1 }, TicketSet::EMPTY, vec![Write::Shader], Some(vec![(written, 4096)]));
        labels.record(gpu_backend::QueueId(0), Ticket { queue: q, seq: 2 }, TicketSet::EMPTY, vec![Write::Shader], Some(vec![]));
        let waits: Vec<u64> = known.iter().map(|&(a, n)| labels.last_conflict(q, 0, 2, a, n)).collect();
        assert_eq!(waits, vec![1, 0], "the volume waits for its writer, the V# does not");
        // The old path (no image reads) refused, and an unknown Access is never a known empty one.
        assert!(gfx12_direct_reads(false, false, &[], &resources, &descriptors, |_, _| true).is_err());
    }

    /// R2 07:12: a draw onto a surface a compute pass wrote through its shadow renders into that
    /// shadow only when it has the private backing's exact shape (MEM 07:12: 64x64 and
    /// 2560x1440 targets share a base).
    #[test]
    fn a_colour_target_renders_into_a_shadow_of_its_own_shape_only() {
        use crate::native_images::linear_colour_fit;
        let lit = (2560, 1440, 8);
        let shadow = (2560, 1440, 2560 * 8, 8, 2560 * 1440 * 8);
        assert!(linear_colour_fit(true, shadow, lit));
        assert!(!linear_colour_fit(true, shadow, (64, 64, 8)), "an alias at the same base");
        assert!(!linear_colour_fit(false, shadow, lit), "an array, volume, BC or mip chain");
        assert!(!linear_colour_fit(true, (2560, 1440, 2560 * 8 + 256, 8, 1 << 30), lit), "padded rows");
        assert!(!linear_colour_fit(true, (2560, 1440, 2560 * 8, 4, 1 << 30), lit), "texel size");
        assert!(!linear_colour_fit(true, (2560, 1440, 2560 * 8, 8, 2560 * 1440 * 8 - 1), lit), "short buffer");
    }

    #[test]
    fn a_draw_reading_unmapped_memory_is_refused() {
        use rdna::asm::Src::I;
        let plan = plan(|a| a.mubuf("buffer_load_dword", 1, 0, 0, I(0), 0, true, false));
        let live = |va: u64, len: u64| va >= 0x10_0000 && va + len <= 0x20_0000;
        let check = |words: [u32; 4], scalar: &[(u64, u64)]| dead_input(&plan.resources, &[Some(words.to_vec())], scalar, live);
        assert_eq!(check([0x10_0000, 16 << 16, 0x1000, 0], &[]), None);
        // Unmapped, and mapped only in part.
        assert_eq!(check([0x30_0000, 16 << 16, 4, 0], &[]), Some(("V#", 0x30_0000, 64)));
        assert_eq!(check([0x1f_fff0, 16 << 16, 2, 0], &[]), Some(("V#", 0x1f_fff0, 32)));
        // Null descriptors read nothing.
        assert_eq!(check([0; 4], &[]), None);
        assert_eq!(check([0x30_0000, 16 << 16, 0, 0], &[]), None);
        assert_eq!(check([0; 4], &[(0x30_0000, 16)]), Some(("scalar load", 0x30_0000, 16)));
        assert_ne!(dead_why(&[]), dead_why(&[(0x30_0000, 0x30_1000)]));
    }

    #[test]
    fn pixel_allocation_covers_unread_spi_inputs_without_shrinking_code() {
        assert_eq!(pixel_vgpr_blocks(0, 2, 64), 0);
        assert_eq!(pixel_vgpr_blocks(0, 0x0a, 64), 1); // pull + center = 5
        assert_eq!(pixel_vgpr_blocks(0, 0xff80, 32), 1); // 9 scalar inputs
        assert_eq!(pixel_vgpr_blocks(0, 0xffff, 64), 5); // 24 registers
        assert_eq!(pixel_vgpr_blocks(0, 0xffff, 32), 2);
        assert_eq!(pixel_vgpr_blocks(9, 2, 64), 2);
        assert_eq!(pixel_vgpr_blocks(0, 0xffff_0000, 64), 0);
    }

    #[test]
    fn a_shader_without_vgprs_still_gets_one_block() {
        assert_eq!([0, 1, 4, 5, 9].map(|n| vgpr_blocks(n, 64)), [0, 0, 0, 1, 2]);
        assert_eq!([0, 8, 9].map(|n| vgpr_blocks(n, 32)), [0, 0, 1]);
    }
}
