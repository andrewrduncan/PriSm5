//! Draws (docs/RENDERER.md milestone 3): the NGG primitive shader runs as a
//! Vulkan vertex shader, the pixel shader as the fragment shader, rect lists
//! are expanded by a generated geometry shader. Color and depth targets come
//! from the CB/DB registers and live in the image cache (shared with textures
//! by guest address); draws record into the queue's command buffer inside
//! dynamic-rendering instances that last while the attachments stay the same.

use crate::gpu::hal;
use super::*;
use crate::gpu::images::{self, Surface, Target};
use crate::gpu::planes::PlaneTiling;
use std::hash::{Hash, Hasher};
use std::sync::atomic::AtomicU32;

pub static DRAWN: AtomicU64 = AtomicU64::new(0);

/// `DS_RUN_CENSUS`: the run a GPU-resolved pair's draws on this thread would be appended to:
/// its pair, run roots' values, run user words and per-item buffers' formats as of its first
/// draw (`Exec::run_census_note`).
struct RcRun {
    pair: (u64, u64),
    roots: Vec<u64>,
    user: Vec<u32>,
    formats: Vec<(u8, u16)>,
}

thread_local! {
    static RC_RUN: std::cell::RefCell<Option<RcRun>> = const { std::cell::RefCell::new(None) };
    /// Diagnosis (`DS_TRACE_CLEARS`): each colour target's metadata as last bound by a draw on this
    /// thread (a change is logged: issue #6's render target never claiming on its block).
    static BOUND_META: std::cell::RefCell<std::collections::HashMap<u64, u64>> = std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Draws without visible effect here (metadata passes, all writes disabled).
pub static DRAW_NOOP: AtomicU64 = AtomicU64::new(0);
pub static DRAW_SKIPPED: AtomicU64 = AtomicU64::new(0);
/// Indexed indirect draws recorded with the GPU reading their arguments.
pub static GPU_ARG_DRAWS: AtomicU64 = AtomicU64::new(0);
/// Of them, those recorded as a repeat of the draw before (`draw_repeat`).
pub static REPEAT_DRAWS: AtomicU64 = AtomicU64::new(0);
/// Buffer-delta draws (`tune buffer_delta`): [candidates (right after a
/// full draw kept for them, with its programs and context state), taken,
/// refused: sync or diagnosis modes; other translations or index use;
/// other images or samplers; image lookups changed; a fast clear or reload
/// pending for its images (a held executor's own included); textures not
/// known unwritten; another rendering instance].
pub static DELTA: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// `tune buffer_delta 2`: [draws verified, differences from the full path:
/// a texture wait, targets or pipeline, an image hazard, the rendering
/// instance ended, dynamic state recorded, other bound images or samplers].
pub static DELTA_VERIFY: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Buffer-delta draws' stages: [binding the last draw's images and samplers,
/// looking them up (their memos' generations or the frame moved, or the
/// last draw's came from the image cache)].
pub static DELTA_BIND: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// DS_STEP_LAPS: draws step time in all by kind (DRAW_KINDS), other / buffer-delta:
/// [ns, draws] (a batch first draws apart).
static DELTA_COST: [[[AtomicU64; 2]; 2]; 3] = [const { [const { [const { AtomicU64::new(0) }; 2] }; 2] }; 3];
/// DS_STEP_LAPS: a draw's steps (`DRAW_STEP_NAMES`, ns; slot 18 the draws) by class (a batch's
/// first draws apart): 4 for the graphics CP's workers + 2 for a draw without colour targets
/// + 1 for a buffer-delta draw.
static STEPS_SPLIT: [[AtomicU64; 19]; 8] = [const { [const { AtomicU64::new(0) }; 19] }; 8];
/// Pixel stages that read no memory, their preparation taken from the draw before
/// (`Exec::empty_ps`): [taken (counted with `DS_STEP_LAPS` only), compared with a fresh
/// preparation (`tune buffer_delta` 2), differing].
pub static EMPTY_PS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether a prepared stage depends on no guest memory: nothing read, no resources.
fn reads_nothing(p: &Prepared) -> bool {
    p.found.reads.is_empty() && p.found.resources.is_empty() && p.found.unread.is_empty() && p.found.data_loads.is_empty() && p.cmp_images == 0
}

/// Whether two preparations of a stage are the same (`tune buffer_delta` 2).
fn same_prepared(a: &Prepared, b: &Prepared) -> bool {
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::StateChange);
    a.addr == b.addr && std::sync::Arc::ptr_eq(&a.found.tr, &b.found.tr) && a.sgpr_data == b.sgpr_data && a.user == b.user && a.code_hash == b.code_hash && reads_nothing(b)
}

/// Status part: `STEPS_SPLIT`.
pub(super) fn steps_split_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let mut out = String::new();
    for (c, steps) in STEPS_SPLIT.iter().enumerate() {
        let n = steps[18].load(Relaxed);
        if n == 0 {
            continue;
        }
        let all: u64 = steps[..18].iter().map(|s| s.load(Relaxed)).sum();
        let parts: Vec<String> = super::DRAW_STEP_NAMES.iter().zip(steps.iter()).map(|(name, s)| format!("{name} {:.2}", s.load(Relaxed) as f64 / n as f64 / 1e3)).collect();
        out.push_str(&format!(
            "    a draw by step ({}, {}, {}: {n}, {:.2} us each): {}\n",
            if c & 4 != 0 { "workers" } else { "the graphics CP" },
            if c & 2 != 0 { "depth only" } else { "colour targets" },
            if c & 1 != 0 { "buffer-delta" } else { "full" },
            all as f64 / n as f64 / 1e3,
            parts.join(", ")
        ));
    }
    out
}
/// DS_STEP_LAPS: draws that were not buffer-delta draws (a batch first draws apart): [all, the
/// pair of the draw before (refused as a delta), of the one before that, of one of the two
/// before those, of one of four more, none (the first draw since a dispatch or of its
/// instance), none of the last eight pairs].
static PAIR_CENSUS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Buffer-delta draws whose rendering instance had ended by the time they were recorded
/// (`draw_inner`): begun again for them.
static DELTA_AGAIN: AtomicU64 = AtomicU64::new(0);

/// What a full draw's targets, pipeline and hazard check gave, that a
/// buffer-delta draw right after it takes over (`DrawDelta`).
#[derive(Clone, Copy)]
struct Fixed {
    colors: [Option<Target>; MAX_RT],
    depth: Option<Target>,
    area: (u32, u32),
    scissor: (i32, i32, i32, i32),
    z_test: bool,
    z_write: bool,
    s_test: bool,
    s_write: bool,
    clear_z: bool,
    clear_s: bool,
    dctl: u32,
    sctl: u32,
    refm: u32,
    refm_bf: u32,
    pipe: Pipe,
    /// Its stages write memory.
    writes: bool,
    /// Its image hazards were pending.
    hazard: bool,
    /// `images::LOOKUP_GEN` before its targets were looked up.
    lookup_gen: u64,
}

thread_local! {
    /// Where the recording thread last ended a rendering instance (`DS_METAL_ROUTE_STATS`).
    pub(crate) static PASS_END_AT: std::cell::Cell<Option<&'static std::panic::Location<'static>>> = const { std::cell::Cell::new(None) };
}

impl Fixed {
    /// Whether the full path's results are these (`tune buffer_delta 2`).
    fn same_as(&self, o: &Fixed) -> bool {
        let t = |x: &Option<Target>| x.map(|t| (t.image, t.view, t.format, t.width, t.height));
        self.colors.iter().map(t).eq(o.colors.iter().map(t))
            && t(&self.depth) == t(&o.depth)
            && (self.area, self.scissor) == (o.area, o.scissor)
            && [self.z_test, self.z_write, self.s_test, self.s_write, self.clear_z, self.clear_s, self.writes] == [o.z_test, o.z_write, o.s_test, o.s_write, o.clear_z, o.clear_s, o.writes]
            && [self.dctl, self.sctl, self.refm, self.refm_bf] == [o.dctl, o.sctl, o.refm, o.refm_bf]
            && (self.pipe.pipeline, self.pipe.layout, self.pipe.set_layout, self.pipe.push) == (o.pipe.pipeline, o.pipe.layout, o.pipe.set_layout, o.pipe.push)
    }
}

/// The last full draw of an executor that a draw right after it can take
/// over (a buffer-delta draw, `tune buffer_delta`, RENDERER.md): such a
/// draw records its buffers, SGPR data, indices and the draw; texture sync,
/// targets, pipeline, image hazards, the rendering instance and dynamic
/// state are this draw's, and its bound images and samplers while their
/// memos hold.
#[derive(Default)]
pub(super) struct DrawDelta {
    /// Valid for a draw at this (batch, recorded-command count) only (taken
    /// by every draw: one that returns early leaves none).
    pub(super) at: Option<(u64, u64)>,
    /// The stages' translations.
    keys: [u64; 2],
    /// Indexed.
    index: bool,
    /// The stages' images and samplers (`image_sig`).
    images: Vec<(u32, [u32; 8])>,
    /// The textures' ranges (texture sync's).
    textures: Vec<(u64, u64)>,
    /// The attachments' and images' keys (the hazard check's).
    used: Vec<images::ImageKey>,
    fixed: Option<Fixed>,
    /// This executor's counts not yet added to `DELTA` and `DELTA_BIND`
    /// (every `DELTA_FLUSH` candidates: nine recording threads adding to
    /// shared counters at every draw contended for their cache lines).
    counts: [u64; 11],
    /// The last draw's stages' bound images and samplers, when both came
    /// from the binding memos, and the generations they hold for
    /// (`images::LOOKUP_GEN`, `track::GEN`, the frame: `exec::bind_gens`).
    bind: [BoundImages; 2],
    bind_gens: Option<[u64; 3]>,
}

/// A stage's bound images and samplers (`Bound`'s).
#[derive(Default)]
struct BoundImages {
    imgs: Vec<(u32, hal::DescKind, hal::ImageBinding)>,
    /// Its image tables (`table_delta_on`).
    img_arrays: Vec<(u32, hal::DescKind, Vec<hal::ImageBinding>)>,
    images: Vec<hal::Image>,
    stencil_views: Vec<hal::Image>,
}

#[cfg(gpu_metal)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct StageCacheKey {
    registers: (u64, u64),
    generations: [u64; 3],
    base_instance: Option<u16>,
    /// 0 a vertex stage, 1 a mesh stage of points, 2 one of triangles.
    mesh: u8,
}

#[cfg(gpu_metal)]
#[derive(Default)]
pub(super) struct DrawStageCache {
    last_key: Option<StageCacheKey>,
    prepared: Option<(StageCacheKey, Prepared, Option<shaders::DrawPayload>)>,
    pub(super) images: DrawImageCache,
}

#[cfg(gpu_metal)]
static CACHE_PREP: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];
#[cfg(gpu_metal)]
static CACHE_IMAGES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
#[cfg(gpu_metal)]
static VSHARP_BINDINGS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(gpu_metal)]
pub(in crate::gpu) fn reset_draw_cache_stats() {
    for counter in CACHE_PREP.iter().flatten().chain(&CACHE_IMAGES).chain(&VSHARP_BINDINGS).chain(CENSUS.iter().flatten()) {
        counter.store(0, Ordering::Relaxed);
    }
}

#[cfg(gpu_metal)]
pub(in crate::gpu) fn draw_cache_line() -> String {
    let [[vs, vs_hits], [ps, ps_hits]] = CACHE_PREP.each_ref().map(|a| a.each_ref().map(|v| v.load(Ordering::Relaxed)));
    let [images, image_hits] = CACHE_IMAGES.each_ref().map(|v| v.load(Ordering::Relaxed));
    let mut line = String::new();
    if vs + ps != 0 {
        line = format!("    draw cache (gpu-gfx profile window): vertex {vs_hits}/{vs}, pixel {ps_hits}/{ps}, sampled bindings {image_hits}/{images}\n");
    }
    let [vsharp, gpu] = VSHARP_BINDINGS.each_ref().map(|v| v.load(Ordering::Relaxed));
    if vsharp != 0 {
        use std::fmt::Write;
        let _ = writeln!(line, "    Metal V# bindings (gpu-gfx profile window): GPU {gpu}/{vsharp}");
    }
    if census_on() {
        use std::fmt::Write;
        let _ = write!(line, "    Metal per-draw census (changed/compared)");
        for (name, counters) in ["user dwords", "data-only scalar dwords", "other scalar dwords", "V# descriptors", "T# descriptors", "samplers", "stages with different reads or words"].into_iter().zip(&CENSUS) {
            let [n, changed] = counters.each_ref().map(|v| v.load(Ordering::Relaxed));
            let _ = write!(line, ", {name} {changed}/{n}");
        }
        line.push('\n');
    }
    line
}

#[cfg(gpu_metal)]
static CENSUS: [[AtomicU64; 2]; 7] = [const { [const { AtomicU64::new(0) }; 2] }; 7];

#[cfg(gpu_metal)]
fn census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_GPU_PERDRAW_CENSUS").ok().as_deref() == Some("1"))
}

#[cfg(gpu_metal)]
fn census_stage(p: &Prepared, previous: &mut Option<Prepared>) {
    let old = previous.replace(p.clone());
    let Some(old) = old.filter(|old| old.addr == p.addr && std::sync::Arc::ptr_eq(&old.tr, &p.tr)) else { return };
    let note = |kind: usize, changed: bool| {
        CENSUS[kind][0].fetch_add(1, Ordering::Relaxed);
        if changed {
            CENSUS[kind][1].fetch_add(1, Ordering::Relaxed);
        }
    };
    for (a, b) in p.user.iter().zip(old.user.iter()).take(p.tr.spec.user_sgprs as usize) {
        note(0, a != b);
    }
    // Compare scalar results by their upload slots so moving a ring allocation
    // does not itself count as a change in the data read from it.
    let mut slot = rdna::translate::SGPR_DATA_USER as usize;
    for (load, &data) in p.tr.plan.loads.iter().zip(&p.tr.plan.load_data) {
        let end = slot + load.dwords as usize;
        for (a, b) in p.sgpr_data[slot..end].iter().zip(&old.sgpr_data[slot..end]) {
            note(if data { 1 } else { 2 }, a != b);
        }
        slot = end;
    }
    for (a, b) in p.resources.iter().zip(&old.resources) {
        match (a, b) {
            (Resolved::Buffer(a), Resolved::Buffer(b)) => note(3, a != b),
            (Resolved::Image(a), Resolved::Image(b)) => note(4, a != b),
            (Resolved::Sampler(a), Resolved::Sampler(b)) => note(5, a != b),
            _ => {}
        }
    }
    note(6, p.words != old.words || p.reads != old.reads);
}

#[cfg(gpu_metal)]
impl Exec {
    /// Specialize only buffers for which the ordinary Metal binding would
    /// already read the complete guest range in place.
    fn resolve_draw_vsharp(&self, p: &mut Prepared) {
        let spec = &p.tr.spec;
        if spec.addresses || spec.gpu_loads != 0 || spec.gpu_res != 0 || spec.write_marks
            || p.tr.out.guest_reads || !p.unread.is_empty() || !self.resident.is_empty()
            || super::super::fe2::on() || super::super::resident::enabled()
            || super::super::tune::homes() || super::super::homes::any()
            || super::super::tune::race_checks() || !hal::caps().device_addresses
            || p.tr.vsharp_candidates == 0 || super::snap_prog(p.code_hash)
        {
            return;
        }
        let mut mask = 0;
        for (i, resolved) in p.resources.iter().take(64).enumerate() {
            if p.tr.vsharp_candidates & (1 << i) == 0 {
                continue;
            }
            let Resolved::Buffer(v) = resolved else { continue };
            if v.add_tid || v.base & 15 != 0 || v.raw[2] != v.num_records || shaders::count_in_doubt(v)
            {
                continue;
            }
            let Some(size) = v.byte_size() else { continue };
            if size <= super::CPU_SNAP_BYTES.max(super::super::tune::pre_max())
                || size & 15 != 0 || size > u32::MAX as u64
                || v.base < rdna::translate::PT_BASE || v.base + size > rdna::translate::PT_END
            {
                continue;
            }
            // Whole import: vector loads crossing a guest page boundary
            // must still land in the same contiguous Metal buffer.
            if super::span(v.base, size).is_some() {
                mask |= 1 << i;
            }
        }
        if mask != 0 && super::super::pagetable::address() != 0 {
            shaders::use_vsharp_translation(p, mask);
        }
    }
}

#[cfg(gpu_metal)]
impl DrawStageCache {
    fn prepare(
        &mut self, key: StageCacheKey, cp: &Cp, kind: shaders::StageKind,
        ahead: Option<std::sync::Arc<crate::gpu::ahead::Slot>>,
        prepare: impl FnOnce(&shaders::DrawStageRegs<'_>) -> Result<Prepared, String>,
        fallback: impl FnOnce(&Cp) -> Result<Prepared, String>,
    ) -> Result<Prepared, String> {
        let profile = crate::gpu::cpu_profile::active();
        if profile {
            CACHE_PREP[kind as usize][0].fetch_add(1, Ordering::Relaxed);
        }
        let repeated = self.last_key.replace(key) == Some(key);
        let perdraw = shaders::gpu_perdraw();
        let user = || {
            let base = shaders::draw_user_base(kind);
            let words: [u32; 32] = std::array::from_fn(|i| cp.reg(Space::Sh, base + i as u32));
            shaders::UserData::new(&words)
        };
        if let Some(p) = self.prepared.as_ref().and_then(|(old, p, payload)| {
            if *old != key || p.map_gen != crate::mem::MAP_GEN.load(Ordering::Acquire) || !shaders::depth_views_hold(p) {
                return None;
            }
            if let Some(payload) = payload {
                return payload.refresh(p, user());
            }
            ((!perdraw || p.user == user()) && shaders::draw_words_unchanged(p)).then(|| p.clone())
        }) {
            if profile {
                CACHE_PREP[kind as usize][1].fetch_add(1, Ordering::Relaxed);
            }
            for r in &p.resources {
                if let Resolved::Image(t) = r {
                    crate::gpu::lodstats::note(&t.raw);
                }
            }
            return Ok(p);
        }
        self.prepared = None;
        self.images.clear();
        // Most changing states only occur once. Let the second occurrence prove
        // that its full register dependency is covered before keeping it.
        let regs = shaders::DrawStageRegs::new(cp, kind);

        let p = match ahead.and_then(|s| crate::gpu::ahead::take(&s, cp, true))
            .filter(|p| kind != shaders::StageKind::Vertex || key.mesh != 0 || !p.tr.spec.ngg_mesh)
        {
            Some(p) => p,
            None if repeated => prepare(&regs)?,
            None => return fallback(cp),
        };
        if !regs.missed.get() && p.unread.is_empty() && p.tr.spec.probe.is_none() && !shaders::lod_rotated(&p)
            && !p.resources.iter().any(|r| matches!(r, Resolved::ImageTable(_)))
            && shaders::cacheable_draw_program(&p)
            && shaders::draw_cache_gens(if kind == shaders::StageKind::Vertex { p.addr } else { shaders::ngg_addr(cp) }) == Some(key.generations)
        {
            let payload = perdraw.then(|| shaders::DrawPayload::new(&p)).flatten();
            self.prepared = Some((key, p.clone(), payload));
        }
        Ok(p)
    }

    fn matches(&self, p: &Prepared) -> bool {
        if shaders::gpu_perdraw() && !p.tr.out.bindings.iter().any(|b| matches!(b.kind,
            BindingKind::Image(_) | BindingKind::ImageAlt(_) | BindingKind::Sampler(_) | BindingKind::CompareSampler(_)
        )) {
            return false;
        }
        self.prepared.as_ref().is_some_and(|(_, cached, _)| same_draw_resources(&cached.found, p))
    }

    fn clear(&mut self) {
        self.last_key = None;
        self.prepared = None;
        self.images.clear();
    }
}

/// Refreshing scalar snapshots can replace the read record while keeping
/// the same translation and resource descriptors.
#[cfg(gpu_metal)]
fn same_draw_resources(cached: &std::sync::Arc<shaders::Found>, p: &Prepared) -> bool {
    std::sync::Arc::ptr_eq(cached, &p.found) ||
        shaders::gpu_perdraw() && std::sync::Arc::ptr_eq(&cached.tr, &p.tr) && cached.resources == p.resources
}

/// Only sampled bindings from the existing view memo qualify. Its frame and
/// generations also bound the lifetime of the handles copied here.
#[cfg(gpu_metal)]
#[derive(Default)]
pub(super) struct DrawImageCache {
    key: Option<([u64; 6], std::sync::Arc<shaders::Found>)>,
    bound: BoundImages,
}

#[cfg(gpu_metal)]
impl DrawImageCache {
    fn clear(&mut self) {
        self.key = None;
    }

    pub(super) fn generations(gens: [u64; 3]) -> [u64; 6] {
        [
            gens[0], gens[1], gens[2],
            images::GPU_IMAGES_GEN.load(Ordering::Acquire),
            crate::gpu::track::RESET_GEN.load(Ordering::Acquire),
            crate::mem::MAP_GEN.load(Ordering::Acquire),
        ]
    }

    pub(super) fn reuse(&self, gens: [u64; 6], p: &Prepared, bound: &mut Bound) -> bool {
        let hit = self.key.as_ref().is_some_and(|(old, found)| *old == gens && same_draw_resources(found, p));
        if crate::gpu::cpu_profile::active() {
            CACHE_IMAGES[0].fetch_add(1, Ordering::Relaxed);
            if hit {
                CACHE_IMAGES[1].fetch_add(1, Ordering::Relaxed);
            }
        }
        if hit {
            self.bound.bind_into(bound);
        }
        hit
    }

    pub(super) fn remember(&mut self, gens: [u64; 6], p: &Prepared, bound: &Bound) {
        // No per-draw image arrays, storage or special views from the slow path.
        self.key = Some((gens, p.found.clone()));
        self.bound.imgs.clear();
        self.bound.imgs.extend_from_slice(&bound.imgs);
        self.bound.images.clear();
        self.bound.images.extend_from_slice(&bound.images);
        self.bound.stencil_views.clear();
        self.bound.stencil_views.extend_from_slice(&bound.stencil_views);
    }
}

impl BoundImages {
    fn bind_into(&self, bound: &mut Bound) {
        bound.imgs.extend_from_slice(&self.imgs);
        bound.img_arrays.extend_from_slice(&self.img_arrays);
        bound.images.extend_from_slice(&self.images);
        bound.stencil_views.extend_from_slice(&self.stencil_views);
    }
}

/// Candidates between additions of an executor's counts to the shared ones.
const DELTA_FLUSH: u64 = 1024;

impl DrawDelta {
    /// Counts `k` (`DELTA`'s index; `DELTA_BIND`'s from 9).
    fn count(&mut self, k: usize) {
        self.counts[k] += 1;
        if k == 0 && self.counts[0] >= DELTA_FLUSH {
            self.flush();
        }
    }

    fn flush(&mut self) {
        for (k, n) in self.counts.iter_mut().enumerate() {
            if *n != 0 {
                let c = if k < 9 { &DELTA[k] } else { &DELTA_BIND[k - 9] };
                c.fetch_add(std::mem::take(n), Ordering::Relaxed);
            }
        }
    }

    /// The generations the last draw's bound images and samplers hold for.
    pub(super) fn bind_gens(&self) -> Option<[u64; 3]> {
        self.bind_gens
    }

    /// Stage `k`'s images and samplers into `b` (`bind_stage`).
    pub(super) fn bind_into(&self, k: usize, b: &mut Bound) {
        self.bind[k].bind_into(b);
    }

    /// Whether `b` binds stage `k`'s images and samplers (`tune buffer_delta 2`).
    fn bind_same(&self, k: usize, b: &Bound) -> bool {
        let s = &self.bind[k];
        let info = |x: &(u32, hal::DescKind, hal::ImageBinding)| (x.0, x.1, hal::binding_key(&x.2));
        let table = |x: &(u32, hal::DescKind, Vec<hal::ImageBinding>)| (x.0, x.1, x.2.iter().map(hal::binding_key).collect::<Vec<_>>());
        s.imgs.iter().map(info).eq(b.imgs.iter().map(info)) && s.img_arrays.iter().map(table).eq(b.img_arrays.iter().map(table)) && s.images == b.images && s.stencil_views == b.stencil_views
    }
}

/// `DS_TABLE_DELTA=1` (off by default): draws whose stages have an image table can be buffer-delta
/// draws too, when every entry is the draw before's. Their tables are bound again without a lookup
/// when they came from the view memo (`tune table_views`), else looked up as for any draw.
/// Wolverine: nearly every draw has a table, and about half of the descriptor sets written differ
/// from the one before them in buffers only.
fn table_delta_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TABLE_DELTA").ok().as_deref() == Some("1"))
}

/// The stages' image and sampler resources (stage << 16 | resource, for an image table's entry k
/// also (k + 1) << 20; the descriptor's words), into `out`: false with an image table, unless
/// `table_delta_on`.
fn image_sig(stages: [Option<&Prepared>; 2], out: &mut Vec<(u32, [u32; 8])>) -> bool {
    out.clear();
    for (k, p) in stages.iter().enumerate() {
        let Some(p) = p else { continue };
        for (i, r) in p.resources.iter().enumerate() {
            let at = (k as u32) << 16 | i as u32;
            match r {
                Resolved::Image(t) => out.push((at, t.raw)),
                Resolved::Sampler(w) => out.push((at | 1 << 31, [w[0], w[1], w[2], w[3], 0, 0, 0, 0])),
                Resolved::ImageTable(e) if table_delta_on() => {
                    // (Null entries by their absence.)
                    out.extend(e.iter().enumerate().filter_map(|(n, t)| t.as_ref().map(|t| (at | (n as u32 + 1) << 20, t.raw))));
                }
                Resolved::ImageTable(_) | Resolved::ResidentTable { .. } => return false,
                _ => {}
            }
        }
    }
    true
}

/// A difference `tune buffer_delta 2` found (kind as `DELTA_VERIFY`'s,
/// less one), the first ones logged.
fn delta_mismatch(kind: usize, vs: u64, ps: u64) {
    let n = DELTA_VERIFY[1 + kind].fetch_add(1, Ordering::Relaxed);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if n < 4 && LOGGED.fetch_add(1, Ordering::Relaxed) < 24 {
        const WHAT: [&str; 6] = ["a texture wait", "other targets or pipeline", "an image hazard", "the rendering instance ended", "dynamic state recorded", "other bound images or samplers"];
        crate::warn!("gpu: buffer-delta verify: {} on the full path (vs {vs:#x} ps {ps:#x})", WHAT[kind]);
    }
}

/// Status part: `DELTA`, `DELTA_VERIFY`.
pub(super) fn delta_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let d: Vec<u64> = DELTA.iter().map(|c| c.load(Relaxed)).collect();
    if d[0] == 0 {
        return String::new();
    }
    let v: Vec<u64> = DELTA_VERIFY.iter().map(|c| c.load(Relaxed)).collect();
    let b: Vec<u64> = DELTA_BIND.iter().map(|c| c.load(Relaxed)).collect();
    let verified = if v[0] > 0 {
        format!("; verified {} (differences: texture waits {}, targets or pipeline {}, image hazards {}, instance ended {}, dynamic state {}, bound images or samplers {})", v[0], v[1], v[2], v[3], v[4], v[5], v[6])
    } else {
        String::new()
    };
    let costs = if super::laps() {
        let us = |k: usize, d: usize| DELTA_COST[k][d][0].load(Ordering::Relaxed) as f64 / DELTA_COST[k][d][1].load(Ordering::Relaxed).max(1) as f64 / 1e3;
        let n = |k: usize, d: usize| DELTA_COST[k][d][1].load(Ordering::Relaxed);
        format!(
            "
    a draw's steps in all (`DS_STEP_LAPS`, not a batch's first; buffer-delta / other): graphics serial {:.2} us ({}) / {:.2} ({}), own chunks {:.2} ({}) / {:.2} ({}), workers {:.2} ({}) / {:.2} ({})",
            us(0, 1), n(0, 1), us(0, 0), n(0, 0), us(1, 1), n(1, 1), us(1, 0), n(1, 0), us(2, 1), n(2, 1), us(2, 0), n(2, 0)
        )
        + &{
            let p: Vec<u64> = PAIR_CENSUS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
            format!(
                "\n    draws that were not buffer-delta draws (a batch's first apart): {}; with the pair of the draw before {}, of the one before that {}, of one of the two before those {}, of one of four more {}, the first since a dispatch or of its instance {}, none of the last eight pairs {}",
                p[0], p[1], p[2], p[3], p[4], p[5], p[6]
            )
        }
    } else {
        String::new()
    };
    let e: Vec<u64> = EMPTY_PS.iter().map(|c| c.load(Relaxed)).collect();
    let empty = if e.iter().any(|&x| x != 0) {
        format!("    pixel stages that read no memory: {} preparations taken from the draw before (counted with `DS_STEP_LAPS`), {} compared with a fresh one ({} differing; `tune buffer_delta` 2)\n", e[0], e[1], e[2])
    } else {
        String::new()
    };
    empty + &format!(
        "    buffer-delta draws: {} of {} candidates (refused: modes {}, translations or indices {}, images or samplers {}, image lookups {}, clears or reloads pending {}, textures {}, rendering instance {}; {} with the instance begun again); stages binding the draw before's images and samplers {}, looking them up {}{verified}{costs}\n",
        d[1], d[0], d[2], d[3], d[4], d[5], d[6], d[7], d[8], DELTA_AGAIN.load(Relaxed), b[0], b[1]
    )
}

/// An indexed indirect draw whose arguments the CPU read, drawn in
/// `cpu_args_base` mode with its indices in a home, that the next can
/// repeat (`draw_repeat_cpu`): the batch and `cmd_uses` right after it was
/// recorded, its index size and the home's buffer and offset bound last.
#[derive(Clone, Copy)]
pub(crate) struct Repeat {
    batch: u64,
    uses: u64,
    index: (u64, u32, u64),
    index_buf: hal::Buffer,
    index_off: u64,
}

const MAX_RT: usize = 8;

/// Active dynamic-rendering instance of an executor.
/// Dynamic graphics state recorded in the current command buffer: per
/// state its value plus one (0: not recorded yet), the bound pipeline, the
/// viewport, scissor, depth bias and blend constants (all of them as bits).
/// A new command buffer starts with nothing recorded; only draws record
/// graphics state, and every graphics pipeline makes the same states
/// dynamic. Re-setting unchanged state cost ~1.2 us per draw (~25 calls, run
/// 20261011-133502).
#[derive(Default)]
pub(crate) struct DynCache {
    words: [u64; DYN_SLOTS],
    pipeline: hal::Pipeline,
    /// The compute pipeline bound last in this command buffer.
    pub(crate) cs_pipeline: hal::Pipeline,
    /// The push descriptors in this command buffer, per bind point
    /// (graphics, compute; `bind_descriptors`).
    pub(crate) pushed: [super::PushedSet; 2],
    viewport: Option<[u32; 6]>,
    scissor: Option<[i32; 4]>,
    bias: Option<[u32; 3]>,
    blend: Option<[u32; 4]>,
    /// The draw state given last (Metal: `hal::Cmd::draw_state`).
    state: Option<hal::DrawState>,
}

const DYN_SLOTS: usize = 22;

impl DynCache {
    /// What it holds apart from the push descriptors (`tune buffer_delta 2`).
    fn sig(&self) -> ([u64; DYN_SLOTS], hal::Pipeline, Option<[u32; 6]>, Option<[i32; 4]>, Option<[u32; 3]>, Option<[u32; 4]>, Option<hal::DrawState>) {
        (self.words, self.pipeline, self.viewport, self.scissor, self.bias, self.blend, self.state)
    }

    /// Whether state `slot` must be recorded with value `v` (and notes it).
    fn set(&mut self, slot: usize, v: u64) -> bool {
        let w = v.wrapping_add(1);
        if self.words[slot] == w {
            return false;
        }
        self.words[slot] = w;
        true
    }
}

/// Records a draw's state, then the depth/stencil clear it asked for; true: the draw is the clear
/// alone (nothing more to record). Metal takes the whole block when it changed and applies it its
/// own way.
#[cfg(gpu_metal)]
fn emit_state(cmd: hal::CmdBuffer, dc: &mut DynCache, st: &hal::DrawState, clear: Option<hal::ClearAttachment>, no_colors: bool) -> bool {
    if dc.state.as_ref() != Some(st) {
        hal::Cmd::raw(cmd).draw_state(st);
        dc.state = Some(*st);
    }
    if let Some(ca) = clear {
        hal::Cmd::raw(cmd).clear_attachments(&[ca], &[st.scissor]);
        return no_colors;
    }
    false
}

/// Vulkan: the dynamic-state setters, each only when its value changed (`DynCache`), in the
/// order the core always recorded them.
#[cfg(not(gpu_metal))]
fn emit_state(cmd: hal::CmdBuffer, dc: &mut DynCache, st: &hal::DrawState, clear: Option<hal::ClearAttachment>, no_colors: bool) -> bool {
    let vp = st.viewport;
    let vpw = [vp.x.to_bits(), vp.y.to_bits(), vp.width.to_bits(), vp.height.to_bits(), vp.min_depth.to_bits(), vp.max_depth.to_bits()];
    if dc.viewport != Some(vpw) {
        hal::Cmd::raw(cmd).set_viewport(vp);
        dc.viewport = Some(vpw);
    }
    let sc = st.scissor;
    let scw = [sc.x, sc.y, sc.width as i32, sc.height as i32];
    if dc.scissor != Some(scw) {
        hal::Cmd::raw(cmd).set_scissor(sc);
        dc.scissor = Some(scw);
    }
    if let Some(ca) = clear {
        hal::Cmd::raw(cmd).clear_attachments(&[ca], &[sc]);
        if no_colors {
            return true;
        }
    }
    if dc.set(0, st.cull as u64) {
        hal::Cmd::raw(cmd).set_cull_mode(st.cull);
    }
    if dc.set(1, st.front as u64) {
        hal::Cmd::raw(cmd).set_front_face(st.front);
    }
    if dc.set(2, st.topology as u64) {
        hal::Cmd::raw(cmd).set_topology(st.topology);
    }
    if dc.set(3, st.restart as u64) {
        hal::Cmd::raw(cmd).set_primitive_restart(st.restart);
    }
    if dc.set(4, 0) {
        hal::Cmd::raw(cmd).set_rasterizer_discard(false);
    }
    if dc.set(5, st.depth_test as u64) {
        hal::Cmd::raw(cmd).set_depth_test(st.depth_test);
    }
    if dc.set(6, st.depth_write as u64) {
        hal::Cmd::raw(cmd).set_depth_write(st.depth_write);
    }
    if dc.set(7, st.depth_compare as u64) {
        hal::Cmd::raw(cmd).set_depth_compare(st.depth_compare);
    }
    if dc.set(8, st.depth_bounds.is_some() as u64) {
        hal::Cmd::raw(cmd).set_depth_bounds_enable(st.depth_bounds.is_some());
    }
    if let Some([lo, hi]) = st.depth_bounds {
        if dc.set(21, lo.to_bits() as u64 | (hi.to_bits() as u64) << 32) {
            hal::Cmd::raw(cmd).set_depth_bounds(lo, hi);
        }
    }
    if dc.set(9, st.stencil_test as u64) {
        hal::Cmd::raw(cmd).set_stencil_test(st.stencil_test);
    }
    let pack = |f: &hal::StencilFaceState| (f.fail as u64) | (f.pass as u64) << 16 | (f.depth_fail as u64) << 32 | (f.compare as u64) << 48;
    for (slot, face, f) in [(10, hal::StencilFace::Front, &st.faces[0]), (11, hal::StencilFace::Back, &st.faces[1])] {
        if dc.set(slot, pack(f)) {
            hal::Cmd::raw(cmd).set_stencil_op(face, f.fail, f.pass, f.depth_fail, f.compare);
        }
    }
    for (slot, face, v) in [(12, hal::StencilFace::Front, st.faces[0].reference), (13, hal::StencilFace::Back, st.faces[1].reference)] {
        if dc.set(slot, v as u64) {
            hal::Cmd::raw(cmd).set_stencil_reference(face, v);
        }
    }
    for (slot, face, v) in [(14, hal::StencilFace::Front, st.faces[0].compare_mask), (15, hal::StencilFace::Back, st.faces[1].compare_mask)] {
        if dc.set(slot, v as u64) {
            hal::Cmd::raw(cmd).set_stencil_compare_mask(face, v);
        }
    }
    for (slot, face, v) in [(16, hal::StencilFace::Front, st.faces[0].write_mask), (17, hal::StencilFace::Back, st.faces[1].write_mask)] {
        if dc.set(slot, v as u64) {
            hal::Cmd::raw(cmd).set_stencil_write_mask(face, v);
        }
    }
    if dc.set(18, st.bias.is_some() as u64) {
        hal::Cmd::raw(cmd).set_depth_bias_enable(st.bias.is_some());
    }
    if let Some([k, clamp, slope]) = st.bias {
        let bw = [k.to_bits(), clamp.to_bits(), slope.to_bits()];
        if dc.bias != Some(bw) {
            hal::Cmd::raw(cmd).set_depth_bias(k, clamp, slope);
            dc.bias = Some(bw);
        }
    }
    if dc.set(20, 1) {
        hal::Cmd::raw(cmd).set_line_width(1.0);
    }
    let bc = st.blend.map(f32::to_bits);
    if dc.blend != Some(bc) {
        hal::Cmd::raw(cmd).set_blend_constants(st.blend);
        dc.blend = Some(bc);
    }
    false
}

pub(super) struct Rendering {
    pub colors: [Option<Target>; MAX_RT],
    pub depth: Option<Target>,
    pub area: (u32, u32),
    /// Color attachments its draws wrote, and those they sampled; the depth
    /// attachment's depth and stencil aspects written and sampled (one
    /// instance never does both to one aspect of an attachment: `tune
    /// feedback_exact`).
    pub written: Vec<hal::Image>,
    pub sampled: Vec<hal::Image>,
    pub ds_written: [bool; 2],
    pub ds_sampled: [bool; 2],
}

/// Arguments of one draw packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawArgs {
    /// Vertices (non-indexed) or indices.
    pub count: u32,
    pub instances: u32,
    /// Guest address of the first index and the index size in bytes.
    pub index: Option<(u64, u32)>,
    /// First vertex (non-indexed) or vertex offset (indexed); None: VGT_INDX_OFFSET.
    pub base_vertex: Option<i32>,
    /// Added to the instance id VGPR (indirect draws whose packet names no
    /// start-instance SGPR; see the CP).
    pub first_instance: u32,
    /// The vertex stage's user-data word that takes the start instance from
    /// `gl_BaseInstance`: an indexed indirect draw whose arguments the CPU
    /// read, drawn with `first_instance` as Vulkan's first instance (`tune
    /// cpu_args_base`); None: any start instance is in that word's register.
    pub base_inst: Option<u16>,
    /// The arguments' guest address when the GPU takes them (`Exec::args_pending`): the counts
    /// here are then the most the draw may have (indices) or stand for any.
    pub gpu: Option<u64>,
}

impl super::Exec {
    /// A triangle draw (list, strip or fan) of a primitive shader that culls: mesh workgroups of
    /// `NGG_TRI_PRIMS` triangles at most (fewer where the program's subgroups are smaller,
    /// GE_CNTL and VGT_GS_ONCHIP_CNTL: its LDS is laid out for them), an instance a row, with the
    /// draw described in the SGPR data ring (`mesh::NGG_TRI_RECORD`). `snap`: the indices' copy.
    #[allow(clippy::too_many_arguments)]
    fn draw_triangle_subgroups(&mut self, cp: &Cp, cmd: hal::CmdBuffer, layout: hal::PipelineLayout, a: &DrawArgs, base_vertex: i32, prim: u32, snap: Option<(hal::Buffer, u64, u64)>, vs: u64) -> Result<(), String> {
        use rdna::translate::mesh;
        let tris = if prim == 4 { a.count / 3 } else { a.count.saturating_sub(2) };
        if a.gpu.is_none() && (tris == 0 || a.instances == 0) {
            return Ok(());
        }
        let ge = cp.reg(Space::Uc, 0x25B);
        let onchip = ctx_reg(cp, 0x28A44);
        let (most_prims, most_verts) = ([ge & 0x1FF, (onchip >> 11) & 0x7FF], [(ge >> 9) & 0x1FF, onchip & 0x7FF]);
        let group = most_prims.into_iter().chain(most_verts.map(|v| v / 3)).filter(|&n| n != 0).fold(mesh::NGG_TRI_PRIMS, u32::min);
        let unit = (ctx_reg(cp, 0x28AAC) & 0x7FFF).max(1);
        let whole = ctx_reg(cp, 0x28B54) >> 25 & 1;
        static NOTED: AtomicU64 = AtomicU64::new(0);
        if NOTED.fetch_add(1, Ordering::Relaxed) < 6 {
            crate::info!("gpu[{}]: triangle subgroups vs {vs:#x}: primitive type {prim}, {} vertices x{}, {group} triangles a group (GE_CNTL {ge:#x}, onchip {onchip:#x}), vertex offset unit {unit}, passthrough {whole}", self.name, a.count, a.instances);
        }
        let (at, size) = match a.index {
            Some((_, size)) if snap.is_some() => {
                let (buf, off, bias) = snap.unwrap();
                (hal::buffer_address(buf) + off + bias, size)
            }
            Some((addr, size)) => {
                let bytes = a.count as u64 * size as u64;
                let Some((buffer, start, _)) = super::span(addr, bytes) else {
                    return Err(format!("index buffer {addr:#x}+{bytes:#x} is not mapped GPU memory (draw skipped)"));
                };
                if let Some(s) = super::CP_WRITES.latest(&[(addr, bytes)]) {
                    self.submit_behind(s);
                }
                (hal::buffer_address(buffer) + (addr - start), size)
            }
            None => (0, 0),
        };
        let topology = match prim {
            4 => 0u32,
            6 => 1,
            _ => 2,
        };
        // (Without indices the first vertex counts on from the draw's; with them it is added.)
        let (first, offset) = if size == 0 { (base_vertex as u32, 0) } else { (0, base_vertex as u32) };
        let record: [u32; mesh::NGG_TRI_RECORD] = [at as u32, (at >> 32) as u32, size / 2 | topology << 2 | whole << 4, group | unit << 16, a.count, first, offset, a.first_instance];
        let off = self.ring_alloc_at(0, 4 * record.len() as u64, 16).ok_or("no room for a draw's record (draw skipped)")?;
        let (ring, ptr) = self.slots[self.cur].rings[0].ok_or("no SGPR data ring")?;
        unsafe { std::ptr::copy_nonoverlapping(record.as_ptr() as *const u8, (ptr as *mut u8).add(off as usize), 4 * record.len()) };
        let va = hal::buffer_address(ring) + off;
        // (All of the block: the index words hold the address, the draw words nothing.)
        let bytes: Vec<u8> = [va as u32, (va >> 32) as u32, 0, 0, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        super::push_translated_at(cmd, layout, hal::ShaderStages::MESH, mesh::NGG_PUSH_OFFSET, &bytes);
        match a.gpu {
            Some(args) => {
                // (The counts, and the record's, by the batch's prologue.)
                use rdna::kernels::{ARGS_RECORD, ARGS_TRIS, ARGS_TRIS_INDEXED};
                let (kind, indices) = if size == 0 { (ARGS_TRIS, 0) } else { (ARGS_TRIS_INDEXED, a.count) };
                let (buf, at, _) = self.args_record(args, kind, cp.args_flags(), group, indices, (size | ((prim == 4) as u32) << 8, va), None)?;
                hal::Cmd::raw(cmd).draw_mesh_tasks_indirect(buf, at, 1, 4 * ARGS_RECORD);
            }
            None => hal::Cmd::raw(cmd).draw_mesh_tasks(tris.div_ceil(group), a.instances, 1),
        }
        Ok(())
    }
}

/// `DS_MESH_DUMP` (diagnosis): every 64th mesh draw, the dumped invocations' registers so far
/// (per lane: v0-v31, s0-s47) appended to mesh_dump.txt in the run's directory (up to 8 MiB);
/// the buffer cleared. (Read as the draws are recorded: the dumps are of earlier draws.)
fn mesh_dump_report(vs: u64) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    if n % 64 != 63 {
        return;
    }
    let regs = super::debug_dump(true);
    let stride = rdna::translate::DUMP_STRIDE as usize;
    let mut out = format!("mesh draw {n} (vs {vs:#x}):\n");
    let mut k = 0;
    for (lane, r) in regs.chunks_exact(stride).take(rdna::translate::mesh::NGG_THREADS as usize).enumerate() {
        if r[385] == 0 {
            continue;
        }
        k += 1;
        use std::fmt::Write as _;
        let v: Vec<String> = r[..32].iter().map(|w| format!("{w:#x}")).collect();
        let sg: Vec<String> = r[256..256 + 48].iter().map(|w| format!("{w:#x}")).collect();
        let _ = writeln!(out, "{lane} ({} times) v0-31 {} | s0-47 {}", r[385], v.join(" "), sg.join(" "));
    }
    if k == 0 {
        return;
    }
    if let Some(dir) = crate::run_dir() {
        if std::fs::metadata(dir.join("mesh_dump.txt")).is_ok_and(|m| m.len() > 8 << 20) {
            return;
        }
        use std::io::Write as _;
        if let Ok(mut fl) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("mesh_dump.txt")) {
            let _ = fl.write_all(out.as_bytes());
        }
    }
}

/// Vertex invocations (count x instances) from which a draw is logged as
/// absurd (`Exec::note_huge_draw`).
const HUGE_DRAW: u64 = 1 << 26;
static HUGE_DRAWS: AtomicU64 = AtomicU64::new(0);

impl Exec {
    /// Logs a draw of `HUGE_DRAW` vertex invocations or more (its executor,
    /// packet, programs and arguments; the first 16 a boot).
    #[cold]
    fn note_huge_draw(&self, cp: &Cp, a: &DrawArgs) {
        if HUGE_DRAWS.fetch_add(1, Ordering::Relaxed) >= if draw_log_ps().is_some() || huge_draw() != HUGE_DRAW { 32 } else { 16 } {
            return;
        }
        let ps = ps_addr(cp);
        let scissor = (ctx_reg(cp, 0x28030), ctx_reg(cp, 0x28034));
        let viewport = (f32::from_bits(ctx_reg(cp, 0x2843c)), f32::from_bits(ctx_reg(cp, 0x28444)));
        crate::warn!(
            "gpu[{}]: a draw of {} x {} vertex invocations at packet {:#x} (vs {:#x} ps {ps:#x}, index {:?}, base vertex {:?}, first instance {}, screen scissor {:#x} {:#x}, viewport scale {:?}){}",
            self.name,
            a.count,
            a.instances,
            cp.packet_addr(),
            shaders::ngg_addr(cp),
            a.index,
            a.base_vertex,
            a.first_instance,
            scissor.0,
            scissor.1,
            viewport,
            if known_vertices(a) >= ABSURD_DRAW { ": dropped" } else { "" }
        );
    }
}

/// The pixel program of the draw being recorded (SPI_SHADER_PGM_LO/HI_PS).
fn ps_addr(cp: &Cp) -> u64 {
    ((cp.reg(Space::Sh, 0x08) as u64) | ((cp.reg(Space::Sh, 0x09) as u64 & 0xFF) << 32)) << 8
}

/// `HUGE_DRAW`, or `DS_HUGE_DRAW=<vertex invocations>` (a lower threshold
/// for finding a draw that holds the GPU; then the first 32 are logged).
fn huge_draw() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_HUGE_DRAW").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(HUGE_DRAW))
}

/// `DS_DRAW_LOG_PS=<hex>`: every draw with that pixel program is logged as
/// `note_huge_draw` logs huge ones (the first 32 a boot): a draw that held
/// the GPU for seconds without reaching `HUGE_DRAW` vertex invocations.
fn draw_log_ps() -> Option<u64> {
    static PS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *PS.get_or_init(|| {
        let v = std::env::var("DS_DRAW_LOG_PS").ok()?;
        u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()
    })
}

/// Vertex invocations (count x instances) from which a draw is dropped (`ABSURD_DROPPED`): no frame
/// of the title draws a billion vertices, and such a draw, its count read from stale data, held
/// the GPU until the device was lost (2026-11-23, a failing 16 GB first session: 1,056,800,768 x
/// 1,029 at a level load).
///
/// 2^28: a title's first frame of play drew 4 x 236,903,763 tile quads (just under 2^30), its
/// tile counter seeded once from a word an earlier pass had written, and the device was lost on a
/// Mac (the read's own fix: `Cp::sync_reads`).
const ABSURD_DRAW: u64 = rdna::kernels::ARGS_MAX_VERTICES as u64 + 1;

/// The vertex invocations `a` is known to make. None are known of a draw whose record the GPU
/// reads: its count here is its index buffer's size, and the kernel that reads the record drops
/// one of absurd size (`rdna::kernels::draw_args`). Black Flag keeps its models' indices in one
/// buffer of 2^28, and every such draw of them was dropped for it.
fn known_vertices(a: &DrawArgs) -> u64 {
    if a.gpu.is_some() { 0 } else { a.count as u64 * a.instances as u64 }
}

#[test]
fn a_draw_the_gpu_counts_is_not_absurd() {
    let draw = |count, gpu| DrawArgs { count, instances: 1, index: Some((0x1000, 4)), base_vertex: Some(0), first_instance: 0, base_inst: None, gpu };
    assert!(known_vertices(&draw(1 << 28, None)) >= ABSURD_DRAW);
    assert!(known_vertices(&draw((1 << 28) - 1, None)) < ABSURD_DRAW);
    assert_eq!(known_vertices(&draw(1 << 28, Some(0x2000))), 0);
}
pub static ABSURD_DROPPED: AtomicU64 = AtomicU64::new(0);

/// `draw` outcome when the vertex stage needs the start instance on the CPU
/// (`shaders::uses_user_word`): the command processor reads the arguments
/// and draws again.
pub const NEEDS_CPU_ARGS: &str = "indirect arguments needed on the CPU";

fn ctx_reg(cp: &Cp, a: u32) -> u32 {
    cp.reg(Space::Ctx, (a - 0x28000) / 4)
}

/// The vertex index offset of a draw whose packet carries none (DRAW_INDEX_AUTO,
/// DRAW_INDEX_2, ...): the first vertex, or the offset added to each index.
/// RDNA keeps it in GE_INDX_OFFSET (uconfig 0x30928); GCN's VGT_INDX_OFFSET
/// (context 0x28408) is read as well, one of them being 0. (Checked: GTA VI's
/// post chain draws its full-screen triangle, a 3-vertex strip, from GE_INDX_OFFSET's 3:
/// from 0 its corners made half a quad, the upper-left half of every 3D frame black.)
fn indx_offset(cp: &Cp) -> i32 {
    cp.reg(Space::Uc, 0x24A).wrapping_add(ctx_reg(cp, 0x28408)) as i32
}

/// Indexed strips and fans drawn: whole, and with the all-ones index cutting them (`strip_restart`).
static STRIPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The status line for `STRIPS`.
pub fn strips_line() -> String {
    let [whole, cut] = [0, 1].map(|k| STRIPS[k].load(Ordering::Relaxed));
    format!("    indexed strips and fans drawn: {cut} with the all-ones index cutting them, {whole} without\n")
}

/// Whether a draw's all-ones index cuts its strip or fan. RDNA keeps RESET_EN in
/// GE_MULTI_PRIM_IB_RESET_EN (uconfig 0x3092C); GCN's VGT_MULTI_PRIM_IB_RESET_EN (context 0x28A94)
/// is read as well. A list has nothing to cut. (Text drawn as one strip a letter, five indices
/// each, had every letter joined to the next by triangles.)
fn strip_restart(ge: u32, vgt: u32, prim: u32, indexed: bool) -> bool {
    (ge | vgt) & 1 != 0 && matches!(prim, 3 | 5 | 6) && indexed
}

fn f32r(v: u32) -> f32 {
    f32::from_bits(v)
}

/// CB_BLENDn_CONTROL blend factor.
fn blend_factor(f: u32) -> hal::BlendFactor {
    use hal::BlendFactor as B;
    match f {
        0 => B::Zero,
        1 => B::One,
        2 => B::SrcColor,
        3 => B::OneMinusSrcColor,
        4 => B::SrcAlpha,
        5 => B::OneMinusSrcAlpha,
        6 => B::DstAlpha,
        7 => B::OneMinusDstAlpha,
        8 => B::DstColor,
        9 => B::OneMinusDstColor,
        10 => B::SrcAlphaSaturate,
        13 => B::ConstantColor,
        14 => B::OneMinusConstantColor,
        15 => B::Src1Color,
        16 => B::OneMinusSrc1Color,
        17 => B::Src1Alpha,
        18 => B::OneMinusSrc1Alpha,
        19 => B::ConstantAlpha,
        20 => B::OneMinusConstantAlpha,
        _ => B::One,
    }
}

/// CB_BLENDn_CONTROL combine function.
fn blend_op(f: u32) -> hal::BlendOp {
    match f {
        1 => hal::BlendOp::Subtract,
        2 => hal::BlendOp::Min,
        3 => hal::BlendOp::Max,
        4 => hal::BlendOp::ReverseSubtract,
        _ => hal::BlendOp::Add,
    }
}

/// DB_DEPTH_CONTROL ZFUNC / STENCILFUNC.
fn compare_op(f: u32) -> hal::CompareOp {
    match f & 7 {
        0 => hal::CompareOp::Never,
        1 => hal::CompareOp::Less,
        2 => hal::CompareOp::Equal,
        3 => hal::CompareOp::LessOrEqual,
        4 => hal::CompareOp::Greater,
        5 => hal::CompareOp::NotEqual,
        6 => hal::CompareOp::GreaterOrEqual,
        _ => hal::CompareOp::Always,
    }
}

fn cb_draws_watch() -> Option<u64> {
    static W: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_CB_DRAWS").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()))
}

/// Draws skipped for a stencil test that never passes and nothing else they store.
pub static NEVER_STENCIL_SKIPS: AtomicU64 = AtomicU64::new(0);

fn never_stencil_kept() -> bool {
    static K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *K.get_or_init(|| std::env::var("DS_NEVER_STENCIL").is_ok_and(|v| v == "keep"))
}

/// The Vulkan stencil reference of one face: DB_STENCILREFMASK's test value (bits 0-7), or its op
/// value (bits 24-31) where that is the only one used: an op writes with REPLACE_OP (4), none with
/// REPLACE_TEST (3), and the face's function (`func`, DB_DEPTH_CONTROL's 3 bits) compares nothing
/// (NEVER 0, ALWAYS 7). Vulkan's REPLACE writes the reference; the console's REPLACE_OP the op
/// value. (G-buffer draws stamping each material's class into the stencil with REPLACE_OP and a
/// test value of 0 left it all 0, and a lighting pass per class that reads it lit only one.)
/// Where both values are used, the test value stays (`STENCIL_GAPS`).
fn stencil_reference(ops: u32, func: u32, refs: u32) -> u32 {
    let has = |o: u32| (0..3).any(|k| (ops >> (4 * k)) & 0xF == o);
    if has(4) && !has(3) && (func & 7 == 0 || func & 7 == 7) {
        (refs >> 24) & 0xFF
    } else {
        refs & 0xFF
    }
}

/// Whether a face adds or subtracts (ADD_CLAMP 5, SUB_CLAMP 6, ADD_WRAP 8, SUB_WRAP 9) an op value
/// other than 1: the hardware steps by DB_STENCILREFMASK's op value (bits 24-31), Vulkan's
/// INCREMENT/DECREMENT by 1 (`STENCIL_GAPS`' last kind, so a title counting in steps shows).
fn step_gap(ops: u32, refs: u32) -> bool {
    (0..3).any(|k| matches!((ops >> (4 * k)) & 0xF, 5 | 6 | 8 | 9)) && (refs >> 24) & 0xFF != 1
}

/// Whether a face writes with REPLACE_OP an op value its reference can't be (`stencil_reference`).
fn replace_op_gap(ops: u32, func: u32, refs: u32) -> bool {
    (0..3).any(|k| (ops >> (4 * k)) & 0xF == 4) && stencil_reference(ops & 0xFFF, func, refs) != (refs >> 24) & 0xFF
}

/// DB_STENCIL_CONTROL operation (ONES/logic ops approximated).
fn stencil_op(op: u32) -> hal::StencilOp {
    match op & 0xF {
        1 => hal::StencilOp::Zero,
        3 | 4 => hal::StencilOp::Replace,
        5 => hal::StencilOp::IncrementClamp,
        6 => hal::StencilOp::DecrementClamp,
        7 => hal::StencilOp::Invert,
        8 => hal::StencilOp::IncrementWrap,
        9 => hal::StencilOp::DecrementWrap,
        _ => hal::StencilOp::Keep,
    }
}

/// Draws with a stencil state Vulkan's cannot reproduce, by kind: [the
/// pixel shader exports the test value (DB_SHADER_CONTROL bit 1) and a
/// compare function or REPLACE_TEST op uses it, it exports the op value
/// (bit 2) and a REPLACE_OP op writes it, a REPLACE_OP op writes an op
/// value other than the test value (Vulkan replaces with the reference),
/// an op without a Vulkan equivalent (ONES, logic ops: KEEP; an add or
/// subtract by an op value other than 1, which Vulkan does by 1)]. Each
/// distinct (kind, pixel shader, registers) is logged once.
pub static STENCIL_GAPS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn note_stencil_gaps(ps: u64, dctl: u32, sctl: u32, refm: u32, refm_bf: u32, dbsc: u32) {
    let back = dctl & (1 << 7) != 0;
    let funcs = [(dctl >> 8) & 7, if back { (dctl >> 20) & 7 } else { (dctl >> 8) & 7 }];
    let bs = if back { sctl >> 12 } else { sctl };
    let ops = [sctl & 0xF, (sctl >> 4) & 0xF, (sctl >> 8) & 0xF, bs & 0xF, (bs >> 4) & 0xF, (bs >> 8) & 0xF];
    let uses_ref = funcs.iter().any(|&f| f != 0 && f != 7);
    let kinds = [
        dbsc & 2 != 0 && (uses_ref || ops.contains(&3)),
        dbsc & 4 != 0 && ops.contains(&4),
        // (Only where the test value is used as well: else the op value is the reference.)
        replace_op_gap(sctl, funcs[0], refm) || back && replace_op_gap(bs, funcs[1], refm_bf),
        ops.iter().any(|&o| o == 2 || o >= 10) || step_gap(sctl, refm) || back && step_gap(bs, refm_bf),
    ];
    if !kinds.iter().any(|&k| k) {
        return;
    }
    static SEEN: parking_lot::Mutex<Option<std::collections::HashSet<(usize, u64, u32, u32, u32, u32)>>> = parking_lot::Mutex::new(None);
    for (k, &on) in kinds.iter().enumerate() {
        if !on {
            continue;
        }
        STENCIL_GAPS[k].fetch_add(1, Ordering::Relaxed);
        let mut g = SEEN.lock();
        let seen = g.get_or_insert_with(Default::default);
        if seen.len() < 200 && seen.insert((k, ps, dctl, sctl, refm, dbsc)) {
            const NAMES: [&str; 4] = ["test value exported and used", "op value exported and replaced", "REPLACE_OP with an op value other than the test value", "an op without a Vulkan equivalent"];
            crate::info!("stencil gap: {} (ps {ps:#x}, depth_ctl {dctl:#x}, stencil_ctl {sctl:#x}, ref {refm:#x}/{refm_bf:#x}, db_shader {dbsc:#x})", NAMES[k]);
        }
    }
}

/// EQUAL depth test diagnosis (`DS_DEPTH_EQUAL_BIAS` or the `eqbias`
/// control command): f32 bits, NaN = off, infinity = always pass.
pub static EQUAL_BIAS: AtomicU32 = AtomicU32::new(0x7FC0_0000);

/// Added to a bias that keeps the EQUAL test (`eqbias =<units>`): the draws' depths that far from
/// the stored ones pass, no others.
pub const EQUAL_SHIFT: f32 = 65536.0;

pub fn set_equal_bias(v: Option<f32>) {
    EQUAL_BIAS.store(v.unwrap_or(f32::NAN).to_bits(), Ordering::Relaxed);
}

/// Real upscaling's stage B: the output pass's size constants (its scene image's width, height and
/// their reciprocals, f32, as its bicubic reads them) given for our composite at `o` instead of the
/// render size `r`, in the pixel stage's SGPR data as read. Returns the blocks changed.
fn patch_size_consts(data: &mut [u32], r: (u32, u32), o: (u32, u32)) -> usize {
    let (rw, rh) = ((r.0 as f32).to_bits(), (r.1 as f32).to_bits());
    let near = |w: u32, v: f32| (f32::from_bits(w) - v).abs() <= v * 1e-4;
    let (mut n, mut i) = (0, 0);
    while i + 4 <= data.len() {
        if data[i] == rw && data[i + 1] == rh && near(data[i + 2], 1.0 / r.0 as f32) && near(data[i + 3], 1.0 / r.1 as f32) {
            data[i] = (o.0 as f32).to_bits();
            data[i + 1] = (o.1 as f32).to_bits();
            data[i + 2] = (1.0 / o.0 as f32).to_bits();
            data[i + 3] = (1.0 / o.1 as f32).to_bits();
            n += 1;
            i += 4;
        } else {
            i += 1;
        }
    }
    n
}

/// Whether a draw trace is on (`DS_TRACE_PS`, `DS_TRACE_PS_BINS`, `DS_TRACE_ARGS`,
/// `DS_TRACE_DEPTH`): the draw path's one check while they are off.
#[inline]
fn draw_traces() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| ["DS_TRACE_PS", "DS_TRACE_PS_BINS", "DS_TRACE_ARGS", "DS_TRACE_DEPTH"].iter().any(|v| std::env::var_os(v).is_some()))
}

/// `DS_DECAL_CHECK=<hex image base>` (diagnosis, 2026-11-20): see `note_decal_bufs`.
pub fn decal_check() -> u64 {
    static D: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("DS_DECAL_CHECK").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).unwrap_or(0))
}

/// The read-only buffers bound for draws whose pixel stage stores to `decal_check`'s image:
/// (flip, program, guest base, the bytes as recorded (at most 256), buffer, offset of the base in
/// it), compared at the next `atprobe` with what that buffer holds then (`decal check` lines).
pub static DECAL_BUFS: parking_lot::Mutex<Vec<(u64, u64, u64, Vec<u8>, hal::Buffer, u64)>> = parking_lot::Mutex::new(Vec::new());

fn note_decal_bufs(p: &Prepared, b: &Bound) {
    let img = decal_check();
    if !p.found.resources.iter().enumerate().any(|(i, r)| matches!(r, Resolved::Image(t) if t.base == img) && p.tr.plan.resources.get(i).is_some_and(|x| x.written)) {
        return;
    }
    let flip = crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1;
    let mirror = super::super::resident::mirror_buffer().map(|m| m.0);
    let mut g = DECAL_BUFS.lock();
    if g.len() > 4096 {
        return;
    }
    for (i, r) in p.found.resources.iter().enumerate() {
        let Resolved::Buffer(v) = r else { continue };
        if p.tr.plan.resources.get(i).is_some_and(|x| x.written) {
            continue;
        }
        let len = (v.stride.max(16) as u64 * v.num_records.max(1) as u64).min(256) & !3;
        let Some(bn) = p.tr.out.bindings.iter().find(|bd| matches!(bd.kind, BindingKind::Buffer(j) if j == i)).map(|bd| bd.binding) else { continue };
        let Some(inf) = b.bufs.iter().find(|(x, _)| *x == bn).map(|(_, inf)| *inf) else { continue };
        // Only the mirror's placements: their offset is the guest address's.
        if Some(inf.buffer) != mirror || len == 0 || !super::super::resident::holds_range(v.base, len) || !super::super::cp::guest_readable(v.base, len) {
            continue;
        }
        let bytes: Vec<u8> = (0..len).map(|k| unsafe { std::ptr::read_volatile(::platform::guestspace::host(((v.base + k)) as u64) as *const u8) }).collect();
        g.push((flip, p.addr, v.base, bytes, inf.buffer, super::super::resident::mirror_at(v.base)));
    }
}

/// `skiprw <hex base>` (diagnosis): draws whose pixel stage writes the image at that base are
/// left out (0: none), and how many were.
pub static SKIP_RW: AtomicU64 = AtomicU64::new(0);
pub static SKIP_RW_N: AtomicU64 = AtomicU64::new(0);
/// The ordinals among a flip's such draws left out ([lo, hi); all by default), the current
/// flip's count, and the (ordinal, program)s logged.
pub static SKIP_RW_RANGE: parking_lot::Mutex<(u64, u64)> = parking_lot::Mutex::new((0, u64::MAX));
static SKIP_RW_ORD: parking_lot::Mutex<(u64, u64)> = parking_lot::Mutex::new((0, 0));
static SKIP_RW_SEEN: parking_lot::Mutex<std::collections::BTreeSet<(u64, u64)>> = parking_lot::Mutex::new(std::collections::BTreeSet::new());

/// Draws whose vertex shader is on this list are skipped (`skipvs` control
/// command; diagnosis).
static SKIP_VS: parking_lot::Mutex<Option<std::collections::HashSet<u64>>> = parking_lot::Mutex::new(None);
/// Whether the list has entries (read by every draw without the lock).
static SKIP_VS_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Adds or removes a vertex shader address; returns whether it is listed now.
/// `vsdump <hex vs>[,<hex vs>...] [n]` (control, diagnosis): the next n draws of each of
/// those vertex shaders log their buffer resources (base, first words, bound buffer), user
/// data and loads (`trace_ps_binding`'s lines, "trace ps <vs>").
static VS_DUMP: parking_lot::Mutex<Vec<(u64, u32)>> = parking_lot::Mutex::new(Vec::new());
static VS_DUMP_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn request_vs_dump(addrs: &[u64], n: u32) {
    let mut g = VS_DUMP.lock();
    g.retain(|(a, _)| !addrs.contains(a));
    g.extend(addrs.iter().map(|&a| (a, n)));
    VS_DUMP_ANY.store(!g.is_empty(), Ordering::Relaxed);
}

/// Whether a `vsdump` is waiting (bindings then note their placements for its lines).
pub(super) fn vs_dump_pending() -> bool {
    VS_DUMP_ANY.load(Ordering::Relaxed)
}

fn vs_dump_take(addr: u64) -> bool {
    if !VS_DUMP_ANY.load(Ordering::Relaxed) {
        return false;
    }
    let mut g = VS_DUMP.lock();
    let Some(i) = g.iter().position(|(a, _)| *a == addr) else { return false };
    g[i].1 -= 1;
    if g[i].1 == 0 {
        g.remove(i);
    }
    VS_DUMP_ANY.store(!g.is_empty(), Ordering::Relaxed);
    true
}

/// `psdump <hex ps> [n]` (control, diagnosis): the pixel program whose next n draws write what
/// the CPU holds of their buffers and pointers to the run directory (the address, draws left).
static PS_DUMP: parking_lot::Mutex<(u64, u32)> = parking_lot::Mutex::new((0, 0));
static PS_DUMP_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn request_ps_dump(addr: u64, n: u32) {
    *PS_DUMP.lock() = (addr, n);
    PS_DUMP_ANY.store(n > 0, Ordering::Relaxed);
}

/// One draw of the asked dump: `psdump-<flip>-<draws left>-res<N>-<base>.bin` per resource (a
/// buffer's stride times its records up to 4 MiB; a pointer's first 4 KiB, or less where the
/// mapping ends). Guest memory as the draw is recorded: what the GPU wrote is there only as far
/// as it was written back.
fn ps_dump(p: &Prepared) {
    let left = {
        let mut g = PS_DUMP.lock();
        if g.0 != p.addr || g.1 == 0 {
            return;
        }
        g.1 -= 1;
        PS_DUMP_ANY.store(g.1 > 0, Ordering::Relaxed);
        g.1
    };
    let Some(dir) = crate::run_dir() else { return };
    let flip = crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1;
    let mut names = Vec::new();
    for (i, r) in p.resources.iter().enumerate() {
        let (base, len, what) = match r {
            Resolved::Buffer(v) => (v.base, (v.stride.max(1) as u64 * v.num_records as u64).min(4 << 20), format!("stride {}, {} records", v.stride, v.num_records)),
            Resolved::Global(a, _) => (*a, (4..=12).rev().map(|k| 1u64 << k).find(|&n| crate::gpu::cp::guest_readable(*a, n)).unwrap_or(0), "global".to_string()),
            _ => continue,
        };
        if len == 0 || !crate::gpu::cp::guest_readable(base, len) {
            names.push(format!("res{i} {base:#x} not readable ({what})"));
            continue;
        }
        let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(base as u64) as *const u8, len as usize) };
        let name = format!("psdump-{flip}-{left:03}-res{i}-{base:x}.bin");
        if std::fs::write(dir.join(&name), bytes).is_ok() {
            names.push(format!("{name} ({what})"));
        }
    }
    crate::info!("psdump: ps {:#x}, flip {flip}, {left} draws left: {}", p.addr, names.join(", "));
}

/// Whether `skipvs`, `vslist`, `vsdump` or `psdump` is on: the repeat and GPU-append fast paths are then left
/// out, so every draw reaches `draw_inner`'s check (`skipvs` missed most draws without it).
fn diag_full_path() -> bool {
    SKIP_VS_ANY.load(Ordering::Relaxed) || VS_LIST_ON.load(Ordering::Relaxed) || VS_DUMP_ANY.load(Ordering::Relaxed) || PS_DUMP_ANY.load(Ordering::Relaxed)
}

pub fn toggle_skip_vs(addr: u64) -> bool {
    let mut g = SKIP_VS.lock();
    let s = g.get_or_insert_with(Default::default);
    let listed = if s.remove(&addr) {
        false
    } else {
        s.insert(addr);
        true
    };
    SKIP_VS_ANY.store(!s.is_empty(), Ordering::Relaxed);
    listed
}

/// `vslist <seconds>` (diagnosis): the vertex shaders drawn over the next seconds, with
/// their draws and vertices (times instances), logged by vertices when the time is up; with
/// `skipvs`, to find the draws behind a broken frame.
static VS_LIST: parking_lot::Mutex<Option<(std::time::Instant, std::collections::HashMap<u64, (u64, u64)>)>> = parking_lot::Mutex::new(None);
static VS_LIST_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn start_vs_list(seconds: f64) {
    *VS_LIST.lock() = Some((std::time::Instant::now() + std::time::Duration::from_secs_f64(seconds), Default::default()));
    VS_LIST_ON.store(true, Ordering::Relaxed);
}

fn note_vs(addr: u64, vertices: u64) {
    let mut g = VS_LIST.lock();
    let Some((end, m)) = g.as_mut() else { return };
    let e = m.entry(addr).or_default();
    e.0 += 1;
    e.1 += vertices;
    if std::time::Instant::now() >= *end {
        let mut v: Vec<_> = m.iter().map(|(a, (d, n))| (*n, *d, *a)).collect();
        v.sort_unstable_by(|x, y| y.cmp(x));
        let lines: Vec<String> = v.iter().map(|(n, d, a)| format!("  vs {a:#x}: {d} draws, {n} vertices")).collect();
        crate::info!("vslist: {} vertex shaders\n{}", v.len(), lines.join("\n"));
        *g = None;
        VS_LIST_ON.store(false, Ordering::Relaxed);
    }
}

/// `DS_TRACE_PS=<hex>[,<hex>...]` (diagnosis): each draw of those pixel programs logs, at the
/// flip it is recorded in, its image resources (T# base, type, size) and what they were bound
/// to (view and image handles, null views of a 2D/3D binding left unused), and whether the
/// bindings came from the thread's memo (`trace ps` lines).
fn trace_ps_addrs() -> &'static [u64] {
    static ADDRS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    ADDRS.get_or_init(|| {
        std::env::var("DS_TRACE_PS").unwrap_or_default().split([',', ';']).filter_map(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).collect()
    })
}

/// `DS_TRACE_DEPTH=<hex base>` (diagnosis): each flip's draws with a depth attachment at that
/// address, by attachment image, key and depth write (one line per flip and combination, with
/// the count of draws and the first draw's programs).
fn trace_depth_attachment(vs: u64, ps: u64, depth: &Option<Target>, z_write: bool) {
    static BASE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let base = *BASE.get_or_init(|| std::env::var("DS_TRACE_DEPTH").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).unwrap_or(0));
    let Some(d) = depth.as_ref().filter(|d| base != 0 && d.key.base == base) else { return };
    use crate::gpu::hal::AsRaw;
    static SEEN: parking_lot::Mutex<(u64, Vec<(u64, u32, u32, bool, u64, u64, u32)>)> = parking_lot::Mutex::new((0, Vec::new()));
    let flip = crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1;
    let mut g = SEEN.lock();
    if g.0 != flip {
        for &(img, w, h, zw, v, p, n) in &g.1 {
            crate::info!("trace depth {base:#x} for flip {}: image {img:x} {w}x{h} z write {zw}: {n} draws, first vs {v:#x} ps {p:#x}", g.0);
        }
        g.0 = flip;
        g.1.clear();
    }
    let img = d.image.as_raw();
    match g.1.iter_mut().find(|e| e.0 == img && e.3 == z_write) {
        Some(e) => e.6 += 1,
        None => g.1.push((img, d.key.width, d.key.height, z_write, vs, ps, 1)),
    }
}

/// `DS_TRACE_PS`: the traced draw's attachments (key base and image handle).
fn trace_ps_targets(ps: u64, colors: &[Option<Target>; MAX_RT], depth: &Option<Target>) {
    let addrs = trace_ps_addrs();
    if addrs.is_empty() || !addrs.contains(&ps) {
        return;
    }
    use crate::gpu::hal::AsRaw;
    let t: Vec<String> = colors.iter().enumerate().filter_map(|(i, c)| c.map(|c| format!("c{i}:{:#x}={:x}", c.key.base, c.image.as_raw()))).chain(depth.iter().map(|d| format!("z:{:#x}={:x}", d.key.base, d.image.as_raw()))).collect();
    crate::info!("trace ps {ps:#x} targets at flip {}: {}", crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1, t.join(" "));
}

/// `DS_TRACE_PS_BINS=<path>[;<path>...]` (diagnosis): programs whose code up to s_endpgm equals
/// those of a saved shader binary (a capture's `shaders/<address>.bin`) are traced as
/// `DS_TRACE_PS` addresses are, wherever this boot loaded them (level programs move).
fn trace_bin_match(addr: u64) -> bool {
    static BINS: std::sync::OnceLock<Vec<Vec<u8>>> = std::sync::OnceLock::new();
    let bins = BINS.get_or_init(|| {
        std::env::var("DS_TRACE_PS_BINS").unwrap_or_default().split(';').filter(|s| !s.is_empty()).filter_map(|p| std::fs::read(p.trim()).ok()).map(|mut b| {
            // The program up to its first s_endpgm (0xbf810000).
            let end = b.chunks_exact(4).position(|w| w == [0x00, 0x00, 0x81, 0xbf]).map_or(b.len(), |i| 4 * i + 4);
            b.truncate(end);
            b
        }).collect()
    });
    if bins.is_empty() {
        return false;
    }
    static SEEN: parking_lot::Mutex<Option<std::collections::HashMap<u64, bool>>> = parking_lot::Mutex::new(None);
    let mut g = SEEN.lock();
    let m = g.get_or_insert_with(Default::default);
    *m.entry(addr).or_insert_with(|| {
        let hit = bins.iter().any(|b| super::super::cp::guest_readable(addr, b.len() as u64) && unsafe { std::slice::from_raw_parts(::platform::guestspace::host(addr as u64) as *const u8, b.len()) } == &b[..]);
        if hit {
            crate::info!("trace ps: program {addr:#x} matches a DS_TRACE_PS_BINS binary");
        }
        hit
    })
}

thread_local! {
    /// The command processor is recording a draw whose indirect arguments lie at
    /// `DS_TRACE_ARGS` (diagnosis): its stages are traced as `DS_TRACE_PS` ones are.
    pub static TRACE_DRAW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `DS_TRACE_ARGS=<hex>` (diagnosis): the indirect argument address whose draws are traced.
pub fn trace_args_addr() -> u64 {
    static A: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *A.get_or_init(|| std::env::var("DS_TRACE_ARGS").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).unwrap_or(0))
}

/// `DS_TRACE_PS_REC=<first word>:<count>` (diagnosis, 2026-11-20): with `DS_TRACE_PS` /
/// `DS_TRACE_PS_BINS`, each traced draw logs one short line in place of the long ones (`trace
/// rec`): the flip, the indices (guest address and count) and instances, the user words, and
/// each buffer resource's base, stride and records with its guest words [first, first + count)
/// as they are when the draw is recorded (the remaining flicker's wall: the per-object record's
/// blend weight at word 28).
fn trace_rec_words() -> Option<(u64, u64)> {
    static W: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        let v = std::env::var("DS_TRACE_PS_REC").ok()?;
        let (a, b) = v.split_once(':')?;
        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
    })
}

fn trace_ps_binding(p: &Prepared, b: &Bound, note: Option<([u64; 3], bool)>, a: &DrawArgs) {
    let addrs = trace_ps_addrs();
    if !addrs.contains(&p.addr) && !trace_bin_match(p.addr) && !TRACE_DRAW.with(|c| c.get()) {
        return;
    }
    if let Some((first, n)) = trace_rec_words() {
        // (`DS_TRACE_PS_REC_PROBE=1`: only while `atprobe` runs.)
        if std::env::var("DS_TRACE_PS_REC_PROBE").is_ok_and(|v| v == "1") && super::AT_PROBE.lock().is_none() {
            return;
        }
        let bufs: Vec<String> = p.found.resources.iter().enumerate().filter_map(|(i, r)| match r {
            Resolved::Buffer(v) => {
                let words: Vec<String> = (first..first + n).map(|k| v.base + 4 * k).map(|w| if super::super::cp::guest_readable(w, 4) { format!("{:08x}", unsafe { std::ptr::read_volatile(::platform::guestspace::host(w as u64) as *const u32) }) } else { "-".into() }).collect();
                Some(format!("{i}:{:#x}/{}x{} [{}]", v.base, v.stride, v.num_records, words.join(" ")))
            }
            _ => None,
        }).collect();
        // (`DS_ATPROBE_BOUND`: the first buffer resource's binding, for `atprobe bound`.)
        if let Some((i, v)) = p.found.resources.iter().enumerate().find_map(|(i, r)| match r {
            Resolved::Buffer(v) => Some((i, v)),
            _ => None,
        }) {
            let bn = p.tr.out.bindings.iter().find(|bd| matches!(bd.kind, BindingKind::Buffer(j) if j == i)).map(|bd| bd.binding);
            if let Some(inf) = bn.and_then(|bn| b.bufs.iter().find(|(x, _)| *x == bn).map(|(_, inf)| *inf)) {
                *super::PROBE_BIND.lock() = Some((v.base, (v.stride.max(16) as u64 * v.num_records.max(1) as u64).min(4096), inf.buffer, crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1));
            }
        }
        use crate::gpu::hal::AsRaw;
        let places: Vec<String> = b.placements.iter().map(|(pl, n, w)| format!("{pl:?}/{n}{}", if *w { "w" } else { "" })).collect();
        let bound: Vec<String> = b.bufs.iter().map(|(bn, inf)| format!("b{bn}={:x}+{:#x}/{:#x}", inf.buffer.as_raw(), inf.offset, inf.range)).collect();
        crate::info!(
            "trace rec {:#x} flip {}: idx {} count {} inst {} first {} user {:x?} {} places [{}] bound [{}]",
            p.addr,
            crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1,
            a.index.map_or("-".into(), |(ib, sz)| format!("{ib:#x}/{sz}")),
            a.count,
            a.instances,
            a.first_instance,
            p.user,
            bufs.join(" | "),
            places.join(" "),
            bound.join(" ")
        );
        return;
    }
    use crate::gpu::hal::AsRaw;
    let res: Vec<String> = p.found.resources.iter().enumerate().filter_map(|(i, r)| match r {
        Resolved::Image(t) => Some(format!("{i}:{:#x} t{} {}x{}x{} f{}", t.base, t.ty, t.width, t.height, t.depth, t.format)),
        _ => None,
    }).collect();
    // Buffer resources: their guest bytes now (first 12 words) and the bound buffer/offset.
    let bufs: Vec<String> = p.found.resources.iter().enumerate().filter_map(|(i, r)| match r {
        Resolved::Buffer(v) => {
            let words: Vec<String> = (0..12u64).map(|k| v.base + 4 * k).map(|a| if super::super::cp::guest_readable(a, 4) { format!("{:08x}", unsafe { std::ptr::read_volatile(::platform::guestspace::host(a as u64) as *const u32) }) } else { "-".into() }).collect();
            let bn = p.tr.out.bindings.iter().find(|bd| matches!(bd.kind, BindingKind::Buffer(j) if j == i)).map(|bd| bd.binding);
            let info = bn.and_then(|bn| b.bufs.iter().find(|(x, _)| *x == bn).map(|(_, inf)| *inf));
            Some(format!("{i}:{:#x} [{}] bound {}", v.base, words.join(" "), info.map_or("-".into(), |inf| format!("{:x}+{:#x}", inf.buffer.as_raw(), inf.offset))))
        }
        _ => None,
    }).collect();
    if !bufs.is_empty() {
        let places: Vec<String> = b.placements.iter().map(|(pl, n, w)| format!("{pl:?}/{n}{}", if *w { "w" } else { "" })).collect();
        crate::info!("trace ps {:#x} buffers at flip {}: {} places [{}]", p.addr, crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1, bufs.join(" | "), places.join(" "));
    }
    let imgs: Vec<String> = b.imgs.iter().filter(|e| e.1 != hal::DescKind::Sampler).map(|e| format!("b{}={:x}", e.0, hal::binding_view(&e.2).as_raw())).collect();
    let images: Vec<String> = b.images.iter().map(|i| format!("{:x}", i.as_raw())).collect();
    crate::info!(
        "trace ps {:#x} at flip {}: user {:x?} base inst {:?} images [{}] views [{}] vk images [{}] memo {:?} loads {}",
        p.addr,
        crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1,
        p.user,
        p.tr.spec.base_instance_sgpr,
        res.join(", "),
        imgs.join(" "),
        images.join(" "),
        note.map(|n| n.1),
        super::super::shaders::describe_loads(p).join(" | ")
    );
}

/// Whether a draw uses its depth target's stencil: tests or writes it (DB_DEPTH_CONTROL
/// .STENCIL_ENABLE, bit 0) or clears it (DB_RENDER_CONTROL.STENCIL_CLEAR_ENABLE, bit 1). Only
/// such a draw takes a stencil feed that is due; others leave it due.
pub(crate) fn uses_stencil(dctl: u32, db_render: u32) -> bool {
    dctl & 1 != 0 || db_render & 2 != 0
}

/// DS_ZTEST_ALWAYS_PS=<hex>[,..] (diagnosis): draws with those pixel programs pass the depth
/// test always (do their fragments reach the depth test at all?); Some(true) with
/// DS_ZTEST_ALWAYS_WRITE=1: they also write depth (what depth do they make?).
fn ztest_always(ps: u64) -> Option<bool> {
    static PS: std::sync::OnceLock<(Vec<u64>, bool)> = std::sync::OnceLock::new();
    let (l, w) = PS.get_or_init(|| {
        let l = std::env::var("DS_ZTEST_ALWAYS_PS").map(|v| v.split(',').filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default();
        (l, std::env::var("DS_ZTEST_ALWAYS_WRITE").ok().as_deref() == Some("1"))
    });
    (!l.is_empty() && l.contains(&ps)).then_some(*w)
}

fn equal_bias() -> Option<f32> {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        if let Ok(v) = std::env::var("DS_DEPTH_EQUAL_BIAS") {
            set_equal_bias(if v == "always" { Some(f32::INFINITY) } else { v.parse().ok() });
        }
    });
    Some(f32::from_bits(EQUAL_BIAS.load(Ordering::Relaxed))).filter(|v| !v.is_nan())
}

/// Resolve passes done (`Exec::resolve_msaa`).
pub(crate) static MSAA_RESOLVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Resolves of multisampled targets (`tune msaa_real`): done, and left (another format or a
/// multisampled destination).
pub(crate) static MS_RESOLVES: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// Multisampled draws rendered with their samples (`tune msaa_real`), and those rendered
/// single-sampled because a bound target's format takes no such count on this device.
/// (Third: draws whose AA count is not their targets' own, rendered at their targets' one sample.)
pub(crate) static MS_DRAWS: [std::sync::atomic::AtomicU64; 3] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The samples the draw's targets have and it rasterizes (PA_SC_AA_CONFIG.MSAA_NUM_SAMPLES):
/// 1 without `tune msaa_real`, and 1 when a bound colour target's or the depth surface's
/// format takes no such count (the attachments of one draw must agree: all single-sampled).
pub(crate) fn draw_samples(cp: &Cp) -> u8 {
    draw_samples_why(cp).0
}

/// The registers `draw_samples` reads: AA_CONFIG, CB_TARGET_MASK, CB_SHADER_MASK, DB_Z_INFO,
/// DB_STENCIL_INFO, then each colour slot's INFO and ATTRIB.
fn samples_regs(ctx: &impl Fn(u32) -> u32) -> [u32; 21] {
    let mut k = [0u32; 21];
    k[0] = ctx(0x28BE0);
    (k[1], k[2], k[3], k[4]) = (ctx(0x28238), ctx(0x2823C), ctx(0x28040), ctx(0x28044));
    for i in 0..8u32 {
        k[5 + 2 * i as usize] = ctx(0x28C60 + 0x3C * i + 0x10);
        k[6 + 2 * i as usize] = ctx(0x28C60 + 0x3C * i + 0x14);
    }
    k
}

thread_local! {
    /// The last `draw_samples_why` answer and the registers it was worked out from: a draw asks
    /// up to ten times (each colour slot, depth, `ms_fill`), each check of a format behind
    /// `hal::vulkan::takes_samples`'s lock; worked out once while its registers stay.
    static SAMPLES_MEMO: std::cell::Cell<Option<([u32; 21], (u8, u8))>> = const { std::cell::Cell::new(None) };
}

/// `draw_samples` and why it is 1 for a draw that asks for more: 0 it is not (or asks for 1),
/// 1 a target's format takes no such count (`MS_DRAWS[1]`), 2 the targets' own counts differ from
/// the draw's (`MS_DRAWS[2]`). (Counted by `ms_fill`, once a draw.)
fn draw_samples_why(cp: &Cp) -> (u8, u8) {
    samples_from(&|r| ctx_reg(cp, r))
}

fn samples_from(ctx: &impl Fn(u32) -> u32) -> (u8, u8) {
    let aa = ctx(0x28BE0) & 7;
    if aa == 0 || !images::ms_real() {
        return (1, 0);
    }
    // (Other backends keep every target single-sampled.)
    if !cfg!(gpu_vulkan) {
        return (1, 0);
    }
    let regs = samples_regs(ctx);
    if let Some((k, v)) = SAMPLES_MEMO.with(|m| m.get()) {
        if k == regs {
            return v;
        }
    }
    let v = draw_samples_worked(ctx, aa);
    SAMPLES_MEMO.with(|m| m.set(Some((regs, v))));
    v
}

fn draw_samples_worked(ctx: &impl Fn(u32) -> u32, aa: u32) -> (u8, u8) {
    let n = 1u8 << aa.min(3);
    // The bound targets' own counts (colour slots enabled in CB_TARGET_MASK & CB_SHADER_MASK with a
    // format: CB_COLORn_ATTRIB.NUM_SAMPLES; the depth surface: DB_Z_INFO.NUM_SAMPLES) must all be
    // the draw's: Vulkan takes no pipeline of 4 samples over a 1-sample attachment, where the
    // hardware draws a 4-sample AA_CONFIG into a 1x target (its NUM_SAMPLES rules there).
    if !attachments_have(ctx, aa.min(3)) {
        return (1, 2);
    }
    #[cfg(gpu_vulkan)]
    {
        let takes = |f: hal::Format| hal::vulkan::takes_samples(f, n, false);
        for i in 0..8u32 {
            let info = ctx(0x28C60 + 0x3C * i + 0x10);
            let fmt = (info >> 2) & 0x1F;
            if fmt == 0 {
                continue;
            }
            if let Some(f) = images::cb_format(fmt, (info >> 8) & 7, (info >> 11) & 3) {
                if !takes(f) {
                    return (1, 1);
                }
            }
        }
        let (zinfo, sinfo) = (ctx(0x28040), ctx(0x28044));
        let depth = match (zinfo & 3, sinfo & 1) {
            (0, 0) => None,
            (1, 0) => Some(hal::Format::D16_UNORM),
            (3, 0) => Some(hal::Format::D32_SFLOAT),
            (_, 1) => Some(hal::Format::D32_SFLOAT_S8_UINT),
            _ => None,
        };
        if depth.is_some_and(|f| !takes(f)) {
            return (1, 1);
        }
    }
    (n, 0)
}

/// Whether every target the draw binds has `log2` samples by its own register (colour slots
/// enabled in CB_TARGET_MASK & CB_SHADER_MASK with a format; the depth surface when it has one).
fn attachments_have(ctx: &impl Fn(u32) -> u32, log2: u32) -> bool {
    let mask = ctx(0x28238) & ctx(0x2823C);
    for i in 0..8u32 {
        if (mask >> (4 * i)) & 0xF == 0 || (ctx(0x28C60 + 0x3C * i + 0x10) >> 2) & 0x1F == 0 {
            continue;
        }
        if (ctx(0x28C60 + 0x3C * i + 0x14) >> 12) & 7 != log2 {
            return false;
        }
    }
    let (zinfo, sinfo) = (ctx(0x28040), ctx(0x28044));
    !(zinfo & 3 != 0 || sinfo & 1 != 0) || (zinfo >> 2) & 3 == log2
}

/// A surface's samples from its own log2 count: kept when the draw renders that many
/// (`draw_samples`), else 1.
fn surface_samples(cp: &Cp, log2: u32) -> u8 {
    if log2 == 0 {
        return 1;
    }
    let n = 1u8 << log2.min(3);
    if draw_samples(cp) == n {
        note_sample_locs(cp, n);
        n
    } else {
        1
    }
}

/// The sample positions a multisampled draw sets (PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0: four
/// samples of 4-bit signed x, y in 1/16 pixel), logged once for each set seen. (The host
/// rasterizes in the device's standard positions.)
fn note_sample_locs(cp: &Cp, n: u8) {
    static SEEN: std::sync::Mutex<Vec<(u8, u32)>> = std::sync::Mutex::new(Vec::new());
    let w = ctx_reg(cp, 0x28BF8);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.contains(&(n, w)) || seen.len() >= 16 {
        return;
    }
    seen.push((n, w));
    let s4 = |v: u32| ((v & 0xF) as i32 ^ 8) - 8;
    let pos: Vec<(i32, i32)> = (0..n.min(4) as u32).map(|i| (s4(w >> (8 * i)), s4(w >> (8 * i + 4)))).collect();
    let mut xs: Vec<i32> = pos.iter().map(|p| p.0).collect();
    let mut ys: Vec<i32> = pos.iter().map(|p| p.1).collect();
    xs.sort();
    xs.dedup();
    ys.sort();
    ys.dedup();
    let grid = n == 4 && xs.len() == 2 && ys.len() == 2 && pos.iter().collect::<std::collections::HashSet<_>>().len() == 4;
    crate::info!("msaa_real: {n} samples at {pos:?} (1/16 pixel, PA_SC_AA_SAMPLE_LOCS {w:#010x}){}", if grid { ": a regular 2x2 grid" } else { "" });
}

/// Color target n from CB_COLORn_* (None: no target bound).
pub(crate) fn color_surface(cp: &Cp, n: u32) -> Result<Option<Surface>, String> {
    let r = |o: u32| ctx_reg(cp, 0x28C60 + 0x3C * n + o);
    let info = r(0x10);
    let fmt = (info >> 2) & 0x1F;
    if fmt == 0 {
        return Ok(None);
    }
    let format = images::cb_format(fmt, (info >> 8) & 7, (info >> 11) & 3).ok_or_else(|| format!("color target format {fmt} number type {} swap {} unsupported", (info >> 8) & 7, (info >> 11) & 3))?;
    let base = ((r(0) as u64) << 8) | ((ctx_reg(cp, 0x28E40 + 4 * n) as u64 & 0xFF) << 40);
    let a2 = ctx_reg(cp, 0x28EC0 + 4 * n);
    let a3 = ctx_reg(cp, 0x28EE0 + 4 * n);
    let view = r(0xC);
    // DCC (INFO.DCC_ENABLE): fast clears write only its metadata. Without DCC, FAST_CLEAR
    // (INFO bit 13) keeps the clear in CMASK (CB_COLORn_CMASK): its tiles at 0 read as the
    // clear colour, and titles read it themselves (Unreal's final copy of STAR WARS Galactic
    // Racer writes only the 4x4 quads CMASK marks drawn).
    let cmask_at = ((r(0x1C) as u64) << 8) | ((ctx_reg(cp, 0x28E60 + 4 * n) as u64 & 0xFF) << 40);
    let (meta, cmask) = if info & (1 << 28) != 0 {
        (((r(0x34) as u64) << 8) | ((ctx_reg(cp, 0x28EA0 + 4 * n) as u64 & 0xFF) << 40), false)
    } else if info & (1 << 13) != 0 && cmask_at != 0 {
        (cmask_at, true)
    } else {
        (0, false)
    };
    Ok(Some(Surface {
        base,
        format,
        width: ((a2 >> 14) & 0x3FFF) + 1,
        height: (a2 & 0x3FFF) + 1,
        layers: (a3 & 0x1FFF) + 1,
        levels: (a2 >> 28) + 1,
        ty3d: (a3 >> 24) & 3 == 2,
        mip: (view >> 26) & 0xF,
        slice: view & 0x1FFF,
        stencil_base: 0,
        planes: [None; 2],
        meta,
        meta_extent: None, // Until the guest DCC topology has been qualified.
        cmask,
        clear: [r(0x2C), r(0x30)],
        // CB_COLORn_ATTRIB.NUM_SAMPLES [14:12] (a resolve's target has 1 where the draw has 4).
        samples: surface_samples(cp, r(0x14) >> 12 & 7),
    }))
}

/// Metadata-only targets first bound, resolutions requested, and fills whose value is unknown.
pub(super) static ELIMINATES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A draw's pass for the pass census (`exec::pass_note`): its depth target's base (0: none)
/// and, packed, the depth target's size (bits 0-27), the first bound colour slot's size (bits
/// 28-55) and the colour slots bound (from bit 56; a slot counts by its format, as
/// `color_surface` reads it).
pub(crate) fn pass_key(cp: &Cp) -> (u64, u64) {
    let (depth, d) = depth_surface(cp).map_or((0, 0), |s| (s.base, (s.width as u64) << 14 | s.height as u64));
    let (mut n, mut c0) = (0u64, 0u64);
    for i in 0..MAX_RT as u32 {
        if (ctx_reg(cp, 0x28C60 + 0x3C * i + 0x10) >> 2) & 0x1F != 0 {
            if n == 0 {
                let a2 = ctx_reg(cp, 0x28EC0 + 4 * i);
                c0 = (((a2 >> 14) & 0x3FFF) as u64 + 1) << 14 | ((a2 & 0x3FFF) as u64 + 1);
            }
            n += 1;
        }
    }
    (depth, d | c0 << 28 | n << 56)
}

/// Depth/stencil surface from DB_* (None: none bound).
pub(crate) fn depth_surface(cp: &Cp) -> Option<Surface> {
    let zinfo = ctx_reg(cp, 0x28040);
    let sinfo = ctx_reg(cp, 0x28044);
    let format = match (zinfo & 3, sinfo & 1) {
        (0, 0) => return None,
        (1, 0) => hal::Format::D16_UNORM,
        (3, 0) => hal::Format::D32_SFLOAT,
        (_, 1) => hal::Format::D32_SFLOAT_S8_UINT,
        _ => return None,
    };
    // DB_STENCIL_READ_BASE: the stencil plane lives at its own address.
    let stencil_base = ((ctx_reg(cp, 0x2804C) as u64) << 8) | ((ctx_reg(cp, 0x2806C) as u64 & 0xFF) << 40);
    let base = if zinfo & 3 != 0 { ((ctx_reg(cp, 0x28048) as u64) << 8) | ((ctx_reg(cp, 0x28068) as u64 & 0xFF) << 40) } else { stencil_base };
    if format == hal::Format::D32_SFLOAT_S8_UINT && zinfo & 3 != 0 {
        images::note_depth16(base, zinfo & 3 == 1);
    }
    let size = ctx_reg(cp, 0x2801C);
    let view = ctx_reg(cp, 0x28008);
    let slice = (view & 0x7FF) | (((view >> 11) & 3) << 11);
    let slice_max = ((view >> 13) & 0x7FF) | (((view >> 30) & 3) << 11);
    Some(Surface {
        base,
        format,
        width: (size & 0x3FFF) + 1,
        height: ((size >> 16) & 0x3FFF) + 1,
        layers: slice_max.max(slice) + 1,
        levels: ((zinfo >> 16) & 0xF) + 1,
        ty3d: false,
        mip: (view >> 26) & 0xF,
        slice,
        stencil_base: if sinfo & 1 != 0 { stencil_base } else { 0 },
        // Z_INFO and STENCIL_INFO SW_MODE [8:4]; Z_INFO FORMAT 1 is 16-bit depth.
        planes: [
            (zinfo & 3 != 0).then_some(PlaneTiling { sw: zinfo >> 4 & 0x1F, elem_log2: if zinfo & 3 == 1 { 1 } else { 2 } }),
            (sinfo & 1 != 0).then_some(PlaneTiling { sw: sinfo >> 4 & 0x1F, elem_log2: 0 }),
        ],
        // HTILE (Z_INFO.TILE_SURFACE_ENABLE); DB_DEPTH_CLEAR, DB_STENCIL_CLEAR (its [7:0]) with
        // STENCIL_INFO.TILE_STENCIL_DISABLE in bit 31: the HTILE layout (`images::htile_clears`).
        meta: if zinfo & (1 << 29) != 0 { ((ctx_reg(cp, 0x28014) as u64) << 8) | ((ctx_reg(cp, 0x28078) as u64 & 0xFF) << 40) } else { 0 },
        meta_extent: None,
        cmask: false,
        // (No stencil plane: its clears leave stencil alone, which its image may have,
        // `Images::depth_to_join`.)
        clear: [ctx_reg(cp, 0x2802C), (ctx_reg(cp, 0x28028) & 0xFF) | (sinfo >> 29 & 1 | !sinfo & 1) << 31],
        // DB_Z_INFO.NUM_SAMPLES [3:2].
        samples: surface_samples(cp, zinfo >> 2 & 3),
    })
}

/// A depth pass that moves its surface: DB_RENDER_CONTROL decompresses depth or stencil
/// (STENCIL_COMPRESS_DISABLE, DEPTH_COMPRESS_DISABLE: bits 5, 6) with no depth or stencil test,
/// clear or write, and DB_Z_WRITE_BASE is not DB_Z_READ_BASE. The hardware reads the tiles the
/// draw covers at the one address and writes them, expanded, at the other: a copy of the depth,
/// which the title samples there. (surface read, surface written; None: no such pass.) The
/// copy's stencil plane is its own only when its write address differs as well, and the HTILE
/// stays the first surface's: the expanded copy has none.
///
/// Street Fighter 6 draws to one surface and hands the other to its lighting, fog and effects.
pub(crate) fn depth_copy_surfaces(cp: &Cp) -> Option<(Surface, Surface)> {
    let (render, dctl) = (ctx_reg(cp, 0x28000), ctx_reg(cp, 0x28800));
    if render & (3 << 5) == 0 || render & 3 != 0 || dctl & 7 != 0 || ctx_reg(cp, 0x28040) & 3 == 0 {
        return None;
    }
    let at = |lo: u32, hi: u32| ((ctx_reg(cp, lo) as u64) << 8) | ((ctx_reg(cp, hi) as u64 & 0xFF) << 40);
    let src = depth_surface(cp)?;
    let base = at(0x28050, 0x28070);
    if base == 0 || base == src.base {
        return None;
    }
    let stencil = at(0x28054, 0x28074);
    let own_stencil = src.stencil_base != 0 && stencil != 0 && stencil != src.stencil_base;
    let dst = Surface { base, stencil_base: if own_stencil { stencil } else { 0 }, planes: [src.planes[0], src.planes[1].filter(|_| own_stencil)], meta: 0, ..src };
    Some((src, dst))
}

/// Intersection of the enabled scissors (screen, window, generic, viewport 0),
/// clipped to the render area. Empty (unprogrammed) scissors are ignored.
fn scissor(cp: &Cp, area: (u32, u32)) -> (i32, i32, i32, i32) {
    scissor_of(&|r| ctx_reg(cp, r), area)
}

/// PA_SC_WINDOW_OFFSET: (x, y), signed 16-bit each.
fn window_offset(ctx: &dyn Fn(u32) -> u32) -> (i32, i32) {
    let w = ctx(0x28200);
    (w as u16 as i16 as i32, (w >> 16) as u16 as i16 as i32)
}

/// `scissor` from a context register reader. The window, generic and viewport scissors are in
/// window coordinates: PA_SC_WINDOW_OFFSET moves them unless their TL register's
/// WINDOW_OFFSET_DISABLE (bit 31) is set; the screen scissor is not moved.
fn scissor_of(ctx: &dyn Fn(u32) -> u32, area: (u32, u32)) -> (i32, i32, i32, i32) {
    let mut s = (0i32, 0i32, area.0 as i32, area.1 as i32);
    let vport = ctx(0x28A48) & 2 != 0;
    let (wx, wy) = window_offset(ctx);
    for (tl, br, bits) in [(0x28030, 0x28034, 0xFFFF), (0x28204, 0x28208, 0x7FFF), (0x28240, 0x28244, 0x7FFF), (0x28250, 0x28254, 0x7FFF)] {
        if tl == 0x28250 && !vport {
            continue;
        }
        let (a, b) = (ctx(tl), ctx(br));
        let (mut x0, mut y0, mut x1, mut y1) = ((a & bits) as i32, ((a >> 16) & bits) as i32, (b & bits) as i32, ((b >> 16) & bits) as i32);
        if x1 > x0 && y1 > y0 {
            if tl != 0x28030 && a & (1 << 31) == 0 {
                (x0, y0, x1, y1) = (x0 + wx, y0 + wy, x1 + wx, y1 + wy);
            }
            s = (s.0.max(x0), s.1.max(y0), s.2.min(x1), s.3.min(y1));
        }
    }
    s
}

/// Whether the host clamps depth instead of clipping it: PA_CL_CLIP_CNTL's ZCLIP_NEAR_DISABLE
/// and ZCLIP_FAR_DISABLE (bits 26, 27), and CLIP_DISABLE (bit 16: no clipping at all; the host
/// still clips X and Y to the viewport, which covers the target, and the scissor bounds both).
pub(crate) fn depth_clamp_of(clip: u32) -> bool {
    clip & (3 << 26 | 1 << 16) != 0
}

/// `GfxKey::depth_clamp`: primitives are not clipped at the near and far planes (fragment
/// depth clamped instead, `depth_clamp_of`).
pub(crate) const DEPTH_NO_CLIP: u8 = 1;
/// `GfxKey::depth_clamp`: primitives are clipped and fragment depth is also clamped to the
/// viewport's depth range before the depth test.
pub(crate) const DEPTH_RANGE_CLAMP: u8 = 2;

/// The host's depth clipping and clamping (`GfxKey::depth_clamp`) for PA_CL_CLIP_CNTL `clip`
/// and DB_RENDER_OVERRIDE `over`, on a host that can clamp without turning clipping off
/// (`viewport_clamp`, `hal::Caps::viewport_clamp`). The console's depth block clamps every
/// fragment's depth to the viewport's range (PA_SC_VPORT_ZMIN/ZMAX) unless
/// DISABLE_VIEWPORT_CLAMP (bit 16) is set, whether or not primitives were clipped; a Vulkan
/// pipeline clamps only with depth clamp on. Without the clamp, a surface drawn at the far
/// plane (z == w, as sky domes are) can land a rounding step past 1.0 and fail a LEQUAL test
/// against a depth cleared to 1.0, where the console clamps it to 1.0 and passes.
pub(crate) fn depth_mode_of(clip: u32, over: u32, viewport_clamp: bool) -> u8 {
    if depth_clamp_of(clip) {
        DEPTH_NO_CLIP
    } else if viewport_clamp && over & (1 << 16) == 0 {
        DEPTH_RANGE_CLAMP
    } else {
        0
    }
}

/// Per-sample pixel programs (`ms_fill` bit 7) in multisampled draws, counted.
pub(crate) static MS_SAMPLE_RATE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Draws with a colour target whose CB_COLORn_ATTRIB NUM_FRAGMENTS (bits 15-16, the samples it
/// stores) differs from its NUM_SAMPLES (bits 12-14, the coverage samples: EQAA).
pub(crate) static MS_EQAA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts an EQAA draw (`MS_EQAA`) and logs the first. (Our multisampled images hold NUM_SAMPLES
/// samples; the console stores NUM_FRAGMENTS of them.)
fn note_eqaa(cp: &Cp) {
    let mask = ctx_reg(cp, 0x28238) & ctx_reg(cp, 0x2823C);
    for i in 0..8u32 {
        if (mask >> (4 * i)) & 0xF == 0 || (ctx_reg(cp, 0x28C60 + 0x3C * i + 0x10) >> 2) & 0x1F == 0 {
            continue;
        }
        let a = ctx_reg(cp, 0x28C60 + 0x3C * i + 0x14);
        let (samples, frags) = ((a >> 12) & 7, (a >> 15) & 3);
        if samples != frags {
            if MS_EQAA.fetch_add(1, Ordering::Relaxed) == 0 {
                crate::info!("msaa_real: first EQAA draw: colour slot {i} has 2^{samples} samples, 2^{frags} stored fragments (ATTRIB {a:#x})");
            }
            return;
        }
    }
}

/// Multisampled draws whose pixel program interpolates at the sample in a draw that does not
/// iterate its samples (run once a pixel).
pub(crate) static MS_SAMPLE_NO_ITER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The multisampling part of a pipeline key's `fill` byte (`tune msaa_real`): bits 4-5 log2 of
/// the draw's samples (`draw_samples`), bit 7 set when the draw iterates its samples
/// (`shaders::iterates_samples`: PA_SC_MODE_CNTL_1 PS_ITER_SAMPLE with DB_EQAA PS_ITER_SAMPLES) and
/// its pixel program interpolates at the sample (SPI_PS_INPUT_ENA PERSP_SAMPLE or
/// LINEAR_SAMPLE): it then runs once a sample, as on the console. Without iteration the console
/// runs it once a pixel; such draws are counted (`MS_SAMPLE_NO_ITER`). (A program that reads the
/// sample, ANCILLARY, in an iterating draw runs once a sample through `SampleId` itself.)
pub(crate) fn ms_fill(cp: &Cp, ps: bool) -> u8 {
    let (n, why) = draw_samples_why(cp);
    if why != 0 {
        MS_DRAWS[why as usize].fetch_add(1, Ordering::Relaxed);
    }
    if ctx_reg(cp, 0x28BE0) & 7 != 0 && images::ms_real() {
        note_eqaa(cp);
    }
    if n <= 1 {
        return 0;
    }
    let at_sample = ps && ctx_reg(cp, 0x286CC) & 0x11 != 0;
    let iterates = crate::gpu::shaders::iterates_samples(ctx_reg(cp, 0x28A4C), ctx_reg(cp, 0x28804));
    let per_sample = at_sample && iterates;
    if per_sample {
        MS_SAMPLE_RATE.fetch_add(1, Ordering::Relaxed);
    } else if at_sample {
        MS_SAMPLE_NO_ITER.fetch_add(1, Ordering::Relaxed);
    }
    let k = MS_DRAWS[0].fetch_add(1, Ordering::Relaxed) + 1;
    if k.is_power_of_two() {
        let r = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
        #[cfg(gpu_vulkan)]
        let copies = r(&hal::vulkan::MS_COPIES_SKIPPED);
        #[cfg(not(gpu_vulkan))]
        let copies = 0;
        #[cfg(gpu_vulkan)]
        let by_surface = hal::vulkan::ms_refused_line(8);
        #[cfg(not(gpu_vulkan))]
        let by_surface = String::new();
        crate::info!(
            "msaa_real: {k} multisampled draws ({} of them shaded once a sample, {} at the sample but once a pixel: no iteration), EQAA draws {}, ANCILLARY programs once a pixel {} / once a sample {}, {} left single-sampled (a format without the count), {} calls single-sampled for 1x targets; images made {} ({} without storage); copies left {}; resolves {} done, {} left; not written back {}; table entries of other samples {}, kept out of the heap {}{}",
            r(&MS_SAMPLE_RATE), r(&MS_SAMPLE_NO_ITER), r(&MS_EQAA), r(&crate::gpu::shaders::PS_ANCILLARY_ITER[0]), r(&crate::gpu::shaders::PS_ANCILLARY_ITER[1]), r(&MS_DRAWS[1]), r(&MS_DRAWS[2]), r(&images::MS_IMAGES_MADE), r(&images::MS_NO_STORAGE),
            copies, r(&MS_RESOLVES[0]), r(&MS_RESOLVES[1]), r(&images::MS_NOT_WRITTEN_BACK), r(&images::MS_TABLE_MISMATCH), r(&images::MS_HEAP_LEFT),
            if by_surface.is_empty() { String::new() } else { format!("; copies left by surface: {by_surface}") }
        );
    }
    ms_fill_bits(n, per_sample)
}

fn ms_fill_bits(samples: u8, per_sample: bool) -> u8 {
    if samples <= 1 { return 0; }
    (samples.trailing_zeros() as u8) << 4 | (per_sample as u8) << 7
}

/// The host polygon fill mode (`hal::GfxBuild::fill`: 0 fill, 1 lines, 2 points) of
/// PA_SU_SC_MODE_CNTL `mode`: with POLY_MODE (bits 3-4) set, triangles are drawn as the
/// POLYMODE_FRONT_PTYPE (bits 5-7) or POLYMODE_BACK_PTYPE (bits 8-10) primitive (0 points,
/// 1 lines, 2 triangles). The host has one mode for both faces: the front's, or the back's when
/// front faces are culled.
pub(crate) fn fill_of(mode: u32) -> u8 {
    if (mode >> 3) & 3 == 0 {
        return 0;
    }
    let ptype = if mode & 1 != 0 { (mode >> 8) & 7 } else { (mode >> 5) & 7 };
    match ptype {
        0 => 2,
        1 => 1,
        _ => 0,
    }
}

/// The vertex stage's position transform (`rdna::translate::Spec::pos_xform`) for PA_CL_VTE_CNTL
/// `vte`, PA_CL_CLIP_CNTL `clip` and PA_CL_VPORT_XSCALE `xscale` (bits): what
/// `window_transform`'s host viewport needs of it.
pub(crate) fn pos_xform(vte: u32, clip: u32, xscale: u32) -> u32 {
    use rdna::translate::{POS_GL_Z, POS_NEG_X, POS_SCREEN, POS_XY_RAW, POS_Z_RAW};
    let mut x = 0;
    // DX_CLIP_SPACE_DEF (bit 19) clear: z clips at -w..w.
    if clip & (1 << 19) == 0 {
        x |= POS_GL_Z;
    }
    if vte & 0xF == 0 {
        x |= POS_SCREEN;
        if vte & (1 << 8) != 0 {
            x |= POS_XY_RAW;
        }
    } else if vte & 0xF == 0xF && f32::from_bits(xscale) < 0.0 {
        x |= POS_NEG_X;
    }
    if vte & (1 << 9) != 0 {
        x |= POS_Z_RAW;
    }
    x
}

/// The host viewport of the console's window transform (PA_CL_VTE_CNTL, the PA_CL_VPORT_*
/// scale and offset of viewport 0, PA_SU_SC_MODE_CNTL's VTX_WINDOW_OFFSET_ENABLE with
/// PA_SC_WINDOW_OFFSET, PA_CL_CLIP_CNTL's clip space), with the vertex stage's `pos_xform`, and
/// what it could only approximate. Screen x = x_scale * x/w + x_offset (each from its register
/// when enabled, else 1 and 0), likewise y; depth = z_scale * z/w + z_offset, z/w in 0..1, or in
/// -1..1 with DX_CLIP_SPACE_DEF clear (the stage moves it to 0..1, so the range is
/// offset - scale .. offset + scale). Depth ranges are clamped to the host's 0..1.
pub(crate) fn window_transform(ctx: &dyn Fn(u32) -> u32, area: (u32, u32)) -> (hal::Viewport, Option<String>) {
    let vte = ctx(0x28818);
    let clip = ctx(0x28810);
    let (xs, xo, ys, yo, zs, zo) = (f32r(ctx(0x2843C)), f32r(ctx(0x28440)), f32r(ctx(0x28444)), f32r(ctx(0x28448)), f32r(ctx(0x2844C)), f32r(ctx(0x28450)));
    let gl = clip & (1 << 19) == 0;
    let mut approx = None;
    let (wx, wy) = if ctx(0x28814) & (1 << 16) != 0 { window_offset(ctx) } else { (0, 0) };
    let (x, y, width, height) = match vte & 0xF {
        0xF if xs != 0.0 && ys != 0.0 => (xo - xs.abs() + wx as f32, yo - ys + wy as f32, 2.0 * xs.abs(), 2.0 * ys),
        0 => (wx as f32, wy as f32, rdna::translate::SCREEN_EXTENT, rdna::translate::SCREEN_EXTENT),
        _ => {
            approx = Some(format!("PA_CL_VTE_CNTL {vte:#x} (X/Y scale and offset partly enabled, or a zero scale) approximated by the render area"));
            (0.0, 0.0, area.0 as f32, area.1 as f32)
        }
    };
    let (z0, z1) = match vte & 0x30 {
        0x30 if gl => (zo - zs, zo + zs),
        0x30 => (zo, zo + zs),
        0 if gl => (-1.0, 1.0),
        0 => (0.0, 1.0),
        _ => {
            approx.get_or_insert_with(|| format!("PA_CL_VTE_CNTL {vte:#x} (Z scale or offset alone) approximated by 0..1"));
            (0.0, 1.0)
        }
    };
    (hal::Viewport { x, y, width, height, min_depth: z0.clamp(0.0, 1.0), max_depth: z1.clamp(0.0, 1.0) }, approx)
}

/// Where in the pixel (from its centre, in pixels, y down) the first sample of a draw lies that runs
/// its pixel program once a sample and interpolates there (PA_SC_MODE_CNTL_0 MSAA_ENABLE,
/// PA_SC_AA_CONFIG, `shaders::iterates_samples`, SPI_PS_INPUT_ENA PERSP_SAMPLE or LINEAR_SAMPLE):
/// PA_SC_AA_SAMPLE_LOCS_PIXEL_X0Y0_0, 4-bit signed x and y in 1/16 pixel. (0, 0) for other draws.
///
/// Rendered single-sampled, the one sample kept stands for sample 0, so the draw's window moves by
/// this the other way and the pixel's centre sees what that sample sees. At the centre itself a
/// half-size copy of the scene reads on the edge between two of the scene's pixels, and rounding
/// takes one or the other: lines across the picture (Black Flag's see-through layer).
///
/// A draw whose depth test can fail stays at the centre (DB_DEPTH_CONTROL Z_ENABLE with a ZFUNC other
/// than ALWAYS): the depth it is tested against was laid down there, by draws that run once a pixel.
/// Moved, it has the depth of another place on its surface and an EQUAL test fails nearly everywhere:
/// nothing is written (Call of Duty: Modern Warfare 4's people, floors and ceilings, black or
/// smeared with what stood there before). `tested`: move those too, as before 2027-01-01.
fn first_sample_at(ctx: &dyn Fn(u32) -> u32, tested: bool) -> (f32, f32) {
    let depth = ctx(0x28800);
    if !tested && depth & 2 != 0 && depth >> 4 & 7 != 7 {
        return (0.0, 0.0);
    }
    if ctx(0x28BE0) & 7 == 0 || ctx(0x28A48) & 1 == 0 || ctx(0x286CC) & 0x11 == 0 || !shaders::iterates_samples(ctx(0x28A4C), ctx(0x28804)) {
        return (0.0, 0.0);
    }
    let w = ctx(0x28BF8);
    let s4 = |v: u32| (((v & 0xF) as i32 ^ 8) - 8) as f32 / 16.0;
    (s4(w), s4(w >> 4))
}

/// Pipeline state that is baked into a graphics pipeline.
#[derive(Hash, Clone, Copy, PartialEq, Eq)]
struct GfxKey {
    vs: u64,
    ps: u64,
    rect_gs: Option<u32>,
    colors: [i32; MAX_RT],
    blend: [u32; MAX_RT],
    masks: [u8; MAX_RT],
    depth: i32,
    topology_class: u8,
    /// `DEPTH_NO_CLIP` / `DEPTH_RANGE_CLAMP` (`depth_mode_of`).
    depth_clamp: u8,
    fill: u8,
}

thread_local! {
    /// The last graphics pipeline key this thread hashed, and its hash.
    static LAST_GFX_KEY: std::cell::Cell<Option<(GfxKey, u64)>> = const { std::cell::Cell::new(None) };
}

/// A graphics pipeline's state apart from its stages (`GfxKey` without the
/// translation keys; `gpu::precompile` keeps it with the stages' specs).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct GfxState {
    pub rect: bool,
    pub colors: [i32; MAX_RT],
    pub blend: [u32; MAX_RT],
    pub masks: [u8; MAX_RT],
    pub depth: i32,
    pub topology_class: u8,
    /// `DEPTH_NO_CLIP` / `DEPTH_RANGE_CLAMP` (`depth_mode_of`).
    pub depth_clamp: u8,
    /// Polygon fill mode (`fill_of`).
    pub fill: u8,
}

thread_local! {
    /// The key of this thread's last pipeline made ahead (`precompile_gfx_translations`).
    static AHEAD_KEY: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Runs `f`, which makes a graphics pipeline ahead, and the key it has in the store (None: it came
/// to no pipeline).
pub(crate) fn with_ahead_key<R>(f: impl FnOnce() -> R) -> (R, Option<u64>) {
    AHEAD_KEY.with(|k| k.set(None));
    let r = f();
    (r, AHEAD_KEY.with(|k| k.take()))
}

/// Whether the store holds the graphics pipeline of key `hkey`.
pub(crate) fn gfx_key_prepared(hkey: u64) -> bool {
    crate::gpu::pcache::stored_for_precompile('g', hkey)
}

/// Creates the graphics pipeline of translations made ahead from shader
/// objects (`gpu::precompile`) with `state`, under the key its draws look
/// up: Some(true) when created here, Some(false) when it existed or was in
/// flight, None when creating it failed. `alive`: set when the pipeline is kept for its draws
/// (else made into the store only).
pub(crate) fn precompile_gfx_translations(vs: StageTr, ps: Option<StageTr>, state: &GfxState, keep_ok: bool, alive: &std::cell::Cell<bool>) -> Option<bool> {
    let key = GfxKey {
        vs: vs.0.key,
        ps: ps.map_or(0, |p| p.0.key),
        rect_gs: state.rect.then(|| rect_gs_mask(vs.0.out.param_mask, ps.map_or(0, |p| p.0.out.in_mask))),
        colors: state.colors,
        blend: state.blend,
        masks: state.masks,
        depth: state.depth,
        topology_class: state.topology_class,
        depth_clamp: state.depth_clamp,
        fill: state.fill,
    };
    let bindings: u32 = super::descriptor_bindings(&vs.0.out).chain(ps.iter().flat_map(|p| super::descriptor_bindings(&p.0.out))).map(|b| b.count).sum();
    let push_mode = super::super::tune::push_desc() && bindings <= hal::caps().max_push_bindings;
    let hkey = super::push_key(hash_gfx_key(&key), push_mode);
    AHEAD_KEY.with(|k| k.set(Some(hkey)));
    if !crate::gpu::pcache::checking_binaries() && gfx_known(hkey) {
        alive.set(true);
        return Some(false);
    }
    // (One whose compile crashed this driver in an earlier session is left to the draws that
    // need it: `pcache::crashed_skip`.)
    if crate::gpu::pcache::crashed_skip('g', hkey) {
        return None;
    }
    // (Kept alive only when a recent session used it; else made through the
    // store and let go when the store lacks it: `precompile_or_warm`.)
    if !(keep_ok && super::super::pipeuse::recent(hkey)) {
        if crate::gpu::pcache::stored_for_precompile('g', hkey) {
            super::PRECOMPILE_LIVE[5].fetch_add(1, Ordering::Relaxed);
            return Some(false);
        }
        super::PRECOMPILE_LIVE[4].fetch_add(1, Ordering::Relaxed);
        return match graphics_pipeline(&key, hkey, vs, ps, push_mode) {
            Ok(p) => {
                {
                    hal::destroy_pipeline(p.pipeline);
                    hal::destroy_pipeline_layout(p.layout);
                    hal::destroy_bind_layout(p.set_layout);
                }
                Some(true)
            }
            Err(_) => None,
        };
    }
    super::PRECOMPILE_LIVE[3].fetch_add(1, Ordering::Relaxed);
    alive.set(true);
    let created = std::cell::Cell::new(false);
    gfx_pipe_with(&key, hkey, vs, ps, push_mode, &created).ok().map(|_| created.get())
}

/// Exercise the same lookup as a draw, including binary instantiation rather than the
/// precompiler's cheaper "already stored" check.
#[cfg(all(test, gpu_vulkan, unix))]
pub(crate) fn replay_gfx_for_test(vs: StageTr, ps: Option<StageTr>, state: &GfxState) -> Result<(), String> {
    let key = GfxKey { vs: vs.0.key, ps: ps.map_or(0, |p| p.0.key),
        rect_gs: state.rect.then(|| rect_gs_mask(vs.0.out.param_mask, ps.map_or(0, |p| p.0.out.in_mask))),
        colors: state.colors, blend: state.blend, masks: state.masks, depth: state.depth,
        topology_class: state.topology_class, depth_clamp: state.depth_clamp, fill: state.fill };
    let bindings: u32 = super::descriptor_bindings(&vs.0.out).chain(ps.iter().flat_map(|p| super::descriptor_bindings(&p.0.out))).map(|b| b.count).sum();
    let push_mode = super::super::tune::push_desc() && bindings <= hal::caps().max_push_bindings;
    let hkey = super::push_key(hash_gfx_key(&key), push_mode);
    gfx_pipe_with(&key, hkey, vs, ps, push_mode, &std::cell::Cell::new(false)).map(|_| ())
}

/// The place among the pipelines the last sessions used (`pipeuse::ahead_rank`) of the graphics
/// pipeline of stages with the translation keys `vs` and `ps` (0: none) and `state`, in a push
/// mode whose pipeline the store holds; not for a rectangle list's (its key needs the
/// translations' masks). None: not used then, or not stored.
pub(crate) fn gfx_ahead_rank(vs: u64, ps: u64, state: &GfxState) -> Option<u32> {
    let key = GfxKey { vs, ps, rect_gs: None, colors: state.colors, blend: state.blend, masks: state.masks, depth: state.depth, topology_class: state.topology_class, depth_clamp: state.depth_clamp, fill: state.fill };
    let h = hash_gfx_key(&key);
    [true, false].into_iter().map(|m| super::push_key(h, m)).filter_map(|k| super::super::pipeuse::ahead_rank(k).filter(|_| crate::gpu::pcache::stored_cheap('g', k))).min()
}

/// The graphics pipeline of translations made and kept at a session's start
/// (`precompile::pipelines_ahead`) when one of the last sessions used it and the store holds
/// it (never a compile): Some(true) made, Some(false) there already; None: not wanted (`alive`
/// unset), or failed.
pub(crate) fn gfx_live_ahead(vs: StageTr, ps: Option<StageTr>, state: &GfxState, alive: &std::cell::Cell<bool>) -> Option<bool> {
    let key = GfxKey {
        vs: vs.0.key,
        ps: ps.map_or(0, |p| p.0.key),
        rect_gs: state.rect.then(|| rect_gs_mask(vs.0.out.param_mask, ps.map_or(0, |p| p.0.out.in_mask))),
        colors: state.colors,
        blend: state.blend,
        masks: state.masks,
        depth: state.depth,
        topology_class: state.topology_class,
        depth_clamp: state.depth_clamp,
        fill: state.fill,
    };
    let bindings: u32 = super::descriptor_bindings(&vs.0.out).chain(ps.iter().flat_map(|p| super::descriptor_bindings(&p.0.out))).map(|b| b.count).sum();
    let push_mode = super::super::tune::push_desc() && bindings <= hal::caps().max_push_bindings;
    let hkey = super::push_key(hash_gfx_key(&key), push_mode);
    if gfx_known(hkey) {
        alive.set(true);
        return Some(false);
    }
    if crate::gpu::pcache::crashed_skip('g', hkey) || super::super::pipeuse::ahead_rank(hkey).is_none() || !crate::gpu::pcache::stored_cheap('g', hkey) {
        return None;
    }
    alive.set(true);
    let created = std::cell::Cell::new(false);
    gfx_pipe_with(&key, hkey, vs, ps, push_mode, &created).ok().map(|_| created.get())
}

/// A key's hash (the persistent cache file's name, so its hasher stays).
fn hash_gfx_key(key: &GfxKey) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut h);
    h.finish()
}

/// Graphics pipelines being created, by cache hash: a thread that needs
/// one waits for it instead of compiling it again (compiles ahead of use).
pub(super) static GFX_FLIGHTS: parking_lot::Mutex<Option<HashMap<u64, std::sync::Arc<PipeFlight>>>> = parking_lot::Mutex::new(None);
/// Draws that waited for a pipeline in flight: count, nanoseconds, and
/// compiles that saved.
pub static GFX_FLIGHT_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Draws whose graphics pipeline was missing and the nanoseconds their
/// command processors spent creating it or waiting for it (first uses).
pub static GFX_FIRST_USES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn gfx_known(hkey: u64) -> bool {
    gfx_pipe(hkey).is_some() || GFX_FLIGHTS.lock().as_ref().is_some_and(|m| m.contains_key(&hkey))
}

/// `GfxRegs::prim`: the draw has a geometry stage joined with its front half
/// (`shaders::geometry_stage`).
const GEOMETRY_STAGE: u32 = 1 << 31;

/// The registers a draw's baked pipeline state is made of, as a scan of the commands ahead
/// saw them (`gfx_key_ahead`): context registers and the primitive type (a uconfig register).
/// (The October compile-ahead's, removed 2026-11-01 and revived 2026-11-19 for the draws
/// that wait for their pipeline: `gpu::compile::submit_draws`.)
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct GfxRegs {
    cb_color_control: u32,
    clip: u32,
    /// DB_RENDER_OVERRIDE.
    db_override: u32,
    su_mode: u32,
    /// SPI_SHADER_COL_FORMAT by target (`target_formats`).
    col_format: u32,
    target_mask: u32,
    zinfo: u32,
    sinfo: u32,
    /// Its depth surface has no stencil plane, but its image has (`images::stencil_beside`).
    stencil_beside: bool,
    dctl: u32,
    db_render: u32,
    sctl: u32,
    refm: u32,
    refm_bf: u32,
    cb_info: [u32; MAX_RT],
    blend: [u32; MAX_RT],
    prim: u32,
    /// An indexed indirect draw drawn with its start instance as Vulkan's first instance
    /// (`Cp::cpu_args_base_ok`): its vertex stage's start-instance slot, read from
    /// gl_BaseInstance (`shaders::with_base_instance`; 17 of 21 keys made ahead differed from
    /// their draws' without it, 2026-11-19).
    base_inst: Option<u16>,
    /// Sample count and per-sample shading at this point in the scan.
    sample_fill: u8,
}

impl GfxRegs {
    /// From a context register reader (`ctx(0x28xxx)`) and VGT_PRIMITIVE_TYPE.
    pub(crate) fn capture(ctx: &dyn Fn(u32) -> u32, prim: u32) -> GfxRegs {
        GfxRegs {
            cb_color_control: ctx(0x28808),
            clip: ctx(0x28810),
            db_override: ctx(0x2800C),
            su_mode: ctx(0x28814),
            col_format: target_formats(ctx(0x28714), ctx(0x2823C)),
            target_mask: ctx(0x28238) & ctx(0x2823C),
            zinfo: ctx(0x28040),
            stencil_beside: ctx(0x28040) & 3 == 3 && ctx(0x28044) & 1 == 0 && images::stencil_beside(ctx(0x2801C)),
            sinfo: ctx(0x28044),
            dctl: ctx(0x28800),
            db_render: ctx(0x28000),
            sctl: ctx(0x2842C),
            refm: ctx(0x28430),
            refm_bf: ctx(0x28434),
            cb_info: std::array::from_fn(|n| ctx(0x28C60 + 0x3C * n as u32 + 0x10)),
            blend: std::array::from_fn(|n| ctx(0x28780 + 4 * n as u32)),
            prim: prim | if shaders::geometry_stage(ctx(0x28B54)) && ctx(0x28B90) & 1 == 0 { GEOMETRY_STAGE } else { 0 },
            base_inst: None,
            sample_fill: {
                let (samples, _) = samples_from(&|r| ctx(r));
                let per_sample = ctx(0x286CC) & 0x11 != 0 && shaders::iterates_samples(ctx(0x28A4C), ctx(0x28804));
                ms_fill_bits(samples, per_sample)
            },
        }
    }

    /// With the vertex stage's start-instance slot of an indirect draw (`base_inst`).
    pub(crate) fn with_base_inst(mut self, slot: Option<u16>) -> GfxRegs {
        self.base_inst = slot;
        self
    }

    pub(crate) fn base_inst(&self) -> Option<u16> {
        self.base_inst
    }

    /// A point or line list: the draws a mesh stage takes (`Spec::ngg_mesh`, `mesh_vpp`).
    pub(crate) fn points(&self) -> bool {
        mesh_vpp(self.prim, self.prim & GEOMETRY_STAGE != 0).is_some()
    }

    /// VGT_PRIMITIVE_TYPE.
    pub(crate) fn prim(&self) -> u32 {
        self.prim & 0x3F
    }

    /// A triangle list, strip or fan (`shaders::culls_primitives`).
    pub(crate) fn triangles(&self) -> bool {
        matches!(self.prim & 0x3F, 4..=6)
    }

    pub(crate) fn hash64(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.hash(&mut h);
        h.finish()
    }
}

fn ahead_fill(g: &GfxRegs, class: u8, pixel: bool) -> u8 {
    let polygon = if class == 2 { fill_of(g.su_mode) } else { 0 };
    // Without a pixel stage the attachment count still matters, but sample shading does not.
    polygon | (g.sample_fill & if pixel { 0xff } else { 0x7f })
}

#[cfg(test)]
#[test]
fn ahead_and_draw_keys_agree_for_one_two_and_four_samples() {
    let mut g = GfxRegs::capture(&|_| 0, 4);
    let base = GfxKey { vs: 1, ps: 2, rect_gs: None, colors: [0; MAX_RT], blend: [0; MAX_RT], masks: [0; MAX_RT], depth: 0, topology_class: 2, depth_clamp: 0, fill: 0 };
    for (samples, pixel_fill, sample_fill) in [(1, 0, 0), (2, 0x10, 0x90), (4, 0x20, 0xa0)] {
        for (per_sample, expected) in [(false, pixel_fill), (true, sample_fill)] {
            g.sample_fill = ms_fill_bits(samples, per_sample);
            assert_eq!(g.sample_fill, expected);
            let ahead = GfxKey { fill: ahead_fill(&g, 2, true), ..base };
            let draw = GfxKey { fill: expected, ..base };
            assert!(ahead == draw, "ahead/draw key mismatch at {samples} samples, per_sample {per_sample}");
            let no_pixel = GfxKey { fill: ahead_fill(&g, 2, false), ..base };
            assert!(no_pixel == GfxKey { fill: pixel_fill, ..base });
        }
    }
}

/// The pipeline key, its cache hash (with the push-descriptor mode) and the mode of a draw with
/// these registers and stages as `draw_inner` makes them, and whether such a draw waits for
/// its pipeline whatever its targets (memory writes, a depth or stencil clear); None when such
/// a draw records nothing or is not supported. A key that differs at execution only costs a
/// compile (the October check: 0 differences).
fn gfx_key_ahead(g: &GfxRegs, vs: &Prepared, ps: Option<&Prepared>) -> Option<(GfxKey, u64, bool, bool)> {
    let cb_mode = (g.cb_color_control >> 4) & 7;
    if cb_mode > 1 || g.clip & (1 << 22) != 0 {
        return None;
    }
    let (class, rect) = match g.prim & 0x3F {
        1 => (0u8, false),
        2 | 3 => (1, false),
        4..=6 => (2, false),
        7 | 0x11 => (2, true),
        _ => return None,
    };
    let mrt_mask = ps.map(|p| p.tr.out.mrt_mask).unwrap_or(0);
    let mut colors = [hal::Format::UNDEFINED.as_raw(); MAX_RT];
    let mut blend = [0u32; MAX_RT];
    let mut masks = [0u8; MAX_RT];
    let mut any_color = false;
    if cb_mode == 1 {
        for i in 0..MAX_RT {
            let m = (g.target_mask >> (4 * i)) & 0xF;
            if m == 0 || mrt_mask & (1 << i) == 0 || (g.col_format >> (4 * i)) & 0xF == 0 {
                continue;
            }
            let info = g.cb_info[i];
            let fmt = (info >> 2) & 0x1F;
            if fmt == 0 {
                continue;
            }
            colors[i] = images::cb_format(fmt, (info >> 8) & 7, (info >> 11) & 3)?.as_raw();
            blend[i] = g.blend[i];
            masks[i] = images::cb_host_mask(info, m as u8, g.blend[i]);
            any_color = true;
        }
    }
    let dformat = match (g.zinfo & 3, g.sinfo & 1) {
        (0, 0) => None,
        (1, 0) => Some(hal::Format::D16_UNORM),
        (3, 0) => Some(hal::Format::D32_SFLOAT),
        (_, 1) => Some(hal::Format::D32_SFLOAT_S8_UINT),
        _ => None,
    };
    let (has_z, has_s) = match dformat {
        Some(f) => (images::aspects(f).contains(hal::Aspects::DEPTH) && g.zinfo & 3 != 0, images::has_stencil(f)),
        None => (false, false),
    };
    let z_test = has_z && g.dctl & 2 != 0;
    let z_write = z_test && g.dctl & 4 != 0;
    let s_test = has_s && g.dctl & 1 != 0;
    let s_write = s_test && (g.refm | g.refm_bf) & 0x00FF_0000 != 0 && g.sctl & 0xFF_FFFF != 0;
    let clear_z = has_z && g.db_render & 1 != 0;
    let clear_s = has_s && g.db_render & 2 != 0;
    // (The pipeline's depth format is the image's.)
    let dformat = if g.stencil_beside { Some(hal::Format::D32_SFLOAT_S8_UINT) } else { dformat };
    let depth = if z_test || s_test || clear_z || clear_s { dformat } else { None };
    let mem_writes = vs.tr.plan.resources.iter().any(|r| r.written) || ps.is_some_and(|p| p.tr.plan.resources.iter().any(|r| r.written));
    if !any_color && !z_write && !s_write && !clear_z && !clear_s && !mem_writes {
        return None;
    }
    if !any_color && depth.is_none() && !super::super::tune::attachless_draws() {
        return None;
    }
    let key = GfxKey {
        vs: vs.tr.key,
        ps: ps.map(|p| p.tr.key).unwrap_or(0),
        rect_gs: rect.then(|| rect_gs_mask(vs.tr.out.param_mask, ps.map_or(0, |p| p.tr.out.in_mask))),
        colors,
        blend,
        masks,
        depth: depth.map(|d| d.as_raw()).unwrap_or(hal::Format::UNDEFINED.as_raw()),
        topology_class: class,
        depth_clamp: depth_mode_of(g.clip, g.db_override, hal::caps().viewport_clamp),
        fill: ahead_fill(g, class, ps.is_some()),
    };
    let push_mode = match ps {
        Some(p) => super::push_fits(&[vs, p]),
        None => super::push_fits(&[vs]),
    };
    Some((key, super::push_key(hash_gfx_key(&key), push_mode), push_mode, mem_writes || clear_z || clear_s))
}

/// A draw a scan ahead saw (`gpu::compile` workers, its stages prepared from the scan's
/// registers): its pipeline queued for the background graphics workers when missing, after the
/// pipelines the store holds and ahead of the left-out draws' compiles (`async_gfx_worker`).
/// Some(true): queued; Some(false): made, in flight or queued already; None: such a draw
/// records nothing.
pub(crate) fn queue_gfx_ahead(g: &GfxRegs, vs: &Prepared, ps: Option<&Prepared>) -> Option<bool> {
    let (key, hkey, push_mode, waits) = gfx_key_ahead(g, vs, ps)?;
    // (`DS_COMPILE_TRACE=1`: the keys made ahead by program pair, with their stages' specs, for
    // a first use under another key: `ahead_gfx_diff`.)
    if compile_trace() {
        let mut m = AHEAD_GFX.lock();
        let v = m.get_or_insert_with(HashMap::new).entry((vs.addr, ps.map_or(0, |p| p.addr))).or_default();
        if v.len() < 8 {
            v.push((key, vs.tr.spec.clone(), ps.map(|p| p.tr.spec.clone())));
        }
    }
    if gfx_known(hkey) {
        return Some(false);
    }
    Some(async_gfx_queue(&key, hkey, vs, ps, push_mode, Some(waits)))
}

/// `DS_COMPILE_TRACE`: the pipeline keys scans ahead made, by (vertex, pixel program address),
/// with the stages' specs (at most 8 a pair).
#[allow(clippy::type_complexity)]
static AHEAD_GFX: parking_lot::Mutex<Option<HashMap<(u64, u64), Vec<(GfxKey, rdna::translate::Spec, Option<rdna::translate::Spec>)>>>> = parking_lot::Mutex::new(None);

/// What differs between a first use's key and the closest key a scan made ahead for the same
/// programs (None: none made for them, or one equal).
fn ahead_gfx_diff(key: &GfxKey, vs: &Prepared, ps: Option<&Prepared>) -> Option<String> {
    let g = AHEAD_GFX.lock();
    let v = g.as_ref()?.get(&(vs.addr, ps.map_or(0, |p| p.addr)))?;
    if v.iter().any(|(k, _, _)| k == key) {
        return None;
    }
    let diff = |k: &GfxKey, s: &rdna::translate::Spec, p: &Option<rdna::translate::Spec>| {
        let mut d: Vec<String> = Vec::new();
        if k.vs != key.vs {
            d.push(format!("vs spec: {}", super::spec_diff(s, &vs.tr.spec)));
        }
        if k.ps != key.ps {
            match (p, ps) {
                (Some(p), Some(q)) => d.push(format!("ps spec: {}", super::spec_diff(p, &q.tr.spec))),
                _ => d.push("ps presence".into()),
            }
        }
        if k.rect_gs != key.rect_gs {
            d.push(format!("rect_gs {:?} -> {:?}", k.rect_gs, key.rect_gs));
        }
        if k.colors != key.colors {
            d.push(format!("colors {:?} -> {:?}", k.colors, key.colors));
        }
        if k.blend != key.blend {
            d.push(format!("blend {:x?} -> {:x?}", k.blend, key.blend));
        }
        if k.masks != key.masks {
            d.push(format!("masks {:?} -> {:?}", k.masks, key.masks));
        }
        if k.depth != key.depth {
            d.push(format!("depth {} -> {}", k.depth, key.depth));
        }
        if k.topology_class != key.topology_class {
            d.push(format!("topology {} -> {}", k.topology_class, key.topology_class));
        }
        if k.depth_clamp != key.depth_clamp {
            d.push(format!("depth clamp {} -> {}", k.depth_clamp, key.depth_clamp));
        }
        if k.fill != key.fill {
            d.push(format!("fill {} -> {}", k.fill, key.fill));
        }
        d
    };
    let best = v.iter().map(|(k, s, p)| diff(k, s, p)).min_by_key(|d| d.len())?;
    Some(format!("{} made ahead for these programs, the closest differs in: {}", v.len(), best.join("; ")))
}

/// The graphics pipeline of `key` (created on first use; one in flight on
/// another thread is waited for).
/// A stage of a graphics pipeline: its translation and program address.
type StageTr<'a> = (&'a super::super::shaders::Translated, u64);

/// Graphics pipelines made with `gs::bary_tess`'s stages (`Ctx::bary_tess`): drawn as
/// three-point patches (`PATCH_LIST`, set at each draw over the dynamic topology).
pub static TESS_PIPELINES: parking_lot::Mutex<std::collections::BTreeSet<u64>> = parking_lot::Mutex::new(std::collections::BTreeSet::new());
/// The vertices and primitives a subgroup makes at most, by primitive shader: its registers
/// (GE_MAX_OUTPUT_PER_SUBGROUP; GE_NGG_SUBGRP_CNTL's primitives an input primitive times
/// GE_CNTL's of these), set with the program, of its draws so far (`note_mesh_most`).
static MESH_MOST: parking_lot::Mutex<std::collections::BTreeMap<u64, [u32; 2]>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

fn note_mesh_most(cp: &Cp, vs: u64) {
    let all = rdna::translate::mesh::NGG_THREADS;
    let or_all = |x: u32| if x == 0 { all } else { x.min(all) };
    let prims = (ctx_reg(cp, 0x28B4C) & 0x1FF) * (cp.reg(Space::Uc, 0x25B) & 0x1FF);
    let most = [or_all(ctx_reg(cp, 0x287FC) & 0x7FF), or_all(prims)];
    let mut m = MESH_MOST.lock();
    let e = m.entry(vs).or_insert(most);
    if most[0] > e[0] || most[1] > e[1] {
        crate::warn!("gpu: mesh stage vs {vs:#x}: subgroups of {most:?} vertices and primitives after {e:?}: pipelines made before keep the smaller");
        *e = [e[0].max(most[0]), e[1].max(most[1])];
    }
}

/// Graphics pipelines made with a mesh stage (`Spec::ngg_mesh`): a mesh draw checks it has one.
pub static MESH_PIPELINES: parking_lot::Mutex<std::collections::BTreeSet<u64>> = parking_lot::Mutex::new(std::collections::BTreeSet::new());
/// Draws of tessellation pipelines whose primitives are not a triangle list (strips, fans,
/// restart): drawn as patches anyway, their triangles regrouped wrong.
pub static TESS_NON_LIST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The winding `gs::bary_tess` gives its triangle (`DS_BARY_TESS_CW=1`: clockwise).
fn bary_tess_ccw() -> bool {
    std::env::var("DS_BARY_TESS_CW").ok().as_deref() != Some("1")
}

/// The barycentric geometry shader's generator version (`rdna::translate::gs::bary_gs`, in
/// the pipelines' fingerprints).
const BARY_GS_VERSION: u32 = 1;
/// The version of the generated rect-list geometry stage, part of the stored pipelines'
/// fingerprints: raise it when `rdna::translate::gs::rect_list_gs` changes (2: the corner at the
/// right angle found, not taken to be vertex 0).
const RECT_GS_VERSION: u32 = 2;

/// The barycentric geometry shader a pipeline needs (`rdna::translate::Spec::bary_gs`): a
/// triangle draw whose pixel stage reads per vertex without fragment barycentrics; with
/// whether it passes a batched draw's varying.
fn bary_gs_of<'a>(key: &GfxKey, vs: StageTr, ps: Option<StageTr<'a>>) -> Option<(&'a rdna::translate::gs::BaryIo, bool)> {
    if key.rect_gs.is_some() || key.topology_class != 2 {
        return None;
    }
    let p = ps?;
    let io = p.0.out.bary_gs.as_ref()?;
    Some((io, vs.0.out.batched && p.0.out.in_mask & (1 << rdna::translate::BATCH_VARYING) != 0))
}

/// A rect-list draw's geometry shader key: the vertex stage's outputs and
/// the pixel stage's inputs (`rdna::translate::gs::rect_list_gs` passes the
/// first through and writes zeros at the rest of the second: a pixel input
/// the vertex stage does not write had no output before it).
fn rect_gs_mask(vs_mask: u32, ps_inputs: u32) -> u32 {
    vs_mask | ps_inputs
}

/// Graphics pipelines compiled in the background (`tune async_gfx`): the
/// keys queued or being made, those whose creation failed there (their draws
/// wait as before and report the error), and the jobs (pipelines the store
/// holds first: made in milliseconds), after those of scans ahead (`queue_gfx_ahead`: served
/// first, in the order the scans met their draws).
#[derive(Default)]
struct AsyncGfx {
    pending: std::collections::HashSet<u64>,
    failed: std::collections::HashSet<u64>,
    jobs: std::collections::VecDeque<GfxJob>,
    ahead: std::collections::VecDeque<GfxJob>,
    /// Keys whose stored pipeline passed what was left of the inline budget and is made by an
    /// inline helper (`inline_make`): also pending.
    inline_late: std::collections::HashSet<u64>,
}

struct GfxJob {
    key: GfxKey,
    hkey: u64,
    vs: (std::sync::Arc<super::super::shaders::Translated>, u64),
    ps: Option<(std::sync::Arc<super::super::shaders::Translated>, u64)>,
    push_mode: bool,
    stored: bool,
    queued: std::time::Instant,
}

static ASYNC_GFX: parking_lot::Mutex<Option<AsyncGfx>> = parking_lot::Mutex::new(None);

/// No pipeline queued for the background graphics workers or being made by them (the
/// self-play's end waits for it: its statistics leave out jobs dropped as made meanwhile).
pub fn async_gfx_idle() -> bool {
    ASYNC_GFX.lock().as_ref().is_none_or(|s| s.pending.is_empty() && s.jobs.is_empty() && s.ahead.is_empty())
}
/// The background graphics workers' work for the shader progress (`crate::shaderprog`):
/// (pipelines pending, pipelines made or failed, draws left out meanwhile).
pub fn async_gfx_work() -> (usize, u64, u64) {
    let pending = ASYNC_GFX.lock().as_ref().map_or(0, |s| s.pending.len().max(s.jobs.len() + s.ahead.len()));
    let s = |i: usize| ASYNC_GFX_STATS[i].load(std::sync::atomic::Ordering::Relaxed);
    (pending, s(3) + s(7), s(0))
}

/// The background workers' queued pipelines that no store holds (`crate::shaderprog`).
pub fn async_gfx_builds() -> u64 {
    ASYNC_GFX.lock().as_ref().map_or(0, |s| s.jobs.iter().chain(&s.ahead).filter(|j| !j.stored).count() as u64)
}

/// Whether a key's stored pipeline passed the inline budget and is still being made (its draws
/// left out, not waiting for it again, `inline_make`).
fn inline_late(hkey: u64) -> bool {
    ASYNC_GFX.lock().as_ref().is_some_and(|s| s.inline_late.contains(&hkey))
}
static ASYNC_GFX_CV: parking_lot::Condvar = parking_lot::Condvar::new();
static ASYNC_GFX_WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// [draws left out, pipelines queued, of them from the store, made, their
/// creation ns, ns from queued to made, the longest of those ns, failed].
pub static ASYNC_GFX_STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Draws that waited for their pipeline although `async_gfx` is on, by why:
/// [memory writes, depth or stencil clear, a target not drawn into in 3 of
/// the 4 frames before, (measuring LOD statistics: left out, its textures
/// carried), a GPU-resolved pair's draw, a mode that records every draw
/// (sync, capture, verify, replay)].
pub static ASYNC_GFX_WAITED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The time first draws spent making stored graphics pipelines themselves this frame
/// (`tune async_gfx_inline`): (frame, ns spent, ns reserved by creations under way); and
/// [pipelines made so, their ns, stored ones left out once the frame's budget was spent, those
/// whose one creation passed what was left of it and went on in the background].
static INLINE_SPENT: parking_lot::Mutex<(u64, u64, u64)> = parking_lot::Mutex::new((u64::MAX, 0, 0));
pub static INLINE_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// What one inline creation is expected to cost (the mean so far, 1 ms before any): reserved
/// before it starts, so that the parallel threads' first draws together keep to the budget
/// (checked only before each creation, four threads each passed it at once and spent it
/// several times over, 2026-12-12).
fn inline_estimate() -> u64 {
    let n = INLINE_STATS[0].load(Ordering::Relaxed);
    if n == 0 { 1_000_000 } else { (INLINE_STATS[1].load(Ordering::Relaxed) / n).max(100_000) }
}

/// Whether a draw makes a stored pipeline itself (within the frame's budget): Some((the ns
/// reserved for it, `inline_spent` settles them; the ns it may wait for it, the budget left
/// before it, `inline_make`)) when it does. The frame's first such draw always does.
fn inline_ok(frame: u64) -> Option<(u64, u64)> {
    let budget_ms = super::super::tune::async_gfx_inline();
    if budget_ms == 0 {
        return None;
    }
    let est = inline_estimate();
    let mut g = INLINE_SPENT.lock();
    if g.0 != frame {
        *g = (frame, 0, 0);
    }
    let used = g.1 + g.2;
    let budget = budget_ms * 1_000_000;
    if used != 0 && used + est > budget {
        return None;
    }
    g.2 += est;
    Some((est, budget.saturating_sub(used).max(est)))
}

/// A stored pipeline a draw has made by the inline helpers (`inline_make`): its result, and
/// whether the draw stopped waiting for it (its key then pending in `ASYNC_GFX` until made, its
/// draws left out meanwhile, as the background workers' are). Locked after `ASYNC_GFX`.
struct InlineSlot {
    state: parking_lot::Mutex<(Option<Result<Pipe, String>>, bool)>,
    cv: parking_lot::Condvar,
}

static INLINE_JOBS: parking_lot::Mutex<std::collections::VecDeque<(GfxJob, std::sync::Arc<InlineSlot>)>> = parking_lot::Mutex::new(std::collections::VecDeque::new());
static INLINE_CV: parking_lot::Condvar = parking_lot::Condvar::new();
static INLINE_HELPERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The inline helpers: as many as draws may make stored pipelines at once (the parallel
/// recording threads' first draws).
const INLINE_HELPERS_MAX: usize = 4;

/// Makes a stored pipeline for a draw within the time it may wait (`inline_ok`): Ok(Some) when
/// made in time; Ok(None) when one creation alone would pass the frame's budget (a stored binary
/// the driver takes long over: 75 ms once, 2026-12-12), the draw then left out while the
/// creation goes on in the background. The creation runs on a helper thread, since a
/// creation under way cannot be stopped.
fn inline_make(job: GfxJob, wait_ns: u64) -> Result<Option<Pipe>, String> {
    let (hkey, vs_addr) = (job.hkey, job.vs.1);
    let slot = std::sync::Arc::new(InlineSlot { state: parking_lot::Mutex::new((None, false)), cv: parking_lot::Condvar::new() });
    INLINE_JOBS.lock().push_back((job, slot.clone()));
    while INLINE_HELPERS.load(Ordering::Acquire) < INLINE_HELPERS_MAX {
        let n = INLINE_HELPERS.fetch_add(1, Ordering::AcqRel);
        if n >= INLINE_HELPERS_MAX {
            INLINE_HELPERS.fetch_sub(1, Ordering::AcqRel);
            break;
        }
        let name = format!("gpu-gfxinline{n}");
        let r = crate::thread::spawn_host(
            &name.clone(),
            8 << 20,
            Box::new(move || {
                crate::log::set_thread_name(&name);
                crate::exception::arm_watch_current_thread(false);
                inline_helper();
            }),
        );
        if let Err(e) = r {
            INLINE_HELPERS.fetch_sub(1, Ordering::AcqRel);
            if n == 0 {
                // (No helper at all: the draw makes it itself, as before.)
                crate::warn!("gpu: no inline graphics pipeline helper ({e})");
                let job = INLINE_JOBS.lock().pop_back().map(|(j, _)| j);
                return match job {
                    Some(j) => gfx_pipe_with(&j.key, j.hkey, (&*j.vs.0, j.vs.1), j.ps.as_ref().map(|p| (&*p.0, p.1)), j.push_mode, &std::cell::Cell::new(false)).map(Some),
                    None => Ok(None),
                };
            }
            break;
        }
    }
    INLINE_CV.notify_one();
    let deadline = std::time::Instant::now() + std::time::Duration::from_nanos(wait_ns);
    {
        let mut st = slot.state.lock();
        while st.0.is_none() {
            if slot.cv.wait_until(&mut st, deadline).timed_out() {
                break;
            }
        }
        if let Some(r) = st.0.take() {
            return r.map(Some);
        }
    }
    // Not made in time: pending (its draws left out) until the helper makes it. (`ASYNC_GFX`
    // first, as the helper locks them: made meanwhile, it is taken.)
    let mut g = ASYNC_GFX.lock();
    let mut st = slot.state.lock();
    if let Some(r) = st.0.take() {
        return r.map(Some);
    }
    st.1 = true;
    let a = g.get_or_insert_with(AsyncGfx::default);
    a.pending.insert(hkey);
    a.inline_late.insert(hkey);
    INLINE_STATS[3].fetch_add(1, Ordering::Relaxed);
    if compile_trace() {
        crate::info!("first use: vs {vs_addr:#x} key {hkey:#x}: its stored pipeline not made within {} ms, left to the background", wait_ns / 1_000_000);
    }
    Ok(None)
}

fn inline_helper() {
    loop {
        let (job, slot) = {
            let mut g = INLINE_JOBS.lock();
            loop {
                if let Some(j) = g.pop_front() {
                    break j;
                }
                INLINE_CV.wait(&mut g);
            }
        };
        let created = std::cell::Cell::new(false);
        let r = super::super::precompile::shared::guard::graphics(job.hkey,||gfx_pipe_with(&job.key, job.hkey, (&*job.vs.0, job.vs.1), job.ps.as_ref().map(|p| (&*p.0, p.1)), job.push_mode, &created));
        let mut g = ASYNC_GFX.lock();
        let mut st = slot.state.lock();
        if st.1 {
            // (The draw stopped waiting: its key leaves the pending ones; a failure makes later
            // draws make it themselves and report the error, as a background worker's does.)
            let a = g.get_or_insert_with(AsyncGfx::default);
            a.pending.remove(&job.hkey);
            a.inline_late.remove(&job.hkey);
            if let Err(e) = &r {
                a.failed.insert(job.hkey);
                crate::warn!("gpu: stored graphics pipeline for vs {:#x} failed in the background ({e}); its draws make it themselves", job.vs.1);
            }
        } else {
            st.0 = Some(r);
            slot.cv.notify_all();
        }
    }
}

fn inline_spent(frame: u64, reserved: u64, ns: u64) {
    let mut g = INLINE_SPENT.lock();
    if g.0 != frame {
        *g = (frame, 0, 0);
    } else {
        g.2 = g.2.saturating_sub(reserved);
    }
    g.1 += ns;
    INLINE_STATS[0].fetch_add(1, Ordering::Relaxed);
    INLINE_STATS[1].fetch_add(ns, Ordering::Relaxed);
}

/// Leaves a draw out while its pipeline is made in the background: true when
/// it is (queued now or before), false when the draw must make or wait for
/// it itself (its creation failed in the background, or it is made now).
fn async_gfx_submit(key: &GfxKey, hkey: u64, vs: &Prepared, ps: Option<&Prepared>, push_mode: bool) -> bool {
    async_gfx_queue(key, hkey, vs, ps, push_mode, None)
}

/// `async_gfx_submit` for a draw left out (`ahead` None), or for one a scan ahead saw
/// (`queue_gfx_ahead`: Some(whether such a draw always waits for it), logged; its job goes to
/// the scans' queue). Returns whether the key is queued (now or before); for a scan's draw,
/// whether it was queued now.
fn async_gfx_queue(key: &GfxKey, hkey: u64, vs: &Prepared, ps: Option<&Prepared>, push_mode: bool, ahead: Option<bool>) -> bool {
    let stored = crate::gpu::pcache::stored_cheap('g', hkey);
    let mut queued_now = false;
    {
        let mut g = ASYNC_GFX.lock();
        let st = g.get_or_insert_with(AsyncGfx::default);
        if st.failed.contains(&hkey) {
            return false;
        }
        if !st.pending.contains(&hkey) {
            // (Made since the draw looked.)
            if gfx_pipe(hkey).is_some() {
                return false;
            }
            st.pending.insert(hkey);
            let job = GfxJob { key: *key, hkey, vs: (vs.tr.0.clone(), vs.addr), ps: ps.map(|p| (p.tr.0.clone(), p.addr)), push_mode, stored, queued: std::time::Instant::now() };
            if ahead.is_some() {
                st.ahead.push_back(job);
            } else if stored {
                st.jobs.push_front(job);
            } else {
                st.jobs.push_back(job);
            }
            queued_now = true;
            ASYNC_GFX_STATS[1].fetch_add(1, Ordering::Relaxed);
            if stored {
                ASYNC_GFX_STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            if compile_trace() {
                match ahead {
                    None => crate::info!("first use: vs {:#x} ps {:#x} key {hkey:#x} left out while its pipeline is made in the background{}", vs.addr, ps.map_or(0, |p| p.addr), if stored { " (from the store)" } else { "" }),
                    Some(w) => crate::info!("compile ahead: vs {:#x} ps {:#x} key {hkey:#x} queued{}{}", vs.addr, ps.map_or(0, |p| p.addr), if w { " first (its draws wait)" } else { "" }, if stored { " (from the store)" } else { "" }),
                }
            }
        }
    }
    ensure_async_gfx_workers();
    ASYNC_GFX_CV.notify_one();
    if ahead.is_some() {
        return queued_now;
    }
    ASYNC_GFX_STATS[0].fetch_add(1, Ordering::Relaxed);
    true
}

fn ensure_async_gfx_workers() {
    let want = super::super::tune::async_gfx_workers();
    while ASYNC_GFX_WORKERS.load(Ordering::Acquire) < want {
        let n = ASYNC_GFX_WORKERS.fetch_add(1, Ordering::AcqRel);
        if n >= want {
            ASYNC_GFX_WORKERS.fetch_sub(1, Ordering::AcqRel);
            break;
        }
        let name = format!("gpu-gfxasync{n}");
        let r = crate::thread::spawn_host(
            &name.clone(),
            8 << 20,
            Box::new(move || {
                crate::log::set_thread_name(&name);
                crate::exception::arm_watch_current_thread(false);
                async_gfx_worker();
            }),
        );
        if let Err(e) = r {
            crate::warn!("gpu: no background graphics compile worker ({e})");
            ASYNC_GFX_WORKERS.fetch_sub(1, Ordering::AcqRel);
            break;
        }
    }
}

fn async_gfx_worker() {
    loop {
        let job = {
            let mut g = ASYNC_GFX.lock();
            loop {
                // (Pipelines the store holds first (milliseconds each: left-out draws come back
                // at once), then the scans' jobs, then the left-out draws' compiles.)
                if let Some(j) = g.as_mut().and_then(|s| if s.jobs.front().is_some_and(|j| j.stored) { s.jobs.pop_front() } else { s.ahead.pop_front().or_else(|| s.jobs.pop_front()) }) {
                    break j;
                }
                ASYNC_GFX_CV.wait(&mut g);
            }
        };
        // Made meanwhile, or being made by a draw that waits for it: not waited for here.
        if gfx_known(job.hkey) {
            if let Some(st) = ASYNC_GFX.lock().as_mut() {
                st.pending.remove(&job.hkey);
            }
            continue;
        }
        let t = std::time::Instant::now();
        let created = std::cell::Cell::new(false);
        // A panic must not leave the key pending (its draws left out forever).
        let r = super::super::precompile::shared::guard::graphics(job.hkey,||gfx_pipe_with(&job.key, job.hkey, (&*job.vs.0, job.vs.1), job.ps.as_ref().map(|p| (&*p.0, p.1)), job.push_mode, &created));
        let mut g = ASYNC_GFX.lock();
        let st = g.get_or_insert_with(AsyncGfx::default);
        st.pending.remove(&job.hkey);
        match r {
            Ok(_) => {
                ASYNC_GFX_STATS[3].fetch_add(1, Ordering::Relaxed);
                ASYNC_GFX_STATS[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                let wait = job.queued.elapsed().as_nanos() as u64;
                ASYNC_GFX_STATS[5].fetch_add(wait, Ordering::Relaxed);
                ASYNC_GFX_STATS[6].fetch_max(wait, Ordering::Relaxed);
            }
            Err(e) => {
                st.failed.insert(job.hkey);
                ASYNC_GFX_STATS[7].fetch_add(1, Ordering::Relaxed);
                crate::warn!("gpu: background graphics pipeline for vs {:#x} ps {:#x} failed ({e}); its draws make it themselves", job.vs.1, job.ps.as_ref().map_or(0, |p| p.1));
            }
        }
        let _ = job.stored;
    }
}

/// Pipelines that could not be made: why, how often, and when to try again (`gfx_pipe_with`).
static GFX_FAILED: Mutex<Option<HashMap<u64, (String, u32, std::time::Instant)>>> = Mutex::new(None);

/// How long a pipeline that failed `times` times is not tried again: 1 s, doubling up to about
/// 17 minutes. Its key names its code and state, so the same fails again, but for a passing want
/// of memory. (Astro Bot's vertex stages with wave operations, which Metal has not, were built
/// anew at every draw: 95% of the graphics queue's time, 2 frames a second.)
fn failed_for(times: u32) -> std::time::Duration {
    std::time::Duration::from_secs(1 << (times.max(1) - 1).min(10))
}

fn gfx_pipe_with(key: &GfxKey, hkey: u64, vs: StageTr, ps: Option<StageTr>, push_mode: bool, created: &std::cell::Cell<bool>) -> Result<Pipe, String> {
    if let Some(x) = gfx_pipe(hkey) {
        return Ok(x);
    }
    if let Some((why, _, _)) = GFX_FAILED.lock().as_ref().and_then(|m| m.get(&hkey)).filter(|f| std::time::Instant::now() < f.2) {
        return Err(why.clone());
    }
    let r = gfx_pipe_once(key, hkey, vs, ps, push_mode, created);
    remember_gfx_result(&mut GFX_FAILED.lock(), hkey, &r);
    r
}

fn remember_gfx_result<T>(failed: &mut Option<HashMap<u64, (String, u32, std::time::Instant)>>, hkey: u64, result: &Result<T, String>) {
    match result {
        Err(why) if !super::super::admission::is_deferred(why) => {
            let e = failed.get_or_insert_with(HashMap::new).entry(hkey).or_insert_with(|| (String::new(), 0, std::time::Instant::now()));
            *e = (why.clone(), e.1 + 1, std::time::Instant::now() + failed_for(e.1 + 1));
        }
        _ => { if let Some(m) = failed.as_mut() { m.remove(&hkey); } }
    }
}

#[test]
fn memory_deferral_never_enters_the_graphics_failure_backoff() {
    let mut failed = None;
    let bad: Result<(), String> = Err("driver rejected source".into());
    remember_gfx_result(&mut failed, 1, &bad);
    remember_gfx_result(&mut failed, 2, &bad);
    let deferred: Result<(), String> = Err(super::super::admission::DEFERRED.into());
    remember_gfx_result(&mut failed, 1, &deferred);
    assert!(!failed.as_ref().unwrap().contains_key(&1), "first use must retry this version now");
    assert_eq!(failed.as_ref().unwrap()[&2].1, 1, "unrelated real failures keep their backoff");
    remember_gfx_result(&mut failed, 1, &deferred);
    assert!(!failed.as_ref().unwrap().contains_key(&1));
}

#[cfg(test)]
#[test]
fn a_pipeline_that_failed_is_tried_less_and_less() {
    assert_eq!([1, 2, 3, 11, 40].map(|n| failed_for(n).as_secs()), [1, 2, 4, 1024, 1024]);
}

/// Makes it, or waits for the thread that is making it.
fn gfx_pipe_once(key: &GfxKey, hkey: u64, vs: StageTr, ps: Option<StageTr>, push_mode: bool, created: &std::cell::Cell<bool>) -> Result<Pipe, String> {
    let (mine, flight) = {
        let mut g = GFX_FLIGHTS.lock();
        let m = g.get_or_insert_with(HashMap::new);
        match m.get(&hkey) {
            Some(f) => (false, f.clone()),
            None => {
                let f = std::sync::Arc::new(PipeFlight::new());
                m.insert(hkey, f.clone());
                (true, f)
            }
        }
    };
    if !mine {
        let t = std::time::Instant::now();
        flight.waited();
        let _waits = super::super::shaderpause::recording_waits();
        let r = {
            let mut d = flight.done.lock();
            while d.is_none() {
                flight.cv.wait(&mut d);
            }
            d.clone().unwrap()
        };
        GFX_FLIGHT_WAITS[0].fetch_add(1, Ordering::Relaxed);
        GFX_FLIGHT_WAITS[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if r.is_ok() {
            GFX_FLIGHT_WAITS[2].fetch_add(1, Ordering::Relaxed);
            return r;
        }
        return gfx_pipe_create(key, hkey, vs, ps, push_mode, created);
    }
    let stored = gfx_pipe(hkey);
    // A panic must not leave the threads waiting for it blocked.
    let r = match stored {
        Some(x) => Ok(x),
        None => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| super::super::admission::for_waiters(&flight.wanted, || gfx_pipe_create(key, hkey, vs, ps, push_mode, created)))).unwrap_or_else(|_| Err("pipeline creation panicked".to_string())),
    };
    *flight.done.lock() = Some(r.clone());
    flight.cv.notify_all();
    if let Some(m) = GFX_FLIGHTS.lock().as_mut() {
        m.remove(&hkey);
    }
    r
}

/// What of a pipeline's key the shader lists keep beside its stages.
fn gfx_state(key: &GfxKey) -> GfxState {
    GfxState { rect: key.rect_gs.is_some(), colors: key.colors, blend: key.blend, masks: key.masks, depth: key.depth, topology_class: key.topology_class, depth_clamp: key.depth_clamp, fill: key.fill }
}

fn gfx_pipe_create(key: &GfxKey, hkey: u64, vs: StageTr, ps: Option<StageTr>, push_mode: bool, created: &std::cell::Cell<bool>) -> Result<Pipe, String> {
    created.set(true);
    let t0 = std::time::Instant::now();
    let p = graphics_pipeline(key, hkey, vs, ps, push_mode)?;
    // What a later session makes ahead when the title creates these
    // shaders' objects (`gpu::precompile`).
    if super::super::precompile::learning() {
        super::super::precompile::learn_gfx(vs, ps, &gfx_state(key));
    }
    super::PIPES_CREATED[1].fetch_add(1, Ordering::Relaxed);
    super::PIPES_NS[1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    // Pipelines whose shader pair an earlier pipeline had (other render
    // state only: what pipeline libraries would link without compiling the
    // shaders again).
    if !GFX_PAIRS.lock().insert((key.vs, key.ps, key.rect_gs, key.depth_clamp)) {
        GFX_REPEAT_PAIRS[0].fetch_add(1, Ordering::Relaxed);
        GFX_REPEAT_PAIRS[1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    if p.push {
        super::PIPES_PUSH[1].fetch_add(1, Ordering::Relaxed);
    }
    super::super::hitch::note_since(super::super::hitch::Kind::Pipeline, t0, || format!("vs {:#x} ps {:#x}", vs.1, ps.map_or(0, |p| p.1)));
    let ms = t0.elapsed().as_millis();
    if ms >= 200 {
        crate::info!("gpu: graphics pipeline for vs {:#x} ps {:#x} took {ms} ms", vs.1, ps.map_or(0, |p| p.1));
        let code = |t: &super::super::shaders::Translated| super::super::shaders::unsalted(t.program_hash);
        super::super::ctimes::note_gfx(code(vs.0), ps.map_or(0, |p| code(p.0)), ms);
    }
    Ok(keep_gfx_pipe(hkey, p))
}


/// Creates a graphics pipeline for dynamic rendering (`push_mode`: a push
/// descriptor layout if it fits, the backend's `build_compute`/`build_graphics`), through the pipeline cache
/// file of `hkey`.
/// Shader pairs graphics pipelines were created for (`GFX_REPEAT_PAIRS`).
static GFX_PAIRS: parking_lot::Mutex<std::collections::BTreeSet<(u64, u64, Option<u32>, u8)>> = parking_lot::Mutex::new(std::collections::BTreeSet::new());
/// Graphics pipelines created for a shader pair already seen with other
/// render state, and their nanoseconds (status).
pub static GFX_REPEAT_PAIRS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Render area of instances without attachments (`tune attachless_draws`).
const ATTACHLESS_AREA: u32 = 16384;
/// Draws recorded without attachments (status).
pub static ATTACHLESS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// PerVertexKHR arrays in the fragment stage consume one vec4 per vertex at
// each location. Supply the same zero fallback as the geometry-stage linkers.
fn link_vertex_outputs(code: &[u32], missing: u32) -> Result<std::borrow::Cow<'_, [u32]>, String> {
    use rspirv::{binary::Assemble, dr::{Builder, Instruction, Operand}, spirv::{Decoration, Op, StorageClass}};
    if missing == 0 { return Ok(code.into()); }
    let module = rspirv::dr::load_words(code).map_err(|e| format!("vertex link: {e}"))?;
    let mut b = Builder::new_from_module(module);
    let scalar = b.type_float(32, None);
    let vec4 = b.type_vector(scalar, 4);
    let ptr = b.type_pointer(None, StorageClass::Output, vec4);
    let zero = b.constant_null(vec4);
    let entry = b.module_ref().entry_points.first().and_then(|ep| ep.operands.get(1)).and_then(|op|
        if let Operand::IdRef(id) = op { Some(*id) } else { None }).ok_or("missing vertex entry")?;
    let mut stores = Vec::new();
    for location in 0..32 {
        if missing & (1 << location) == 0 { continue; }
        let var = b.variable(ptr, None, StorageClass::Output, None);
        b.decorate(var, Decoration::Location, [Operand::LiteralBit32(location)]);
        b.module_mut().entry_points[0].operands.push(Operand::IdRef(var));
        stores.push(Instruction::new(Op::Store, None, None, vec![Operand::IdRef(var), Operand::IdRef(zero)]));
    }
    let main = b.module_mut().functions.iter_mut().find(|f| f.def.as_ref().and_then(|i| i.result_id) == Some(entry)).ok_or("missing vertex function")?;
    for block in &mut main.blocks {
        if block.instructions.last().is_some_and(|i| i.class.opcode == Op::Return) {
            let at = block.instructions.len()-1;
            block.instructions.splice(at..at, stores.iter().cloned());
        }
    }
    Ok(b.module().assemble().into())
}

#[cfg(test)]
#[test]
fn link_missing_vertex_outputs() {
    use rspirv::{binary::Assemble, dr::{Builder, Operand}, spirv::*};
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);
    let void = b.type_void();
    let ft = b.type_function(void, []);
    let f = b.type_float(32, None);
    let v = b.type_vector(f, 4);
    let ptr = b.type_pointer(None, StorageClass::Output, v);
    let pos = b.variable(ptr, None, StorageClass::Output, None);
    b.decorate(pos, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
    let zero = b.constant_null(v);
    let main = b.begin_function(void, None, FunctionControl::NONE, ft).unwrap();
    b.begin_block(None).unwrap();
    b.store(pos, zero, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::Vertex, main, "main", [pos]);
    let original = b.module().assemble();
    assert!(matches!(link_vertex_outputs(&original, 0).unwrap(), std::borrow::Cow::Borrowed(_)));
    let linked = link_vertex_outputs(&original, 7).unwrap();
    let module = rspirv::dr::load_words(&linked).unwrap();
    for loc in 0..3 {
        let dec = module.annotations.iter().find(|i| i.operands.get(1..) == Some(&[
            Operand::Decoration(Decoration::Location), Operand::LiteralBit32(loc)])).unwrap();
        assert!(module.entry_points[0].operands[3..].contains(&dec.operands[0]));
        assert!(module.functions[0].blocks[0].instructions.iter().any(|i|
            i.class.opcode == Op::Store && i.operands[0] == dec.operands[0]));
    }
    #[cfg(unix)]
    {
        use std::{io::Write, process::{Command, Stdio}};
        match Command::new("spirv-val").args(["--target-env","vulkan1.1","-"]).stdin(Stdio::piped()).spawn() {
            Ok(mut child) => {
                child.stdin.take().unwrap().write_all(&linked.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).unwrap();
                assert!(child.wait().unwrap().success());
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => panic!("spirv-val: {e}"),
        }
    }
}

/// A binding number listed twice: two stages' resources would read one descriptor.
fn shared_binding(bindings: &[hal::BindingDesc]) -> Option<u32> {
    let mut n: Vec<u32> = bindings.iter().map(|b| b.binding).collect();
    n.sort_unstable();
    n.windows(2).find(|w| w[0] == w[1]).map(|w| w[0])
}

#[cfg(test)]
#[test]
fn stages_share_no_binding() {
    let stage = |base: u32, n: u32, stages| (base..base + n).map(move |binding| hal::BindingDesc { binding, kind: hal::DescKind::StorageBuffer, count: 1, stages });
    let pair = |base| stage(0, 36, hal::ShaderStages::VERTEX).chain(stage(base, 8, hal::ShaderStages::FRAGMENT)).collect::<Vec<_>>();
    assert_eq!(shared_binding(&pair(32)), Some(32));
    assert_eq!(shared_binding(&pair(super::super::shaders::PS_BINDING_BASE)), None);
}

/// SPI_SHADER_COL_FORMAT with each output's format at its colour target's place
/// (`MrtSpec::targets`): the register itself where no output is moved.
fn target_formats(col_format: u32, shader_mask: u32) -> u32 {
    let to = rdna::translate::MrtSpec::targets(col_format, shader_mask);
    to.iter().enumerate().fold(0, |a, (n, t)| a | t.map_or(0, |t| (col_format >> (4 * n) & 0xF) << (4 * t as u32)))
}

/// Draws whose pixel outputs are packed over a gap in their targets [all; with more outputs than
/// targets; with more targets than outputs]; and draws with a format missing between two outputs
/// and other targets than outputs, whose outputs keep their own numbers (`MrtSpec::targets`).
pub(crate) static PACKED_EXPORTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Counts a draw for `PACKED_EXPORTS`.
fn note_packed_exports(col_format: u32, shader_mask: u32) {
    let named = |r: u32| (0..8u32).filter(|n| r >> (4 * n) & 0xF != 0).fold(0u32, |a, n| a | 1 << n);
    let (outputs, targets) = (named(col_format), named(shader_mask));
    let moved = target_formats(col_format, shader_mask) != col_format;
    let gap = outputs != targets && rdna::translate::MrtSpec::formats_gap(col_format);
    let (o, t) = (outputs.count_ones(), targets.count_ones());
    for (c, hit) in PACKED_EXPORTS.iter().zip([moved, moved && o > t, moved && t > o, gap]) {
        if hit {
            c.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
#[test]
fn formats_stand_at_their_targets() {
    assert_eq!(target_formats(0x411774, 0x7001_13ff), 0x4001_1774);
    assert_eq!(target_formats(0x477, 0x0300_03f0), 0x0400_0770);
    for (col, mask) in [(0x1774, 0x13ff), (0x4, 0), (0, 0xf), (0x44, 0xf)] {
        assert_eq!(target_formats(col, mask), col);
    }
}

/// Whether a bound target's blend (CB_BLENDn_CONTROL, `blend`; `bound`: the target has a
/// format) reads source 1 that no output writes. Only target 0 may blend with source 1, and only
/// when the pixel stage was translated with one (`source1`: its MRT1 spec has
/// `MrtSpec::SOURCE1`, from `MrtSpec::apply_dual_source`; never while `shaders::dual_source_on`
/// is off). Otherwise its MRT1 export goes to location 1 and no output is source 1: Metal refuses
/// such a pipeline and Vulkan's result is undefined (a title's haze pass blended the scene away
/// to white), so the draw is left out on every backend.
fn source1_untranslated(blend: &[u32; MAX_RT], bound: &[bool; MAX_RT], source1: bool) -> bool {
    let reads = |i: usize| bound[i] && rdna::translate::MrtSpec::blend_reads_source1(blend[i]);
    (reads(0) && !source1) || (1..MAX_RT).any(reads)
}

/// Logs a pixel program left out by `source1_untranslated`, once per program (up to 16).
fn note_source1_untranslated(program: u64) {
    static SEEN: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());
    let mut seen = SEEN.lock();
    if seen.len() < 16 && !seen.contains(&program) {
        seen.push(program);
        crate::warn!("gpu: ps {program:#x} blends with source 1 but wasn't translated with one (DS_DUAL_SOURCE off, or a blend apply_dual_source declines): its draws are left out");
    }
}

#[cfg(test)]
#[test]
fn a_source1_blend_is_left_out_while_untranslated() {
    // Blend on, colour SRC: ONE (1), DST: SRC1_ALPHA (17); a title's haze pass is 0x60011101.
    let src1 = 1 << 30 | 17 << 8 | 1;
    let plain = 1 << 30 | 5 << 8 | 4; // SRC_ALPHA / ONE_MINUS_SRC_ALPHA
    let at = |n: usize, b: u32| { let mut v = [plain; MAX_RT]; v[n] = b; v };
    let one = { let mut v = [false; MAX_RT]; v[0] = true; v };
    let two = { let mut v = one; v[1] = true; v };
    assert!(source1_untranslated(&at(0, src1), &one, false));
    assert!(source1_untranslated(&at(0, 0x6001_1101), &one, false));
    assert!(!source1_untranslated(&at(0, src1), &one, true), "translated with source 1: the pipeline has it");
    assert!(!source1_untranslated(&at(0, plain), &two, false));
    assert!(!source1_untranslated(&at(0, 17 << 8 | 1), &one, false), "blending off");
    // Only target 0 may blend with source 1, translated or not; an unbound target's blend is no matter.
    assert!(source1_untranslated(&at(1, src1), &two, true));
    assert!(!source1_untranslated(&at(1, src1), &one, false));
}

/// Input primitives of a mesh stage's subgroup: GE_CNTL's PRIM_GRP_SIZE ([8:0]), and no more
/// lines or triangles than have their own vertices within VERT_GRP_SIZE ([17:9]): none is shared, and the
/// program's vertices lie in LDS up to that number.
fn mesh_group(ge_cntl: u32, vpp: u32) -> u32 {
    let prims = (ge_cntl & 0x1FF).max(1);
    match (vpp, ge_cntl >> 9 & 0x1FF) {
        (3, 0) => prims.min(rdna::translate::mesh::NGG_THREADS / 3),
        (3, verts) => prims.min(verts.min(rdna::translate::mesh::NGG_THREADS) / 3).max(1),
        // (Jak and Daxter: The Lost Frontier's 50 primitives and 50 vertices: 25 lines. The vertices
        // of the others would lie where the program keeps its output.)
        (2, 0) => prims.min(rdna::translate::mesh::NGG_THREADS / 2),
        (2, verts) => prims.min(verts.min(rdna::translate::mesh::NGG_THREADS) / 2).max(1),
        _ => prims,
    }
}

/// The layers of a colour view (CB_COLORn_VIEW: SLICE_START [12:0], SLICE_MAX [25:13]).
fn view_layers(view: u32) -> u32 {
    (view >> 13 & 0x1FFF).saturating_sub(view & 0x1FFF) + 1
}

/// The vertices per primitive of the topologies a mesh stage (`Spec::ngg_mesh`) draws without
/// indices: point lists; VGT_PRIMITIVE_TYPE in the low 6 bits. With a geometry stage joined with
/// its front half (`fused`, `shaders::draws_fused`) line lists too (a geometry stage can make a
/// quad of each line; an ordinary vertex program's lines stay lines, which a mesh stage's
/// triangles are not) and triangle lists and strips (such as a strip an instance into a 3D
/// target, the geometry stage choosing the slice).
pub(crate) fn mesh_vpp(prim: u32, fused: bool) -> Option<u32> {
    match prim & 0x3F {
        1 => Some(1),
        2 if fused => Some(2),
        4 | 6 if fused => Some(3),
        _ => None,
    }
}

/// Whether a mesh stage draws this: [`mesh_vpp`]'s topologies without indices, and with a geometry
/// stage joined with its front half the lists with an index buffer too (the mesh stage reads the
/// indices, `mesh::NGG_INDEXED`). Not strips, whose restart index cuts them, and not a count the
/// GPU gives (`gpu`: `DrawArgs::gpu`).
fn mesh_draws(prim: u32, fused: bool, indexed: bool, gpu: bool) -> bool {
    mesh_vpp(prim, fused).is_some() && (!indexed || fused && prim & 0x3F != 6 && !gpu)
}

// A joined line program follows the mesh path only when this draw can use it.
fn merged_lines_for_draw(merged: bool, mesh_draw: bool) -> bool {
    merged && mesh_draw
}

/// The mesh stage's index words: the form bits and the device address (low, high) of indices of
/// `size` bytes at `at`. None: no address, or none the shader can read them at.
fn mesh_index_words(at: u64, size: u32) -> Option<(u32, [u32; 2])> {
    use rdna::translate::mesh::{NGG_INDEX32, NGG_INDEXED};
    let bits = match size {
        2 => NGG_INDEXED,
        4 => NGG_INDEXED | NGG_INDEX32,
        _ => return None,
    };
    (at != 0 && at % size as u64 == 0).then_some((bits, [at as u32, (at >> 32) as u32]))
}

fn graphics_pipeline(key: &GfxKey, hkey: u64, vs: StageTr, ps: Option<StageTr>, push_mode: bool) -> Result<Pipe, String> {
    let bound: [bool; MAX_RT] = std::array::from_fn(|i| key.colors[i] != hal::Format::UNDEFINED.as_raw());
    if source1_untranslated(&key.blend, &bound, ps.is_some_and(|p| p.0.spec.mrt[1].source1())) {
        let program = ps.map_or(0, |p| p.1);
        note_source1_untranslated(program);
        return Err(format!("ps {program:#x} blends with source 1, not translated (DS_DUAL_SOURCE)"));
    }
    let c = hal::caps();
    let batch = if vs.0.out.batched { 1u32 << rdna::translate::BATCH_VARYING } else { 0 };
    let missing = if key.rect_gs.is_none() && bary_gs_of(key, vs, ps).is_none() {
        ps.map_or(0, |p| p.0.out.in_mask & !vs.0.out.param_mask & !batch)
    } else { 0 };
    let vs_spirv = vs.0.code()?;
    // An NGG primitive shader making its own primitives: a mesh stage (`Spec::ngg_mesh`), its
    // outputs as translated (no generated stages).
    let mesh = vs.0.spec.ngg_mesh;
    if mesh && key.rect_gs.is_some() {
        return Err(format!("mesh stage vs {:#x} with a rect list's geometry stage is not supported", vs.1));
    }
    // (A mesh stage writes the per-vertex values its pixel stage reads itself.)
    let mesh_io = if mesh { ps.and_then(|p| p.0.out.bary_gs.as_ref()) } else { None };
    let linked_vs = if mesh {
        rdna::translate::mesh::ngg_link(&vs_spirv, mesh_io, ps.map_or(0, |p| p.0.out.in_mask) & !batch, MESH_MOST.lock().get(&vs.1).copied().filter(|_| cfg!(gpu_metal))).map_err(|e| format!("vs {:#x}: {e}", vs.1))?.into()
    } else {
        link_vertex_outputs(&vs_spirv, missing)?
    };
    // The stage programs: the vertex stage, a generated geometry stage (rect lists, or per-vertex
    // values through a geometry or tessellation stages), the pixel stage.
    let mut generated: Vec<(hal::StageKind, Vec<u32>, String)> = Vec::new();
    if let Some(mask) = key.rect_gs {
        generated.push((hal::StageKind::Geometry, rdna::translate::gs::rect_list_gs(vs.0.out.param_mask, mask), format!("rect-list gs {mask:#x}")));
    } else if let Some((io, batch)) = bary_gs_of(key, vs, ps).filter(|_| !mesh) {
        let p = ps.expect("a pixel stage");
        let name = format!("barycentric gs for ps {:#x}", p.1);
        if c.bary_tess {
            // (Metal through MoltenVK: the same inputs from tessellation stages, `gs::bary_tess`.)
            let (tcs, tes) = rdna::translate::gs::bary_tess(vs.0.out.param_mask, p.0.out.in_mask, io, batch, bary_tess_ccw());
            generated.push((hal::StageKind::TessControl, tcs, name.clone()));
            generated.push((hal::StageKind::TessEval, tes, name));
        } else {
            generated.push((hal::StageKind::Geometry, rdna::translate::gs::bary_gs(vs.0.out.param_mask, p.0.out.in_mask, io, batch), name));
        }
    }
    let tess = !mesh && c.bary_tess && key.rect_gs.is_none() && bary_gs_of(key, vs, ps).is_some();
    // (The fragment stage's module: inflated once here when its translation keeps it packed.)
    let ps_spirv = ps.map(|p| p.0.code()).transpose()?;
    let own_bary = match (mesh_io, &ps_spirv) {
        (Some(io), Some(code)) => Some(rdna::translate::mesh::own_barycentrics(code, io)?),
        _ => None,
    };
    let mut stages = vec![hal::GfxStage { kind: if mesh { hal::StageKind::Mesh } else { hal::StageKind::Vertex }, spirv: &linked_vs, name: format!("vs {:#x}", vs.1) }];
    stages.extend(generated.iter().map(|(k, code, name)| hal::GfxStage { kind: *k, spirv: code, name: name.clone() }));
    if let (Some(p), Some(code)) = (ps, &ps_spirv) {
        stages.push(hal::GfxStage { kind: hal::StageKind::Fragment, spirv: own_bary.as_deref().unwrap_or(code), name: format!("ps {:#x}", p.1) });
    }
    let mut bindings: Vec<hal::BindingDesc> = Vec::new();
    let geo_stage = if mesh { hal::ShaderStages::MESH } else { hal::ShaderStages::VERTEX };
    for (tr, st) in [(Some(vs.0), geo_stage), (ps.map(|p| p.0), hal::ShaderStages::FRAGMENT)] {
        let Some(tr) = tr else { continue };
        bindings.extend(super::descriptor_bindings(&tr.out).map(|b| hal::BindingDesc { binding: b.binding, kind: descriptor_type(b.kind), count: b.count, stages: st }));
    }
    if let Some(n) = shared_binding(&bindings) {
        return Err(format!("vs {:#x} and ps {:#x} both use binding {n}", vs.1, ps.map_or(0, |p| p.1)));
    }
    // (The SGPR data offsets of both stages, 8 bytes, when either reads them: the push constant range passed to the backend.)
    let pc = [hal::PushRange { stages: hal::ShaderStages::VERTEX | hal::ShaderStages::FRAGMENT, offset: 0, size: 8 }];
    // (A mesh stage's draw words, `rdna::translate::mesh::NGG_PUSH_OFFSET`, and the pixel stage's
    // SGPR data offset when it reads one.)
    let mesh_pc = [
        hal::PushRange { stages: hal::ShaderStages::MESH, offset: rdna::translate::mesh::NGG_PUSH_OFFSET, size: rdna::translate::mesh::NGG_PUSH_BYTES },
        hal::PushRange { stages: hal::ShaderStages::FRAGMENT, offset: 0, size: 8 },
    ];
    // (With pushed bases one range of all the layout's stages, `super::bases_range`.)
    let with_bases = super::bases_range(if mesh { hal::ShaderStages::MESH | hal::ShaderStages::FRAGMENT } else { hal::ShaderStages::VERTEX | hal::ShaderStages::FRAGMENT });
    let push_constants: &[hal::PushRange] = if let Some(r) = &with_bases {
        r
    } else if mesh {
        if ps.is_some_and(|p| p.0.out.sgpr_pc.is_some()) { &mesh_pc } else { &mesh_pc[..1] }
    } else if vs.0.out.sgpr_pc.is_some() || ps.is_some_and(|p| p.0.out.sgpr_pc.is_some()) {
        &pc
    } else {
        &[]
    };
    let n = key.colors.iter().rposition(|&f| f != hal::Format::UNDEFINED.as_raw()).map(|i| i + 1).unwrap_or(0);
    let formats: Vec<hal::Format> = key.colors[..n].iter().map(|&f| hal::Format::from_raw(f)).collect();
    let blend: Vec<hal::BlendState> = (0..n)
        .map(|i| {
            let b = key.blend[i];
            let sep = b & (1 << 29) != 0;
            let (cs, cf, cd) = (b & 0x1F, (b >> 5) & 7, (b >> 8) & 0x1F);
            let (asrc, af, ad) = if sep { ((b >> 16) & 0x1F, (b >> 21) & 7, (b >> 24) & 0x1F) } else { (cs, cf, cd) };
            hal::BlendState {
                enable: b & (1 << 30) != 0 && formats[i] != hal::Format::UNDEFINED,
                src_color: blend_factor(cs),
                dst_color: blend_factor(cd),
                color_op: blend_op(cf),
                src_alpha: blend_factor(asrc),
                dst_alpha: blend_factor(ad),
                alpha_op: blend_op(af),
                write_mask: key.masks[i],
            }
        })
        .collect();
    let topology_class = match key.topology_class {
        0 => hal::Topology::PointList,
        1 => hal::Topology::LineList,
        _ => hal::Topology::TriangleList,
    };
    // (The code the stored pipeline is made from: the stages' SPIR-V and what the rect-list
    // geometry stage is made from; with a barycentric stage, its version and inputs, so that
    // pipelines without one keep their fingerprints.)
    let code_fingerprint = {
        let gs = [key.rect_gs.unwrap_or(u32::MAX), vs.0.out.param_mask, RECT_GS_VERSION];
        let gs = &gs[..if key.rect_gs.is_some() { 3 } else { 2 }];
        let ps_code: &[u32] = ps_spirv.as_deref().unwrap_or(&[]);
        match bary_gs_of(key, vs, ps) {
            Some((_, batch)) => crate::gpu::pcache::translated_fingerprint(&[&linked_vs, gs, ps_code, &[BARY_GS_VERSION, batch as u32, if tess { 0x7e55_0001 | (bary_tess_ccw() as u32) << 8 } else { 0 }]]),
            None => crate::gpu::pcache::translated_fingerprint(&[&linked_vs, gs, ps_code]),
        }
    };
    let describe = || format!("graphics pipeline g{hkey:016x}: vs {:#x} (translation {:016x}), ps {}, rect-list gs {:?}, barycentric gs {}", vs.1, vs.0.key, ps.map_or("none".to_string(), |p| format!("{:#x} (translation {:016x})", p.1, p.0.key)), key.rect_gs, bary_gs_of(key, vs, ps).is_some());
    let writes = |t: &crate::gpu::shaders::Translated| t.writes_unbound || t.plan.resources.iter().any(|r| r.written);
    let b = hal::build_graphics(&hal::GfxBuild {
        stages: &stages,
        bindings: &bindings,
        push_mode,
        push_constants,
        topology_class,
        patches: tess,
        depth_clamp: key.depth_clamp & DEPTH_NO_CLIP != 0,
        viewport_clamp: key.depth_clamp & DEPTH_RANGE_CLAMP != 0,
        fill: key.fill,
        colors: &formats,
        blend: &blend,
        depth: hal::Format::from_raw(key.depth),
        cache_key: hkey,
        code_fingerprint,
        writes: Some([writes(&vs.0), ps.is_some_and(|p| writes(&p.0))]),
        describe: &describe,
    })?;
    vs.0.made();
    if let Some(p) = ps {
        p.0.made();
    }
    if c.validation && missing != 0 {
        crate::info!("vertex link: supplied mask {missing:#x} vs {:#x} ps {:#x}", vs.1, ps.map_or(0, |p| p.1));
    }
    if tess {
        TESS_PIPELINES.lock().insert(hal::AsRaw::as_raw(b.pipeline));
    }
    if mesh {
        MESH_PIPELINES.lock().insert(hal::AsRaw::as_raw(b.pipeline));
    }
    Ok(Pipe { pipeline: b.pipeline, layout: b.layout, set_layout: b.set_layout, push: b.push })
}

/// Pixel shaders whose draws are limited to one pixel (control `tiny`), and
/// whether there are any (read by every draw without the lock).
pub static TINY_SCISSOR: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());
pub static TINY_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Exec {
    /// Executes a draw with the graphics state of `cp`; returns what
    /// happened (frame captures).
    pub fn draw(&mut self, cp: &Cp, args: DrawArgs) -> std::borrow::Cow<'static, str> {
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::Draw);
        if super::ballast_progs().is_empty() {
            super::ballast_cp(self.ballast_kind, cp.ballast_part());
        }
        if DEVICE_LOST.load(Ordering::Relaxed) {
            super::note_skipped_program(cp, false);
            DRAW_SKIPPED.fetch_add(1, Ordering::Relaxed);
            return "skipped (device lost)".into();
        }
        if super::super::tune::skip_cmds() & 1 != 0 {
            super::note_skipped_program(cp, false);
            DRAW_SKIPPED.fetch_add(1, Ordering::Relaxed);
            return "skipped (`tune skip_cmds`)".into();
        }
        // Diagnosis (`DS_SKIP_DEPTH=<hex depth base>`): draws into that depth target left out
        // (Forlorn Outpost's odd-flip culls: the occluders' 1024x512 depth, 0x10f6470000).
        if let Some(d) = skip_depth() {
            if depth_surface(cp).is_some_and(|s| s.base == d) {
                super::note_skipped_program(cp, false);
                DRAW_SKIPPED.fetch_add(1, Ordering::Relaxed);
                return "skipped (`DS_SKIP_DEPTH`)".into();
            }
        }
        // Diagnosis (`DS_SKIP_NGG` / `DS_SKIP_PS=<hex lo>-<hex hi>[;...]`, 2026-11-19): draws
        // whose NGG or pixel program's code hash lies in a listed range left out (the Nexus
        // triangles' bisection by program: code hashes are the same in every boot, the
        // programs' addresses are not).
        if skip_progs_on() && skip_by_program(cp) {
            super::note_skipped_program(cp, false);
            DRAW_SKIPPED.fetch_add(1, Ordering::Relaxed);
            return "skipped (`DS_SKIP_NGG` / `DS_SKIP_PS`)".into();
        }
        if let Some(t) = imm_check() {
            if shaders::ngg_addr(cp) == t {
                imm_check_draw(cp, &args, t);
            }
        }
        let t_prog = super::prog_census().then(std::time::Instant::now);
        self.census_kind = 0;
        let ps_now = ((cp.reg(Space::Sh, 0x08) as u64) | ((cp.reg(Space::Sh, 0x09) as u64 & 0xFF) << 32)) << 8;
        // Real upscaling's stage B (`gpu::upcomp`): the title's composite drawn again at the
        // upscaler's size after its own draw, and the output pass reading that.
        let stage_b = (ps_now == super::super::upcomp::SCENE_COMPOSITE_PS || ps_now == super::super::uiscale::COMPOSITE_PS) && super::super::upcomp::size_for(crate::dispmode::render_size()).is_some();
        // (Frame generation's output pass too: its frame is the one tagged last, in program order.)
        let fg_output = ps_now == super::super::uiscale::COMPOSITE_PS && super::super::upscale::framegen::active();
        if (stage_b || fg_output) && self.deferred {
            // (A worker stops here: the command processor records the composite and the output
            // pass after the chunks before them, so the handovers follow program order.)
            self.stop("the composite or output pass of an upscaled frame");
            return "stopped (parallel run)".into();
        }
        // (Its own work from here: the upscaled frame's output and the UI layer below look images
        // up before the draw does, and with no batch open they were destroyable until `begin`.)
        let outer = self.open_gen.work_begins();
        if ps_now == super::super::upcomp::SCENE_COMPOSITE_PS {
            self.up_plan = super::super::upcomp::take_plan();
        } else if ps_now == super::super::uiscale::COMPOSITE_PS {
            // (A composite handed over while stage B still runs: one left from before it stopped,
            // the player back on the TAA, is dropped.)
            if let Some(d) = super::super::upcomp::take_done().filter(|_| super::super::upcomp::size_for(crate::dispmode::render_size()).is_some()) {
                self.output_up(cp, d);
            }
        }
        // Frame generation: the display buffer the output pass draws shows the frame tagged last.
        if ps_now == super::super::uiscale::COMPOSITE_PS {
            let cb0 = (ctx_reg(cp, 0x28C60) as u64) << 8 | ((ctx_reg(cp, 0x28E40) as u64 & 0xFF) << 40);
            super::super::upscale::framegen::output(cb0);
        }
        // Menu & HUD Size: the interface layer scaled before the title composites it.
        if super::super::uiscale::scale() < 1.0 && ps_now == super::super::uiscale::COMPOSITE_PS {
            self.scale_ui_layer(cp);
        }
        // (The vertices a non-indexed draw of one instance reads: `snap_prog`'s snapshots.)
        set_snap_verts(if args.index.is_none() && args.instances == 1 && args.gpu.is_none() { Some((args.base_vertex.unwrap_or_else(|| indx_offset(cp)).max(0) as u64, args.count as u64)) } else { None });
        let r = self.draw_inner(cp, &args, false);
        self.open_gen.work_ends(outer, !self.recording && self.closed.is_empty());
        set_snap_verts(None);
        self.ui_sub = None;
        self.ui_job = None;
        self.up_plan = None;
        self.out_sub = None;
        self.up_consts = None;
        if let Some(t) = t_prog {
            let ps = ((cp.reg(Space::Sh, 0x08) as u64) | ((cp.reg(Space::Sh, 0x09) as u64 & 0xFF) << 32)) << 8;
            let ns = t.elapsed().as_nanos() as u64;
            super::prog_note(self.prog_class(), shaders::ngg_addr(cp), ps.max(2), ns);
            let (depth, key) = pass_key(cp);
            super::pass_note(self.prog_class(), depth, key, self.census_kind, ns);
        }
        let outcome = match r {
            Ok(true) => {
                DRAWN.fetch_add(1, Ordering::Relaxed);
                "drawn".into()
            }
            Ok(false) => {
                DRAW_NOOP.fetch_add(1, Ordering::Relaxed);
                // (Nothing recorded: the last recorded draw is no longer this state's, so the
                // next draw is not its repeat (`draw_repeat_cpu`); a dropped absurd draw's
                // followers went that way unchecked: the review of 2026-11-23.)
                self.repeat = None;
                "no effect".into()
            }
            Err(e) if e == super::STOPPED => "stopped (parallel run)".into(),
            Err(e) if e == NEEDS_CPU_ARGS => NEEDS_CPU_ARGS.into(),
            Err(e) => {
                super::note_skipped_program(cp, false);
                DRAW_SKIPPED.fetch_add(1, Ordering::Relaxed);
                let s = format!("skipped: {e}");
                self.report(e);
                s.into()
            }
        };
        if sync_mode() {
            self.flush();
            if DEVICE_LOST.load(Ordering::Relaxed) {
                let vs = ((cp.reg(Space::Sh, 0xC8) as u64) | ((cp.reg(Space::Sh, 0xC9) as u64 & 0xFF) << 32)) << 8;
                let ps = ((cp.reg(Space::Sh, 0x08) as u64) | ((cp.reg(Space::Sh, 0x09) as u64 & 0xFF) << 32)) << 8;
                crate::error!("gpu[{}]: device lost by a draw (vs {vs:#x}, ps {ps:#x})", self.name);
            }
        }
        outcome
    }

    /// Menu & HUD Size (`gpu::uiscale`): the interface layer the title's composite samples (its
    /// pixel stage's resource 0) scaled around its centre into an image of ours; the composite
    /// binds that image in the layer's place (`ui_sub`, read where the draw binds its pixel
    /// stage). Nothing is recorded here: the copy goes in where the composite begins rendering
    /// (`ui_job`), once the draw's batch is open (a draw may be the first command of a batch, and
    /// a parallel chunk may stop at it).
    fn scale_ui_layer(&mut self, cp: &Cp) {
        let Ok(p) = shaders::prepare_ps(cp) else { return };
        let Some(super::Resolved::Image(t)) = p.resources.first() else { return };
        let frame = super::super::FRAMES.load(Ordering::Relaxed);
        let Ok(tex) = super::super::images::with(|im| im.upscale_tex(t, false, frame)) else { return };
        let s = super::super::uiscale::scale();
        if let Some(job) = super::super::uiscale::prepare(tex.image, tex.format, tex.size.0, tex.size.1, s) {
            self.ui_sub = Some((tex.view, job.view));
            self.ui_job = Some(job);
            // (Rendering begins again at the composite: the copy goes in before it.)
            self.end_rendering();
        }
    }

    /// Real upscaling's stage B (`gpu::upcomp`): the output pass reads our composite at the
    /// upscaler's size (drawn just before by `composite_up`) in the title's composite's place
    /// (`out_sub`, read where the draw binds its pixel stage), its size constants given for ours
    /// (`up_consts`).
    fn output_up(&mut self, cp: &Cp, d: super::super::upcomp::Done) {
        let Ok(p) = shaders::prepare_ps(cp) else { return };
        let frame = super::super::FRAMES.load(Ordering::Relaxed);
        for r in p.resources.iter() {
            let super::Resolved::Image(t) = r else { continue };
            if t.base != d.base || (t.width, t.height) != d.r {
                continue;
            }
            if let Ok(tex) = super::super::images::with(|im| im.upscale_tex(t, false, frame)) {
                self.out_sub = Some((tex.view, d.view));
                self.up_consts = Some((d.r, d.o));
            }
            break;
        }
    }

    /// Real upscaling's stage B (`gpu::upcomp`): the title's composite, just recorded at the
    /// render size, drawn again with the same pipeline into our image at the upscaler's size, the
    /// upscaler's output (`upmerge::record_up`) in the TAA output's place and the depth of field's
    /// tiles enlarged to match (nearest: its pixel stage reads them at its position / 16). True when
    /// recorded: the descriptors and dynamic state bound are then ours.
    #[allow(clippy::too_many_arguments)]
    fn composite_up(&mut self, plan: super::super::upcomp::Plan, bounds: &mut [super::Bound], layout: hal::PipelineLayout, set_layout: hal::BindLayout, push: bool, colors: &[Option<Target>; MAX_RT], depth: &Option<Target>, a: &DrawArgs, base_vertex: i32, ps: Option<&Prepared>, vp: hal::Viewport, sc: (i32, i32, i32, i32)) -> bool {
        use super::super::upcomp;
        let (Some(t0), Some(ps)) = (colors[0], ps) else { return false };
        let r = (t0.width, t0.height);
        // (This frame's TAA replacement ran at this size and stage B still holds.)
        if plan.r != r || upcomp::wanted(r) != Some(plan.o) {
            return false;
        }
        let o = plan.o;
        if depth.is_some() || colors[1..].iter().any(Option::is_some) || a.index.is_some() || bounds.len() < 2 {
            upcomp::fail("the composite draws with other attachments or indices than expected");
            return false;
        }
        let (up_view, taa_base) = (plan.up_view, plan.taa_base);
        let (tw, th) = (r.0.div_ceil(16), r.1.div_ceil(16));
        let frame = super::super::FRAMES.load(Ordering::Relaxed);
        let (mut taa, mut tile) = (None, None);
        for res in ps.resources.iter() {
            let super::Resolved::Image(t) = res else { continue };
            if t.base == taa_base && (t.width, t.height) == r {
                taa = Some(t.clone());
            } else if (t.width, t.height) == (tw, th) && tile.is_none() {
                tile = Some(t.clone());
            }
        }
        let (Some(taa), Some(tile)) = (taa, tile) else {
            // (Not the main view's composite, or another frame's TAA: this frame stays the title's.)
            return false;
        };
        let texes = super::super::images::with(|im| -> Result<_, String> { Ok((im.upscale_tex(&taa, false, frame)?, im.upscale_tex(&tile, false, frame)?, im.upscale_tex(&tile, true, frame).ok())) });
        let Ok((taa_tex, tile_tex, tile_st)) = texes else { return false };
        let (otw, oth) = (o.0.div_ceil(16), o.1.div_ceil(16));
        let (cimg, cview) = match upcomp::composite_image(ash::vk::Format::from_raw(t0.format.as_raw()), o.0, o.1) {
            Ok(v) => v,
            Err(e) => {
                upcomp::fail(&e);
                return false;
            }
        };
        let (timg, tview) = match upcomp::tile_image(tile_tex.format, otw, oth) {
            Ok(v) => v,
            Err(e) => {
                upcomp::fail(&e);
                return false;
            }
        };
        // The pixel stage's views: ours in place of the TAA output and the tiles.
        let tile_views: Vec<hal::ImageView> = std::iter::once(tile_tex.view).chain(tile_st.as_ref().map(|s| s.view)).collect();
        let mut swapped: Vec<(usize, hal::ImageBinding)> = Vec::new();
        for (i, e) in bounds[1].imgs.iter_mut().enumerate() {
            let v = hal::binding_view(&e.2);
            let to = if v == taa_tex.view {
                Some(up_view)
            } else if tile_views.contains(&v) {
                Some(tview)
            } else {
                None
            };
            if let Some(to) = to {
                swapped.push((i, e.2));
                hal::set_binding_view(&mut e.2, to, true);
            }
        }
        let restore = |bounds: &mut [super::Bound], swapped: &[(usize, hal::ImageBinding)]| {
            for &(i, b) in swapped {
                bounds[1].imgs[i].2 = b;
            }
        };
        if swapped.len() < 2 {
            restore(bounds, &swapped);
            upcomp::fail(&format!("{} of the composite's two views found in its bindings", swapped.len()));
            return false;
        }
        let set = if push {
            None
        } else {
            match self.alloc_set(set_layout) {
                Ok(s) => Some(s),
                Err(e) => {
                    restore(bounds, &swapped);
                    upcomp::fail(&e);
                    return false;
                }
            }
        };
        if let Some(s) = set {
            self.write_set(s, bounds);
        }
        self.end_rendering();
        let cmd = self.cmd();
        let range = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
        let bar = |img: hal::Image, old: hal::Layout, new: hal::Layout| {
            hal::ImageBarrier::new(img, range, old, new).access(hal::Access::MEMORY_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE)
        };
        let all = hal::Stages::ALL;
        let hcmd = hal::Cmd::raw(cmd);
        {
            hcmd.barrier(all, all, &[], &[bar(timg, hal::Layout::Undefined, hal::Layout::TransferDst), bar(cimg, hal::Layout::Undefined, hal::Layout::General)]);
            let sub = hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
            let region = hal::ImageBlit {
                src_subresource: sub,
                src_offsets: [hal::Offset3D::default(), hal::Offset3D { x: tw as i32, y: th as i32, z: 1 }],
                dst_subresource: sub,
                dst_offsets: [hal::Offset3D::default(), hal::Offset3D { x: otw as i32, y: oth as i32, z: 1 }],
            };
            hal::Cmd::raw(cmd).blit_image(tile_tex.image, hal::Layout::General, timg, hal::Layout::TransferDst, &[region], hal::Filter::Nearest);
            hcmd.barrier(all, all, &[], &[bar(timg, hal::Layout::TransferDst, hal::Layout::General)]);
            super::bind_descriptors(cmd, hal::BindPoint::Graphics, layout, set, bounds, &mut super::PushedSet::default(), true);
            super::push_sgpr_bases(cmd, layout, hal::ShaderStages::VERTEX | hal::ShaderStages::FRAGMENT, bounds);
            let att = [Some(hal::ColorAttachment { view: cview, load: hal::LoadOp::Clear, clear: hal::ClearColor::Float([0.0; 4]) })];
            hal::Cmd::raw(cmd).begin_rendering(&hal::RenderingDesc { colors: &att, depth: None, area: hal::Rect { x: 0, y: 0, width: o.0, height: o.1 }, layers: 1 });
            // (The title's viewport and scissor scaled to ours: its viewport is flipped, a negative
            // height from the bottom edge, as the port maps the title's.)
            let (fx, fy) = (o.0 as f32 / r.0 as f32, o.1 as f32 / r.1 as f32);
            let svp = hal::Viewport { x: vp.x * fx, y: vp.y * fy, width: vp.width * fx, height: vp.height * fy, min_depth: vp.min_depth, max_depth: vp.max_depth };
            hal::Cmd::raw(cmd).set_viewport(svp);
            let sx = |v: i32| ((v as f32 * fx).round() as i32).clamp(0, o.0 as i32);
            let sy = |v: i32| ((v as f32 * fy).round() as i32).clamp(0, o.1 as i32);
            let (x0, y0, x1, y1) = (sx(sc.0), sy(sc.1), sx(sc.2), sy(sc.3));
            hal::Cmd::raw(cmd).set_scissor(hal::Rect { x: x0, y: y0, width: (x1 - x0).max(0) as u32, height: (y1 - y0).max(0) as u32 });
            hal::Cmd::raw(cmd).draw(a.count, a.instances, base_vertex as u32, a.first_instance);
            hal::Cmd::raw(cmd).end_rendering();
            hcmd.barrier(all, all, &[hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE)], &[]);
        }
        restore(bounds, &swapped);
        // (The pipeline stays bound; the descriptors and dynamic state are ours now.)
        self.dyncache = Default::default();
        upcomp::note_done(upcomp::Done { base: t0.key.base, view: cview, r, o });
        if upcomp::DRAWN.fetch_add(1, Ordering::Relaxed) == 0 {
            crate::info!("upscaler: the title's composite drawn again at {}x{} from the upscaler's output (render {}x{}; depth-of-field tiles {tw}x{th} to {otw}x{oth}; {} views of ours; the title's viewport {:?}, scissor {:?})", o.0, o.1, r.0, r.1, swapped.len(), vp, sc);
        }
        true
    }

    /// Frame generation's frame without the HUD (`upscale::framegen`): the output pass, just
    /// recorded, drawn again with the same pipeline into our image of the display buffer's size and
    /// format with an empty image in the interface layer's place (its pixel stage's resource 0, or
    /// Menu & HUD Size's copy of it), then the layer's alpha copied. True when recorded: the
    /// descriptors and dynamic state bound are then ours.
    #[allow(clippy::too_many_arguments)]
    fn output_hudless(&mut self, bounds: &mut [super::Bound], layout: hal::PipelineLayout, set_layout: hal::BindLayout, push: bool, colors: &[Option<Target>; MAX_RT], depth: &Option<Target>, a: &DrawArgs, base_vertex: i32, ps: Option<&Prepared>, vp: hal::Viewport, sc: (i32, i32, i32, i32)) -> bool {
        use super::super::upscale::framegen;
        let (Some(t0), Some(ps)) = (colors[0], ps) else { return false };
        let Some(frame) = framegen::scene_frame() else { return false };
        let once = |what: &str| {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 2 {
                crate::warn!("upscaler: frame generation's frame without the HUD: {what} (generated without it)");
            }
        };
        if depth.is_some() || colors[1..].iter().any(Option::is_some) || a.index.is_some() || bounds.len() < 2 {
            once("the output pass draws with other attachments or indices than expected");
            return false;
        }
        let fr = super::super::FRAMES.load(Ordering::Relaxed);
        let Some(super::Resolved::Image(t)) = ps.resources.first() else {
            once("the output pass's first resource is not the interface layer");
            return false;
        };
        let Ok(tex) = super::super::images::with(|im| im.upscale_tex(t, false, fr)) else { return false };
        // (Menu & HUD Size binds its scaled copy in the layer's place.)
        let layer_view = self.ui_sub.map_or(tex.view, |(_, sub)| sub);
        let Some(i) = bounds[1].imgs.iter().position(|e| hal::binding_view(&e.2) == layer_view) else {
            once("the interface layer is not among the output pass's bindings");
            return false;
        };
        self.end_rendering();
        let cmd = self.cmd();
        let Some(tg) = framegen::output_targets(cmd, frame, ash::vk::Format::from_raw(t0.format.as_raw()), t0.width, t0.height) else { return false };
        let old = bounds[1].imgs[i].2;
        hal::set_binding_view(&mut bounds[1].imgs[i].2, tg.empty_view, true);
        let set = if push {
            None
        } else {
            match self.alloc_set(set_layout) {
                Ok(s) => Some(s),
                Err(e) => {
                    bounds[1].imgs[i].2 = old;
                    once(&e);
                    return false;
                }
            }
        };
        if let Some(s) = set {
            self.write_set(s, bounds);
        }
        {
            super::bind_descriptors(cmd, hal::BindPoint::Graphics, layout, set, bounds, &mut super::PushedSet::default(), true);
            super::push_sgpr_bases(cmd, layout, hal::ShaderStages::VERTEX | hal::ShaderStages::FRAGMENT, bounds);
            let att = [Some(hal::ColorAttachment { view: tg.hudless_view, load: hal::LoadOp::Clear, clear: hal::ClearColor::Float([0.0; 4]) })];
            hal::Cmd::raw(cmd).begin_rendering(&hal::RenderingDesc { colors: &att, depth: None, area: hal::Rect { x: 0, y: 0, width: t0.width, height: t0.height }, layers: 1 });
            hal::Cmd::raw(cmd).set_viewport(vp);
            let (x0, y0, x1, y1) = sc;
            hal::Cmd::raw(cmd).set_scissor(hal::Rect { x: x0, y: y0, width: (x1 - x0).max(0) as u32, height: (y1 - y0).max(0) as u32 });
            hal::Cmd::raw(cmd).draw(a.count, a.instances, base_vertex as u32, a.first_instance);
            hal::Cmd::raw(cmd).end_rendering();
        }
        bounds[1].imgs[i].2 = old;
        framegen::capture_alpha(cmd, &tg, layer_view, old);
        // (The pipeline stays bound; the descriptors and dynamic state are ours now.)
        self.dyncache = Default::default();
        static DRAWN: AtomicU64 = AtomicU64::new(0);
        if DRAWN.fetch_add(1, Ordering::Relaxed) == 0 {
            crate::info!("upscaler: frame generation: the output pass drawn again without the HUD at {}x{} ({:?})", t0.width, t0.height, t0.format);
        }
        true
    }

    /// The same for an indexed indirect draw whose arguments the CPU read
    /// (`tune cpu_args_base`): `index` is its first index's address and the
    /// index size, the others its arguments. Its indices must lie in the
    /// home the draw before bound (bound again at their offset).
    pub fn draw_repeat_cpu(&mut self, index: (u64, u32), count: u32, instances: u32, base_vertex: i32, first_instance: u32) -> bool {
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::Draw);
        let _detail = crate::gpu::timeline::detail("record: repeat draw");
        // (`skipvs` / `vslist`: every draw through the full path, which checks and counts them.)
        if diag_full_path() {
            return false;
        }
        let Some(mut r) = self.repeat.take() else { return false };
        if DEVICE_LOST.load(Ordering::Relaxed) || !self.recording || self.stopped || self.batch_count != r.batch || self.cmd_uses.get() != r.uses || self.rendering.is_none() || index.1 != r.index.1 || sync_mode() {
            return false;
        }
        if count == 0 || instances == 0 {
            // Nothing to draw (the full path's "no effect").
            DRAW_NOOP.fetch_add(1, Ordering::Relaxed);
            self.repeat = Some(r);
            return true;
        }
        // (A draw of absurd size dropped here too, as on the full path: `ABSURD_DRAW`.)
        if count as u64 * instances as u64 >= ABSURD_DRAW {
            if ABSURD_DROPPED.fetch_add(1, Ordering::Relaxed) < 16 {
                crate::warn!("gpu[{}]: a repeated draw of {count} x {instances} vertex invocations: dropped", self.name);
            }
            self.repeat = Some(r);
            return true;
        }
        let bytes = count as u64 * index.1 as u64;
        let laps = (!self.compute_cp && super::super::tune::cp_classes()).then(std::time::Instant::now);
        let ih = self.home_bind(index.0, bytes, false, HomeUse::Index);
        super::super::cp::idraw_part(3, laps);
        let Some(ih) = ih else { return false };
        if self.stopped || self.batch_count != r.batch || self.cmd_uses.get() != r.uses || ih.0 != r.index_buf {
            return false;
        }
        let cmd = self.slots[self.cur].cmd;
        {
            if ih.1 != r.index_off {
                let ty = if index.1 == 4 { hal::IndexType::U32 } else { hal::IndexType::U16 };
                hal::Cmd::raw(cmd).bind_index_buffer(ih.0, ih.1, ty);
                r.index_off = ih.1;
            }
            hal::Cmd::raw(cmd).draw_indexed(count, instances, 0, base_vertex, first_instance);
        }
        REPEAT_DRAWS.fetch_add(1, Ordering::Relaxed);
        DRAWN.fetch_add(1, Ordering::Relaxed);
        self.repeat = Some(r);
        true
    }

    /// Whether the draw just recorded can be repeated (`draw_repeat`).
    pub fn repeat_ready(&self) -> bool {
        self.repeat.is_some_and(|r| r.uses == self.cmd_uses.get() && r.batch == self.batch_count)
    }

    /// Ends the active rendering instance; its attachment writes become
    /// visible to later commands.
    #[track_caller]
    pub(super) fn end_rendering(&mut self) {
        if self.rendering.take().is_some() {
            self.hull_side = None;
            PASS_END_AT.set(Some(std::panic::Location::caller()));
            self.pair_ring_n = 0;
            hal::Cmd::raw(self.cmd()).end_rendering();
            self.ops[super::OP_PASS_ENDS] += 1;
            if super::super::tune::skip_barriers() & 1 == 0 {
                self.barrier();
            }
            self.barrier_wanted = false;
            self.dispatched = false;
        }
    }

    /// Ends the active rendering instance for a caller that records a full
    /// barrier next, before anything else touches memory: that barrier
    /// makes the attachment writes visible (`tune merge_barriers`; ending
    /// with a barrier of its own drained the GPU twice in a row).
    #[track_caller]
    pub(super) fn end_rendering_before_barrier(&mut self) {
        if !super::super::tune::merge_barriers() {
            self.end_rendering();
        } else if self.rendering.take().is_some() {
            self.hull_side = None;
            PASS_END_AT.set(Some(std::panic::Location::caller()));
            hal::Cmd::raw(self.cmd()).end_rendering();
            self.ops[super::OP_PASS_ENDS] += 1;
            MERGED_PASS_BARRIERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// `end_rendering_before_barrier`, then that barrier.
    #[track_caller]
    pub(super) fn end_rendering_then_barrier(&mut self) {
        self.end_rendering_before_barrier();
        self.barrier();
    }

    fn begin_rendering(&mut self, colors: [Option<Target>; MAX_RT], depth: Option<Target>, area: (u32, u32)) {
        let first = self.hull_side.as_ref().is_some_and(|s| s.uses == self.cmd_uses.get());
        self.since_draws = true;
        // (Its draws are asked one by one; the instance itself writes its targets alone.)
        self.unseen.recorded(super::unseen_draw([]));
        let n = colors.iter().rposition(Option::is_some).map(|i| i + 1).unwrap_or(0);
        let color_atts: Vec<Option<hal::ColorAttachment<hal::ImageView>>> = colors[..n].iter().map(|t| t.as_ref().map(|t| hal::ColorAttachment { view: t.view, load: hal::LoadOp::Load, clear: hal::ClearColor::Float([0.0; 4]) })).collect();
        let depth_att = depth.as_ref().map(|t| hal::DepthAttachment { view: t.view, load: hal::LoadOp::Load, clear_depth: 0.0, clear_stencil: 0, depth: t.format.aspects().contains(hal::Aspects::DEPTH), stencil: images::has_stencil(t.format) });
        let rd = hal::RenderingDesc { colors: &color_atts, depth: depth_att, area: hal::Rect { x: 0, y: 0, width: area.0, height: area.1 }, layers: colors.iter().chain([&depth]).flatten().map(|t| t.layers).min().unwrap_or(1) };
        super::note_vk(super::VK_RENDER_PASSES);
        hal::Cmd::raw(self.cmd()).begin_rendering(&rd);
        self.hull_side = self.hull_side.take().filter(|_| first).map(|s| super::HullSide { instance: true, ..s });
        self.rendering = Some(Rendering { colors, depth, area, written: Vec::new(), sampled: Vec::new(), ds_written: [false; 2], ds_sampled: [false; 2] });
    }

    /// The last full draw's results when this draw can take them over (a
    /// buffer-delta draw): right after it (nothing recorded between, the
    /// same batch) with its context state, translations, images and
    /// samplers, its targets still the rendering instance's, the image
    /// cache's lookups as then, no fast clear or reload pending for its
    /// images and its textures known unwritten. Err: why not (0: no such
    /// draw, `DELTA`'s refusals from 1).
    /// `DS_RUN_CENSUS` (`gpures::RUN_CENSUS`): this prepared draw against the run of its pair a
    /// GPU-resolved run on the mirror would make, and the chain walk an append needs, timed
    /// (with the reads the preparation just made warm in the caches: a floor).
    fn run_census_note(&mut self, vs: &Prepared, ps: &Prepared, continues: bool) {
        use super::super::gpures as g;
        use super::super::resident::PAGE;
        let c = &g::RUN_CENSUS;
        c[0].fetch_add(1, Ordering::Relaxed);
        let Some(d) = g::draw_decided(vs.addr, ps.addr) else {
            c[1].fetch_add(1, Ordering::Relaxed);
            RC_RUN.with(|r| *r.borrow_mut() = None);
            return;
        };
        c[2].fetch_add(1, Ordering::Relaxed);
        let st = [vs, ps];
        let mut roots = Vec::with_capacity(8);
        let mut user = Vec::with_capacity(8);
        let mut formats = Vec::with_capacity(8);
        for k in 0..2 {
            let dk = &d.stages[k];
            for &r in &dk.run_roots {
                roots.push(g::root_value(r, &st[k].user));
            }
            for j in 0..32 {
                if dk.run_user & (1u32 << j) != 0 {
                    user.push(st[k].user.get(j).copied().unwrap_or(0));
                }
            }
            for (i, res) in st[k].resources.iter().enumerate().take(64) {
                if dk.gpu_res & (1u64 << i) != 0 {
                    if let shaders::Resolved::Buffer(v) = res {
                        formats.push((v.format, v.dst_sel));
                    }
                }
            }
        }
        let pair = (vs.addr, ps.addr);
        let verdict = RC_RUN.with(|r| match r.borrow().as_ref() {
            Some(x) if continues && x.pair == pair && x.roots == roots && x.user == user => Some(x.formats == formats),
            _ => None,
        });
        let Some(same_formats) = verdict else {
            c[5].fetch_add(1, Ordering::Relaxed);
            RC_RUN.with(|r| *r.borrow_mut() = Some(RcRun { pair, roots, user, formats }));
            return;
        };
        c[if same_formats { 3 } else { 4 }].fetch_add(1, Ordering::Relaxed);
        // The walk of the per-item chains an append makes (`shaders::gpu_chain_ranges`).
        let specs: [rdna::translate::Spec; 2] = [0, 1].map(|k| {
            let mut s = st[k].tr.spec.clone();
            s.gpu_loads = d.stages[k].gpu_loads;
            s.gpu_res = d.stages[k].gpu_res;
            s
        });
        let (mut loads, mut bufs, mut reads) = (Vec::new(), Vec::new(), Vec::new());
        let t = crate::hostarch::cycles();
        let mut ok = true;
        for k in 0..2 {
            ok &= shaders::gpu_chain_ranges(st[k].addr, &st[k].tr.plan, &specs[k], &st[k].user, &mut loads, &mut bufs, &mut reads).is_ok();
        }
        let cycles = crate::hostarch::cycles().wrapping_sub(t);
        c[6].fetch_add(1, Ordering::Relaxed);
        c[7].fetch_add(cycles, Ordering::Relaxed);
        if !ok {
            c[11].fetch_add(1, Ordering::Relaxed);
        }
        c[8].fetch_add((loads.len() + bufs.len()) as u64, Ordering::Relaxed);
        c[10].fetch_add(loads.len() as u64, Ordering::Relaxed);
        // Which of them front end 2's mirror holds current as it stands (at most 16 pages each).
        let want = self.fe2_want(super::super::precache::epoch() as u32);
        let mut fine = 0u64;
        for &(a, n) in loads.iter().chain(bufs.iter()) {
            if a == 0 || n == 0 {
                continue;
            }
            let n = n.min(16 * PAGE);
            let (lo, hi) = (a & !(PAGE - 1), (a + n).next_multiple_of(PAGE));
            let in_arena = crate::engine::arena_allocated(a);
            if super::super::fe2::in_span(a, n) && super::super::fe2::quick_fine(lo, hi, want) {
                fine += 1;
                if in_arena {
                    c[15].fetch_add(1, Ordering::Relaxed);
                }
            } else if in_arena {
                // (Not current: inside the GPU arena's live frame allocations, which a pass
                // per title submission confined to them would make current, FINDINGS.md
                // 2026-11-09 night; above a MiB's high-water mark; elsewhere.)
                c[12].fetch_add(1, Ordering::Relaxed);
                g::census_stable(a, n, true);
            } else if crate::engine::alloc_entry_of(a >> 20) != 0 {
                c[13].fetch_add(1, Ordering::Relaxed);
            } else {
                c[14].fetch_add(1, Ordering::Relaxed);
                g::census_stable(a, n, false);
                // (By the engine allocator owning it, and whether front end 2 found a CPU
                // write to its page within the last 4 flips.)
                let o = crate::engine::owner(a) as usize;
                let w = super::super::fe2::wrote_flip(a) as u64;
                let hot = w != 0 && super::super::FRAMES.load(Ordering::Relaxed).saturating_sub(w - 1) < 4;
                g::RUN_CENSUS_OWNER[o][0].fetch_add(1, Ordering::Relaxed);
                g::RUN_CENSUS_OWNER[o][1].fetch_add(hot as u64, Ordering::Relaxed);
            }
        }
        c[9].fetch_add(fine, Ordering::Relaxed);
    }

    fn delta_holds(&self, at: Option<(u64, u64)>, keys: [u64; 2], sig: &[(u32, [u32; 8])], indexed: bool) -> Result<Fixed, usize> {
        let d = &self.delta;
        // (Programs at other addresses with the same translations count as the same: the
        // keys below are the translations'.)
        let same = self.draw_same || self.draw_same_ctx;
        let Some(f) = d.fixed.filter(|_| same && at == Some((self.batch_count, self.cmd_uses.get()))) else { return Err(0) };
        if !self.recording || sync_mode() || super::super::tune::race_checks() || TINY_ANY.load(Ordering::Relaxed) || !self.cpw_open.is_empty() {
            return Err(1);
        }
        if d.keys != keys || d.index != indexed {
            return Err(2);
        }
        if d.images[..] != *sig {
            return Err(3);
        }
        if images::LOOKUP_GEN.load(Ordering::Acquire) != f.lookup_gen {
            return Err(4);
        }
        if images::pending_hit(&d.used) || self.fixes_elsewhere(&d.used) {
            return Err(5);
        }
        if !d.textures.is_empty() {
            // Texture sync's memo (`sync_textures`) as it would find them.
            let tag = [self.own_gen, super::INFLIGHT.notes.load(Ordering::Acquire), super::super::FRAMES.load(Ordering::Relaxed)];
            if super::super::tune::tex_waits() == 0 || tag != self.tex_clean_tag || !d.textures.iter().all(|r| self.tex_clean.contains(r)) {
                return Err(6);
            }
        }
        if !self.rendering.as_ref().is_some_and(|r| r.colors == f.colors && r.depth == f.depth) {
            return Err(7);
        }
        Ok(f)
    }

    /// `delta_holds`, counted (`DELTA`).
    fn delta_check(&mut self, at: Option<(u64, u64)>, keys: [u64; 2], sig: &[(u32, [u32; 8])], indexed: bool) -> Option<Fixed> {
        let r = self.delta_holds(at, keys, sig, indexed);
        match r {
            Ok(_) => self.delta.count(1),
            Err(0) => return None,
            Err(k) => self.delta.count(1 + k),
        }
        self.delta.count(0);
        r.ok()
    }

    /// Records the draw; Ok(false) when it has no effect here.
    /// A resolve pass (CB_COLOR_CONTROL.MODE 3): the hardware averages colour target 0's samples
    /// into colour target 1 over the draw. MSAA targets render single-sampled here, so the
    /// resolve is a copy of target 0's image into target 1's (a blit when their formats differ),
    /// over the size they share.
    fn resolve_msaa(&mut self, cp: &Cp) -> Result<bool, String> {
        let (Some(src), Some(dst)) = (color_surface(cp, 0)?, color_surface(cp, 1)?) else {
            self.report("MSAA resolve without both colour targets (skipped)".into());
            return Ok(false);
        };
        if src.base == dst.base {
            return Ok(false);
        }
        if self.deferred {
            // (Image work in program order, as the block and depth copies.)
            self.stop("MSAA resolve");
            return Err(super::STOPPED.into());
        }
        let (s, d) = (images::target(&src)?, images::target(&dst)?);
        let keys = [s.key, d.key];
        self.resolve_fast_clears(&keys);
        self.resolve_overwrites(&keys);
        if self.stopped {
            return Err(super::STOPPED.into());
        }
        self.xq_image_work();
        self.begin();
        self.end_rendering_then_barrier();
        let (w, h) = (s.width.min(d.width), s.height.min(d.height));
        let layers = |t: &Target, sf: &Surface| hal::ImageLayers { aspect_mask: hal::Aspects::COLOR, mip_level: sf.mip.min(t.key.levels - 1), base_array_layer: if t.key.ty3d { 0 } else { sf.slice.min(t.key.layers - 1) }, layer_count: 1 };
        let (ss, ds) = (layers(&s, &src), layers(&d, &dst));
        let cmd = self.cmd();
        if s.key.samples > 1 {
            // A multisampled target (`tune msaa_real`): resolved, its samples averaged as the
            // hardware's resolve does, into a single-sampled target of its format; others are
            // left (counted).
            #[cfg(gpu_vulkan)]
            if d.key.samples == 1 && s.key.format == d.key.format {
                use ash::vk;
                let sub = |l: hal::ImageLayers| vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: l.mip_level, base_array_layer: l.base_array_layer, layer_count: 1 };
                let region = vk::ImageResolve { src_subresource: sub(ss), src_offset: vk::Offset3D::default(), dst_subresource: sub(ds), dst_offset: vk::Offset3D::default(), extent: vk::Extent3D { width: w, height: h, depth: 1 } };
                crate::gpu::vk::defer::resolve_image(cmd, s.image, vk::ImageLayout::GENERAL, d.image, vk::ImageLayout::GENERAL, &[region]);
                MS_RESOLVES[0].fetch_add(1, Ordering::Relaxed);
            } else {
                MS_RESOLVES[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(not(gpu_vulkan))]
            MS_RESOLVES[1].fetch_add(1, Ordering::Relaxed);
        } else if s.key.format == d.key.format && s.format == d.format {
            let region = hal::ImageCopy { src_subresource: ss, src_offset: hal::Offset3D::default(), dst_subresource: ds, dst_offset: hal::Offset3D::default(), extent: hal::Extent3D { width: w, height: h, depth: 1 } };
            hal::Cmd::raw(cmd).copy_image(s.image, hal::Layout::General, d.image, hal::Layout::General, &[region]);
        } else {
            let end = hal::Offset3D { x: w as i32, y: h as i32, z: 1 };
            let region = hal::ImageBlit { src_subresource: ss, src_offsets: [hal::Offset3D::default(), end], dst_subresource: ds, dst_offsets: [hal::Offset3D::default(), end] };
            hal::Cmd::raw(cmd).blit_image(s.image, hal::Layout::General, d.image, hal::Layout::General, &[region], hal::Filter::Nearest);
        }
        self.barrier();
        if d.used.stamp_drawn(super::super::FRAMES.load(Ordering::Relaxed)) {
            images::drawn_again(&d.key);
        }
        MSAA_RESOLVES.fetch_add(1, Ordering::Relaxed);
        static SEEN: std::sync::Once = std::sync::Once::new();
        SEEN.call_once(|| crate::info!("MSAA resolve: {:#x} into {:#x} ({w}x{h}, copied: targets render single-sampled)", src.base, dst.base));
        Ok(true)
    }

    /// A decompression pass from one depth surface into another (`depth_copy_surfaces`): the
    /// first one's image copied into the second's, over the draw's scissor.
    fn copy_depth(&mut self, cp: &Cp, src: &Surface, dst: &Surface) -> Result<bool, String> {
        if self.deferred {
            // (Image work in program order, as the resolves.)
            self.stop("depth copy pass");
            return Err(super::STOPPED.into());
        }
        if src.planes[0].is_some_and(|p| p.elem_log2 == 1) && images::has_stencil(src.format) {
            images::note_depth16(dst.base, true);
        }
        let (s, d) = (images::target(src)?, images::target(dst)?);
        if s.key.format != d.key.format || s.key.samples != d.key.samples {
            self.report(format!("depth copy pass between {:?} and {:?} images (skipped)", s.key.format, d.key.format));
            return Ok(false);
        }
        let (x0, y0, x1, y1) = scissor(cp, (s.width.min(d.width), s.height.min(d.height)));
        if x1 <= x0 || y1 <= y0 {
            return Ok(false);
        }
        let keys = [s.key, d.key];
        self.resolve_fast_clears(&keys);
        self.resolve_overwrites(&keys);
        if self.stopped {
            return Err(super::STOPPED.into());
        }
        self.xq_image_work();
        self.begin();
        self.end_rendering_then_barrier();
        let layer = |t: &Target, sf: &Surface| hal::ImageLayers { aspect_mask: images::aspects(t.key.format), mip_level: sf.mip.min(t.key.levels - 1), base_array_layer: sf.slice.min(t.key.layers - 1), layer_count: 1 };
        let at = hal::Offset3D { x: x0, y: y0, z: 0 };
        let region = hal::ImageCopy { src_subresource: layer(&s, src), src_offset: at, dst_subresource: layer(&d, dst), dst_offset: at, extent: hal::Extent3D { width: (x1 - x0) as u32, height: (y1 - y0) as u32, depth: 1 } };
        hal::Cmd::raw(self.cmd()).copy_image(s.image, hal::Layout::General, d.image, hal::Layout::General, &[region]);
        self.barrier();
        if d.used.stamp_drawn(super::super::FRAMES.load(Ordering::Relaxed)) {
            images::drawn_again(&d.key);
        }
        if dst.stencil_base != 0 {
            d.used.stamp_stencil();
        }
        static SEEN: std::sync::Once = std::sync::Once::new();
        SEEN.call_once(|| crate::info!("depth copy pass: {:#x} into {:#x} ({}x{} {:?})", src.base, dst.base, x1 - x0, y1 - y0, s.key.format));
        Ok(true)
    }

    /// Metadata passes draw no geometry, but an otherwise unseen target must take the clear
    /// left in its metadata. Resolving only that target's pending work preserves later output.
    fn eliminate_fast_clears(&mut self, cp: &Cp) -> Result<(), String> {
        let mask = ctx_reg(cp, 0x28238);
        for i in (0..MAX_RT as u32).filter(|i| mask >> (4 * i) & 0xf != 0) {
            let Ok(Some(surface)) = color_surface(cp, i) else { continue };
            if surface.meta == 0 { continue; }
            let key = match images::with(|im| im.bound_with(&surface)) {
                Some(key) => key,
                None => {
                    ELIMINATES[0].fetch_add(1, Ordering::Relaxed);
                    match images::target(&surface) {
                        Ok(target) => target.key,
                        Err(e) if self.stopped => return Err(e),
                        Err(_) => continue,
                    }
                }
            };
            self.claim_meta(key, surface.meta, surface.clear);
            if self.stopped { return Err(super::STOPPED.into()); }
            let (pending, known) = images::with(|im| (im.clears_pending(&[key]), im.clears_known(&[key])));
            let known = known && self.held_clears.get(&key).is_none_or(|p| p.1.is_some());
            if self.held_hit(&[key]) || self.held_clears.contains_key(&key) || pending {
                ELIMINATES[1].fetch_add(1, Ordering::Relaxed);
                if !known { ELIMINATES[2].fetch_add(1, Ordering::Relaxed); }
                super::RESOLVE_SITE.with(|s| s.set("eliminate"));
                self.resolve_fast_clears(&[key]);
            }
            if self.stopped { return Err(super::STOPPED.into()); }
        }
        Ok(())
    }

    fn draw_inner(&mut self, cp: &Cp, a: &DrawArgs, fg_hudless: bool) -> Result<bool, String> {
        let mut fg_done = false;
        let r = self.draw_prepare(cp, a, fg_hudless, &mut fg_done);
        #[cfg(gpu_vulkan)]
        if r.as_ref().is_err_and(|e| e == super::super::rtimages::PREPARE_LEGACY) {
            // The refusal is returned by image binding, before this command's draw,
            // depth/stencil/blending, or write notes. Rebuild its preparation once.
            // A separately issued HUDless composite is preserved across this retry.
            self.delta.at = None; self.draw_same = false; self.bind_reuse = None; self.bind_only = None;
            for b in std::mem::take(&mut self.draw_bounds) { self.recycle(b); }
            return self.draw_prepare(cp, a, fg_hudless, &mut fg_done);
        }
        r
    }

    fn draw_prepare(&mut self, cp: &Cp, a: &DrawArgs, fg_hudless: bool, fg_done: &mut bool) -> Result<bool, String> {
        self.fe2_min_want = u32::MAX;
        let mut read_from = super::done_seq();
        let delta_at = self.delta.at.take();
        if a.count == 0 || a.instances == 0 {
            #[cfg(unix)]
            if fg_hudless { crate::gpu::framegen::note("HUDless skip: zero draw count", format_args!("count {} instances {} cb_target {:#x} cb_shader {:#x}", a.count, a.instances, ctx_reg(cp, 0x28238), ctx_reg(cp, 0x2823c))); }
            return Ok(false);
        }
        // A draw of absurd size is logged (the first 16 a boot): 2026-11-06,
        // a 6 s frame at Phalanx's door had the GPU busy throughout on
        // ~20-draw worker batches of 385-487 ms each, unexplained.
        let vertices = known_vertices(a);
        if vertices >= huge_draw() || draw_log_ps().is_some_and(|ps| ps == ps_addr(cp)) {
            self.note_huge_draw(cp, a);
            if vertices >= ABSURD_DRAW {
                ABSURD_DROPPED.fetch_add(1, Ordering::Relaxed);
                #[cfg(unix)]
                if fg_hudless { crate::gpu::framegen::note("HUDless skip: absurd draw dropped", format_args!("count {} instances {} cb_target {:#x} cb_shader {:#x}", a.count, a.instances, ctx_reg(cp, 0x28238), ctx_reg(cp, 0x2823c))); }
                return Ok(false);
            }
        }
        if self.batch_disp.len() < super::batch_disp_max() {
            self.batch_disp.push(super::DispNote {
                cs: ps_addr(cp),
                groups: [a.count, a.instances, a.first_instance],
                local: [ctx_reg(cp, 0x28030), ctx_reg(cp, 0x28034), ctx_reg(cp, 0x2843c)],
                indirect: None,
                packet: cp.packet_addr(),
                user: [shaders::ngg_addr(cp) as u32, (shaders::ngg_addr(cp) >> 32) as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                draw: true,
                at: self.batch_shaders.len() as u32,
            });
        }
        // Phase times (DS_PROFILE_GPU only: a clock read costs ~20 ns).
        let t0 = super::profiling().then(std::time::Instant::now);
        let since = |t0: Option<std::time::Instant>| t0.map_or(std::time::Duration::ZERO, |t| t.elapsed());
        let kind = if self.deferred { 2 } else if cp.in_parallel_run() { 1 } else { 0 };
        let first = self.batch_shaders.is_empty();
        super::super::fe2::set_first_command(first);
        let mut lap = super::Laps::for_draw(kind, first);
        let reg = |r: u32| ctx_reg(cp, r);
        // CB_COLOR_CONTROL.MODE: 0 color disabled, 1 normal; others are
        // metadata passes (fast-clear eliminate, FMASK/DCC decompress, resolve)
        // that draw no geometry here; their targets' pending clears are still due.
        let cb_mode = (reg(0x28808) >> 4) & 7;
        if cb_mode > 1 {
            if cb_mode == 3 {
                return self.resolve_msaa(cp);
            }
            #[cfg(unix)]
            if fg_hudless { crate::gpu::framegen::note("HUDless skip: metadata CB mode", format_args!("count {} instances {} cb_target {:#x} cb_shader {:#x}", a.count, a.instances, ctx_reg(cp, 0x28238), ctx_reg(cp, 0x2823c))); }
            self.eliminate_fast_clears(cp)?;
            return Ok(false);
        }
        let clip = reg(0x28810);
        if clip & (1 << 22) != 0 {
            #[cfg(unix)]
            if fg_hudless { crate::gpu::framegen::note("HUDless skip: rasterization disabled", format_args!("count {} instances {} cb_target {:#x} cb_shader {:#x}", a.count, a.instances, ctx_reg(cp, 0x28238), ctx_reg(cp, 0x2823c))); }
            return Ok(false); // DX_RASTERIZATION_KILL
        }
        if let Some((src, dst)) = depth_copy_surfaces(cp) {
            return self.copy_depth(cp, &src, &dst);
        }
        if VS_LIST_ON.load(Ordering::Relaxed) {
            note_vs(super::super::shaders::ngg_addr(cp), a.count as u64 * (a.instances as u64).max(1));
        }
        if SKIP_VS_ANY.load(Ordering::Relaxed) && SKIP_VS.lock().as_ref().is_some_and(|s| s.contains(&super::super::shaders::ngg_addr(cp))) {
            return Err("vertex shader on the skip list (diagnosis)".into());
        }
        let prim = cp.reg(Space::Uc, 0x242) & 0x3F;
        let (topology, class, rect) = match prim {
            1 => (hal::Topology::PointList, 0u8, false),
            2 => (hal::Topology::LineList, 1, false),
            3 => (hal::Topology::LineStrip, 1, false),
            4 => (hal::Topology::TriangleList, 2, false),
            // DI_PT_POLYGON (0x15): a convex polygon, filled as the fan of its first vertex.
            5 | 0x15 => (hal::Topology::TriangleFan, 2, false),
            6 => (hal::Topology::TriangleStrip, 2, false),
            // Agc rect list (7, see PROVENANCE) and the hardware RECTLIST.
            7 | 0x11 => (hal::Topology::TriangleList, 2, true),
            p => return Err(format!("primitive type {p:#x} not supported (shader stages {:#x}, vs {:#x}; draw skipped)", reg(0x28B54), super::super::shaders::ngg_addr(cp))),
        };
        let aa = reg(0x28BE0);
        if aa & 7 != 0 {
            self.report(format!("MSAA ({} samples) rendered single-sampled", 1 << (aa & 7)));
        }
        // Shader stages.
        // (None where the hardware would not run it, whatever program its registers hold.)
        let ps_addr = shaders::ps_addr_run(cp);
        #[cfg(unix)]
        let fg_composite = crate::gpu::framegen::composite(ps_addr);
        #[cfg(windows)]
        let fg_composite = { let _ = fg_hudless; false };
        if fg_composite && self.held { self.stop("frame generation pre-UI snapshot"); return Err(super::STOPPED.into()); }
        #[cfg(unix)]
        if fg_composite && !fg_hudless && !*fg_done {
            // The final SDR shader reads the scene AND the UI and applies gamma. With
            // a transparent UI input it writes the exact HUDless display colour. The
            // real draw below overwrites the temporary output in the same command order.
            // Never interpolate stale display-buffer contents from before the composite.
            match self.draw_inner(cp, a, true) {
                Ok(true) => {},
                Ok(false) => crate::gpu::framegen::note("HUDless draw skipped", "composite had no effect"),
                Err(e) if e == super::STOPPED => return Err(e),
                Err(e) => crate::gpu::framegen::note("HUDless draw failed", e),
            }
        }

        *fg_done = true;

        // Stages prepared ahead by the workers (`gpu::ahead`) when they still
        // hold, else here. A draw whose arguments the GPU reads takes the
        // start instance on the GPU (prepared here).
        // The start instance from gl_BaseInstance: arguments the GPU reads,
        // or CPU-read ones drawn with it as Vulkan's first instance.
        let base_slot = a.base_inst;
        // Batched draws: a GPU-resolved pair's stages are translated batched
        // and its draws recorded as runs of a multi-draw (`DrawRun`). Rect
        // lists (a geometry stage) and draws whose arguments the GPU reads
        // stay as they are.
        let vs_addr = shaders::ngg_addr(cp);
        // GPU-resolved draws (`gpures`, stage G4): a pair whose per-item
        // chains the shaders resolve runs batched, its draws after a run's
        // first appended with their user data alone (no preparation).
        let direct = !fg_composite && a.gpu.is_none() && ps_addr != 0 && !rect && self.recording && !sync_mode();
        // A mesh stage (`Spec::ngg_mesh`) takes point lists drawn without indices, a joined
        // geometry stage's lists with them too (`mesh_draws`), and the triangles of a program that
        // culls them (`shaders::culls_primitives`; not of a joined pair, whose primitives its
        // geometry half makes); other draws of the program prepare it as a vertex stage, every
        // time it is prepared for this draw (prepared again as a mesh stage below, indexed
        // triangles ran as points and hung the GPU).
        let merged_lines = shaders::merged_lines(cp, prim);
        let fused = merged_lines || shaders::draws_fused(cp);
        let tri_mesh = !fused && matches!(prim, 4..=6) && shaders::culls_primitives(vs_addr);
        let mesh_draw = hal::caps().mesh_shader && (tri_mesh || mesh_draws(prim, fused, a.index.is_some(), a.gpu.is_some()));
        let merged_lines = merged_lines_for_draw(merged_lines, mesh_draw);
        let buffer_source = if let Some(at) = a.gpu.filter(|&at| self.buffer_args_for(at)) {
            if mesh_draw || fg_composite { return Err(NEEDS_CPU_ARGS.into()); }
            Some(self.buffer_args_source(at).ok_or(NEEDS_CPU_ARGS)?)
        } else { None };
        if cfg!(gpu_metal) && mesh_draw && !tri_mesh && a.base_inst.is_some() {
            // (The start instance in its register: only a subgroup of triangles is given it.)
            shaders::note_cpu_args_program(vs_addr);
            return Err(NEEDS_CPU_ARGS.into());
        }
        let direct = direct && !tri_mesh;
        let mut gpu_pair = if direct && matches!(super::super::tune::gpu_chains(), 1 | 3) && hal::caps().draw_indirect_count && hal::caps().device_addresses { super::super::gpures::draw_decided(vs_addr, ps_addr) } else { None };
        if gpu_pair.is_some() && self.draw_same {
            if let Some(drawn) = self.draw_gpu_append(cp, a, vs_addr, ps_addr)? {
                return Ok(drawn);
            }
        }
        let mut batched = direct && gpu_pair.is_some();
        let mut batched_guard = shaders::batched_draw(batched);
        let gpu_masks = gpu_pair.as_ref().filter(|_| batched).map(|d| [(d.stages[0].gpu_loads, d.stages[0].gpu_res), (d.stages[1].gpu_loads, d.stages[1].gpu_res)]);
        let masks_guard = shaders::gpu_draw_masks(gpu_masks);
        if !mesh_draw && shaders::geometry_stage(reg(0x28B54)) {
            // (Its front half is drawn alone: nothing right comes of it.)
            static OTHER: AtomicU64 = AtomicU64::new(0);
            let n = OTHER.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                crate::warn!("gpu[{}]: geometry stage not run: vs {:#x} prim {prim} indexed {} fused {fused} ({n} draws so far)", self.name, shaders::ngg_addr_of(cp), a.index.is_some());
            }
        }
        let prep_vs = |cp: &Cp| {
            let prep = || match base_slot {
                Some(s) => shaders::with_base_instance(s, || shaders::prepare_ngg(cp)),
                None => shaders::prepare_ngg(cp),
            };
            if tri_mesh { shaders::with_triangles(prep) } else if merged_lines { shaders::with_merged_lines(prep) } else if mesh_draw { prep() } else { shaders::without_mesh(prep) }
        };
        let [pre_vs, pre_ps] = cp.take_ahead();
        // (Nor for a pass of a tessellated draw: its spec is the pass's, `shaders::with_tess_pass`.)
        let pre_vs = if base_slot.is_some() || batched || shaders::tess_pass() != 0 { None } else { pre_vs };
        let pre_ps = if batched { None } else { pre_ps };
        // (Diagnosis: the replay memo, `tune prep_memo`.)
        let memo = super::super::tune::prep_memo();
        let memo = memo != 0 && super::super::replay::replaying() && (memo == 2 || cp.is_main_gfx()) && shaders::tess_pass() == 0;
        let memo_extra = base_slot.map_or(0, |s| s as u64 + 1) | (batched as u64) << 32;
        #[cfg(gpu_metal)]
        let stage_keys = cp.draw_stage_keys().filter(|_| {
            // (Not a tessellation pass: its parameters may be outside the registers keyed on.)
            !batched && !memo && !fg_composite && !super::super::fe2::on() && shaders::tess_pass() == 0
                && (!shaders::gpu_perdraw() || base_slot.is_none())
                && super::super::tune::buffer_delta() != 2 && !self.held && !super::super::replay::replaying()
        }).and_then(|keys| shaders::draw_cache_gens(vs_addr).map(|generations| (keys, generations))).map(|(keys, generations)| {
            [
                StageCacheKey { registers: keys[0], generations, base_instance: base_slot, mesh: mesh_draw as u8 + tri_mesh as u8 + 2 * merged_lines as u8 },
                StageCacheKey { registers: keys[1], generations, base_instance: None, mesh: 0 },
            ]
        });
        let prepare_vs = |pre_vs: Option<std::sync::Arc<crate::gpu::ahead::Slot>>| match pre_vs.and_then(|s| crate::gpu::ahead::take(&s, cp, true)) {
            Some(p) => Ok(p),
            None if memo => shaders::prep_memo(shaders::prep_memo_key(shaders::StageKind::Vertex, cp.packet_addr(), cp, memo_extra), || prep_vs(cp)),
            None => prep_vs(cp),
        };
        #[cfg(gpu_metal)]
        let mut vs = match stage_keys {
            Some(keys) => self.draw_stage_cache[0].prepare(keys[0], cp, shaders::StageKind::Vertex, pre_vs, |regs| {
                let prepare = || match base_slot {
                    Some(slot) => shaders::with_base_instance(slot, || shaders::prepare_ngg(regs)),
                    None => shaders::prepare_ngg(regs),
                };
                if tri_mesh { shaders::with_triangles(prepare) } else if merged_lines { shaders::with_merged_lines(prepare) } else if mesh_draw { prepare() } else { shaders::without_mesh(prepare) }
            }, prep_vs)?,
            None => prepare_vs(pre_vs)?,
        };
        #[cfg(not(gpu_metal))]
        let mut vs = prepare_vs(pre_vs)?;
        // (One prepared ahead does not know the draw.)
        let of_tris = vs.tr.spec.ngg_mesh.then(|| vs.tr.spec.cs_local_size[0] == rdna::translate::mesh::NGG_TRI_THREADS);
        if of_tris.map_or(tri_mesh || fused && mesh_draw, |t| !mesh_draw || t != tri_mesh || merged_lines && vs.tr.spec.fused_back == 0) {
            vs = prep_vs(cp)?;
        }
        // (Which titles have such draws, and that none of them runs without its triangles: a domain
        // pass that is no mesh stage gives its geometry half none.)
        if fused && mesh_draw && shaders::tess_pass() != 0 {
            static SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
            let whole = vs.tr.spec.ngg_mesh;
            let n = SEEN[whole as usize].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 2 || n.is_power_of_two() {
                if whole {
                    crate::info!("gpu[{}]: tessellated draw with a geometry stage, as a mesh stage: vs {:#x} ({n} so far)", self.name, vs.addr);
                } else {
                    crate::warn!("gpu[{}]: geometry stage of a tessellated draw without its triangles: vs {:#x} ({n} so far; `DS_TESS_GS`)", self.name, vs.addr);
                }
            }
        }
        if buffer_source.is_some() && vs.tr.spec.ngg_mesh {
            return Err(NEEDS_CPU_ARGS.into());
        }
        if vs.tr.spec.ngg_mesh {
            note_mesh_most(cp, vs.addr);
        }
        if let Some(slot) = base_slot {
            if shaders::uses_user_word(&vs, slot) {
                shaders::note_cpu_args_program(vs.addr);
                return Err(NEEDS_CPU_ARGS.into());
            }
        }
        lap.mark(0);
        // A pixel stage that reads no memory (the depth-only items' usual one: no user data,
        // resources or loads): the last one prepared under these context registers and
        // pixel program registers (`Cp::ps_epoch`) and tunables is this draw's too. (`tune
        // buffer_delta` 2: prepared anyway and compared.)
        let tune_gen = super::super::tune::generation();
        #[cfg(gpu_metal)]
        let cache_ps = stage_keys.map(|keys| keys[1]);
        let taken = if ps_addr != 0 && !batched && !memo {
            self.empty_ps.as_ref().filter(|(e, g, p)| *e == self.ps_epoch && *g == tune_gen && p.addr == ps_addr).map(|(_, _, p)| p.clone())
        } else {
            None
        };
        let (taken, compare) = if super::super::tune::buffer_delta() == 2 { (None, taken) } else { (taken, None) };
        let ps_taken = taken.is_some();
        let mut ps = if ps_addr != 0 {
            match taken {
                #[cfg(gpu_metal)]
                None if cache_ps.is_some() => Some(self.draw_stage_cache[1].prepare(
                    cache_ps.unwrap(), cp, shaders::StageKind::Pixel, pre_ps, |regs| shaders::prepare_ps(regs), |cp| shaders::prepare_ps(cp),
                )?),
                Some(p) => {
                    if super::laps() {
                        EMPTY_PS[0].fetch_add(1, Ordering::Relaxed);
                    }
                    Some(p)
                }
                None => match pre_ps.and_then(|s| crate::gpu::ahead::take(&s, cp, true)) {
                    Some(p) => Some(p),
                    None if memo => Some(shaders::prep_memo(shaders::prep_memo_key(shaders::StageKind::Pixel, cp.packet_addr(), cp, memo_extra), || shaders::prepare_ps(cp))?),
                    None => Some(shaders::prepare_ps(cp)?),
                },
            }
        } else {
            None
        };
        if let (Some(old), Some(p)) = (&compare, &ps) {
            EMPTY_PS[1].fetch_add(1, Ordering::Relaxed);
            if !same_prepared(old, p) && EMPTY_PS[2].fetch_add(1, Ordering::Relaxed) < 8 {
                crate::warn!("gpu[{}]: a pixel stage taken from the draw before would differ from its preparation (ps {ps_addr:#x}, `tune buffer_delta` 2)", self.name);
            }
        }
        lap.mark(1);
        // Diagnosis (`skiprw <hex base>|off`, 2026-11-20): draws whose pixel stage writes the
        // image at that base left out (the G-buffer's in-place decals).
        let skip_rw = SKIP_RW.load(Ordering::Relaxed);
        if skip_rw != 0 {
            if let Some(p) = ps.as_ref() {
                if p.found.resources.iter().enumerate().any(|(i, r)| matches!(r, Resolved::Image(t) if t.base == skip_rw) && p.tr.plan.resources.get(i).is_some_and(|x| x.written)) {
                    // (The draw's ordinal among this flip's such draws: `skiprw <base> <lo> <hi>`
                    // leaves out only those in [lo, hi).)
                    let flip = crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed);
                    let n = {
                        let mut g = SKIP_RW_ORD.lock();
                        if g.0 != flip {
                            *g = (flip, 0);
                        }
                        g.1 += 1;
                        g.1 - 1
                    };
                    let (lo, hi) = *SKIP_RW_RANGE.lock();
                    if n >= lo && n < hi {
                        SKIP_RW_N.fetch_add(1, Ordering::Relaxed);
                        if hi - lo == 1 && SKIP_RW_SEEN.lock().insert((lo, p.addr)) {
                            let rec = p.found.resources.iter().find_map(|r| match r {
                                Resolved::Buffer(v) => Some(v.base),
                                _ => None,
                            });
                            crate::info!("skiprw: draw {n} of flip {}: ps {:#x} record {:x?}", flip + 1, p.addr, rec);
                        }
                        #[cfg(unix)]
                        if fg_hudless { crate::gpu::framegen::note("HUDless skip: diagnostic skiprw", format_args!("count {} instances {} cb_target {:#x} cb_shader {:#x}", a.count, a.instances, ctx_reg(cp, 0x28238), ctx_reg(cp, 0x2823c))); }
                        return Ok(false);
                    }
                }
            }
        }
        // Batched stages that cannot run batched (memory writes, the varying's
        // location taken): the pair is refused and the stages prepared again.
        if batched {
            let writes = vs.tr.plan.resources.iter().any(|r| r.written) || ps.as_ref().is_some_and(|p| p.tr.plan.resources.iter().any(|r| r.written));
            let why = if !vs.tr.out.batched || !ps.as_ref().is_some_and(|p| p.tr.out.batched) {
                Some("not translated batched")
            } else if writes {
                Some("a stage writes memory")
            } else if vs.tr.out.param_mask & (1 << rdna::translate::BATCH_VARYING) != 0 {
                Some("the vertex stage exports the varying's location")
            } else {
                None
            };
            if let Some(why) = why {
                if gpu_pair.take().is_some() {
                    super::super::gpures::refuse_draw((vs_addr, ps_addr), why);
                }
                batched = false;
                drop(batched_guard);
                batched_guard = shaders::batched_draw(false);
                vs = prep_vs(cp)?;
                ps = Some(shaders::prepare_ps(cp)?);
            }
        }
        // A GPU-resolved pair's draw recorded in full (a run's first): what
        // its per-item chains start from and reach goes into the page table,
        // and their data must be guest memory as the CPU path would bind it
        // (else the pair keeps CPU-resolved chains, this draw included).
        if let (true, Some(d)) = (batched, gpu_pair.as_ref()) {
            let p = ps.as_ref().unwrap();
            let mut why = None;
            // Front end 2 (stage F3): what the per-item chains read placed in
            // the mirror; else this draw resolves them on the CPU (the pair
            // stays GPU-resolved).
            let mut cpu_this = false;
            if super::super::fe2::on() {
                cpu_this = self.fe2_gpu_ranges(&vs.found, vs.addr, &vs.user).is_err() || self.fe2_gpu_ranges(&p.found, p.addr, &p.user).is_err();
                if cpu_this {
                    super::F3_PLACED[2].fetch_add(1, Ordering::Relaxed);
                }
            } else {
                for (k, st) in [&vs, p].into_iter().enumerate() {
                    if !super::gpu_pages_mapped(&d.stages[k].item_roots, &st.user) || !super::gpu_res_imported(&st.found, st.addr, st.tr.spec.gpu_res, &st.user) {
                        why = Some("its per-item chains reach memory that cannot be imported".to_string());
                    }
                }
                why = why.or_else(|| self.gpu_draw_check(&vs, p));
            }
            if why.is_some() || cpu_this {
                if let Some(why) = why {
                    super::super::gpures::refuse_draw((vs_addr, ps_addr), &why);
                }
                gpu_pair = None;
                batched = false;
                drop(batched_guard);
                batched_guard = shaders::batched_draw(false);
                vs = prep_vs(cp)?;
                ps = Some(shaders::prepare_ps(cp)?);
            }
        }
        // LOD statistics in rotation (`tune lod_late` >= 2): a pixel program
        // whose depth tests stay after the shader, prepared without them,
        // measures in one of its draws in N (prepared again with them); the
        // others carry their textures' recent measurements (`lodstats`).
        let lod_rotated = ps.as_ref().is_some_and(shaders::lod_rotated);
        let lod_measure = lod_rotated && super::super::lodstats::rotate(&ps.as_ref().unwrap().resources);
        if lod_measure {
            let p = shaders::with_lod_stats(|| shaders::prepare_ps(cp))?;
            super::super::lodstats::bound(&p.resources);
            ps = Some(p);
        }
        vs = shaders::ordinary_after_refusal(vs)?;
        ps = ps.map(shaders::ordinary_after_refusal).transpose()?;
        self.sync_readers = [vs.addr, ps.as_ref().map_or(0, |p| p.addr)];
        // (Again after a new preparation: pointers it found changed lead to other reads.)
        for _ in 0..super::SYNC_ROUNDS {
            // Each stage's reads in place (no combined copy per draw).
            let programs = [vs.addr, ps.as_ref().map_or(0, |p| p.addr)];
            let waited = self.sync_for_programs(programs, &vs.reads, SYNC_DRAW_READS) | ps.as_ref().is_some_and(|p| self.sync_for_programs(programs, &p.reads, SYNC_DRAW_READS));
            if self.stopped {
                return Err(super::STOPPED.into());
            }
            if waited {
                if let Some(c) = self.sync_culprit.take() {
                    let mut st: Vec<&Prepared> = vec![&vs];
                    if let Some(p) = &ps {
                        st.push(p);
                    }
                    super::explain_wait(&self.name, c, &st);
                }
                let same = shaders::words_unchanged(&vs) && ps.as_ref().is_none_or(shaders::words_unchanged);
                super::super::still::note(programs, same);
                super::READ_WAIT_WORDS[if same { 0 } else { 1 }].fetch_add(1, Ordering::Relaxed);
            } else if !super::read_early(read_from, &vs) && !ps.as_ref().is_some_and(|p| super::read_early(read_from, p)) {
                break;
            }
            #[cfg(gpu_metal)]
            if stage_keys.is_some() {
                self.draw_stage_cache.iter_mut().for_each(DrawStageCache::clear);
            }
            read_from = super::done_seq();
            vs = prep_vs(cp)?;
            ps = match ps_addr {
                0 => None,
                _ if lod_measure => Some(shaders::with_lod_stats(|| shaders::prepare_ps(cp))?),
                _ => Some(shaders::prepare_ps(cp)?),
            };
            if let Some(p) = ps.as_ref().filter(|_| lod_rotated) {
                match lod_measure {
                    true => super::super::lodstats::bound(&p.resources),
                    false => super::super::lodstats::carry(&p.resources),
                }
            }
        }
        drop(batched_guard);
        drop(masks_guard);
        if !ps_taken && !batched {
            self.empty_ps = match &ps {
                Some(p) if reads_nothing(p) && !lod_rotated => Some((self.ps_epoch, tune_gen, p.clone())),
                _ => None,
            };
        }
        lap.mark(2);
        #[cfg(gpu_metal)]
        if census_on() && crate::gpu::cpu_profile::active() {
            thread_local! {
                static LAST: std::cell::RefCell<[Option<Prepared>; 2]> = const { std::cell::RefCell::new([None, None]) };
            }
            LAST.with_borrow_mut(|last| {
                census_stage(&vs, &mut last[0]);
                if let Some(p) = &ps {
                    census_stage(p, &mut last[1]);
                }
            });
        }
        // (`DS_ITEM_CENSUS=1`: the draw's content for the lookup in the frame before.)
        if super::super::itemcensus::on() {
            super::super::itemcensus::note(pass_key(cp), &vs, ps.as_ref(), a.index.map(|i| i.0), a.count);
        }
        // (A GPU-resolved run's first draw: its steps apart, `DS_STEP_LAPS`.)
        let gpu_open = batched && gpu_pair.is_some();
        // Pairs not decided yet: learned from the draws the CPU resolves (also for the census of
        // GPU-resolved runs, `DS_RUN_CENSUS`, which only counts and prices).
        let run_census = super::super::gpures::census_on();
        if direct && gpu_pair.is_none() && (matches!(super::super::tune::gpu_chains(), 1 | 3) || run_census) {
            if let Some(p) = &ps {
                let continues = self.draw_same && (self.batch_count, self.cmd_uses.get()) == self.last_draw_end;
                super::super::gpures::observe_draw((vs.addr, p.addr), [(&vs.tr.plan, &vs.user[..]), (&p.tr.plan, &p.user[..])], continues);
                if run_census {
                    self.run_census_note(&vs, p, continues);
                }
            }
        }
        // Stage G4's census of draw runs (`DS_DRAW_CENSUS=1`): a sampled
        // draw's per-item buffers checked for data GPU work wrote.
        if super::super::drawcensus::on() {
            let pair = (vs.addr, ps.as_ref().map_or(0, |p| p.addr));
            let consecutive = self.draw_same && (self.batch_count, self.cmd_uses.get()) == self.last_draw_end;
            let mut stages: Vec<(&std::sync::Arc<rdna::analysis::Plan>, &[u32])> = vec![(&vs.tr.plan, &vs.user[..])];
            if let Some(p) = &ps {
                stages.push((&p.tr.plan, &p.user[..]));
            }
            if let Some(check) = super::super::drawcensus::observe(pair, &stages, consecutive, false) {
                let mut hit = false;
                for (st, idx) in [Some(&vs), ps.as_ref()].into_iter().flatten().zip(check) {
                    for i in idx {
                        if let Some(shaders::Resolved::Buffer(v)) = st.resources.get(i) {
                            let r = [(v.base, v.extent().max(4))];
                            hit |= super::super::homes::overlaps(v.base, v.extent().max(4)) || self.overlaps_pending(&r) || super::INFLIGHT.latest(&r).is_some() || super::CP_WRITES.latest(&r).is_some();
                        }
                    }
                }
                super::super::drawcensus::checked(pair, hit);
            }
        }
        // Measurement: what differs from the last draw of the same programs
        // on this executor (batching candidates; profiling only).
        if draw_stats() {
            let sig = draw_sig(&vs, ps.as_ref());
            // Consecutive: nothing recorded since the last full draw (repeats
            // record on its state) and the same context state.
            let consecutive = self.draw_same && (self.batch_count, self.cmd_uses.get()) == self.last_draw_end;
            let k = note_draw_diff(&mut self.last_draw_sig, sig, consecutive);
            // Batched-draw candidates (buffers differ): where their arguments
            // and indices are against the draw before.
            let here: (Option<u64>, Option<u64>) = (None, a.index.map(|i| i.0));
            if consecutive && k == 2 {
                let (args, index) = self.last_draw_where;
                let c = &BATCH_CANDS;
                match (here.0, args) {
                    (Some(x), Some(y)) if x == y + 20 => c[1].fetch_add(1, Ordering::Relaxed),
                    (Some(x), Some(y)) if x == y => c[2].fetch_add(1, Ordering::Relaxed),
                    (Some(_), _) => c[3].fetch_add(1, Ordering::Relaxed),
                    (None, _) => c[0].fetch_add(1, Ordering::Relaxed),
                };
                match (here.1, index) {
                    (Some(x), Some(y)) if x == y => c[4].fetch_add(1, Ordering::Relaxed),
                    (Some(x), Some(y)) if x.abs_diff(y) < 64 << 20 => c[5].fetch_add(1, Ordering::Relaxed),
                    (Some(_), _) => c[6].fetch_add(1, Ordering::Relaxed),
                    (None, _) => c[7].fetch_add(1, Ordering::Relaxed),
                };
            }
            self.last_draw_where = here;
            note_prep_repeat(&vs, ps.as_ref());
        }
        if let Some((lo, hi)) = view_census_range() {
            note_view_census(cp, lo, hi, &vs, ps.as_ref());
        }
        #[cfg(gpu_metal)]
        if shaders::gpu_vsharp() && !batched {
            self.resolve_draw_vsharp(&mut vs);
            if let Some(p) = &mut ps {
                self.resolve_draw_vsharp(p);
            }
        }
        let t_prep = since(t0);
        // Buffer-delta draws (`tune buffer_delta`, RENDERER.md): a draw right
        // after a full draw of the same programs, images and samplers with
        // the same context state takes over that draw's texture sync,
        // targets, pipeline, image hazards, rendering instance and dynamic
        // state (`delta_holds`); 2 runs the full path and compares.
        let delta_mode = super::super::tune::buffer_delta();
        let mut sig = std::mem::take(&mut self.delta_sig);
        let keys = [vs.tr.key, ps.as_ref().map_or(0, |p| p.tr.key)];
        let has_sig = !fg_composite && delta_mode != 0 && !batched && gpu_pair.is_none() && image_sig([Some(&vs), ps.as_ref()], &mut sig);
        let mut delta = if has_sig { self.delta_check(delta_at, keys, &sig, a.index.is_some()) } else { None };
        if delta.is_some() && self.held {
            // A held executor's reads and its own clears and reloads, as the
            // full path notes and checks them (`sync_textures`, `held_hit`).
            let used = std::mem::take(&mut self.delta.used);
            let hit = self.held_hit(&used);
            self.delta.used = used;
            if hit {
                delta = None;
                // (Taken back; a flush since added it: the shared count wraps back.)
                self.delta.counts[1] = self.delta.counts[1].wrapping_sub(1);
                self.delta.count(6);
            } else {
                let n = self.delta.textures.len();
                self.held_reads.extend_from_slice(&self.delta.textures);
                self.note_kinds(1, n);
            }
        }
        let expect = if delta_mode == 2 { delta.take() } else { None };
        if delta.is_none() {
            let mut textures = std::mem::take(&mut self.tex_scratch);
            textures.clear();
            super::texture_ranges_into(&vs, &mut textures);
            if let Some(p) = &ps {
                super::texture_ranges_into(p, &mut textures);
            }
            super::note_single_reads(&textures);
            let waited = self.sync_textures(&textures, SYNC_DRAW_TEXTURES);
            self.tex_scratch = textures;
            if waited && expect.is_some() {
                delta_mismatch(0, vs.addr, ps_addr);
            }
        }
        if self.stopped {
            return Err(super::STOPPED.into());
        }
        lap.mark(3);
        // Indices in a video-memory home (`homes`; one is made for indices
        // that GPU work wrote through a large binding) are bound from it and
        // read in order on the GPU; others are waited for if GPU work writes
        // them.
        let index_bytes = |size: u32| a.count as u64 * size as u64;
        let index_home = match a.index {
            Some((addr, size)) => {
                let bytes = index_bytes(size);
                let h = self.home_bind(addr, bytes, false, super::HomeUse::Index);
                if h.is_none() {
                    self.sync_for(&[(addr, bytes)], SYNC_DRAW_INDICES);
                }
                if self.stopped {
                    return Err(super::STOPPED.into());
                }
                h
            }
            None => None,
        };
        lap.mark(4);
        // A buffer-delta draw takes the last full draw's targets, pipeline
        // and hazard check (`delta_holds`).
        let was_delta = delta.is_some();
        self.census_kind = 1 + was_delta as u8;
        let (fixed, t_pipe) = match delta {
            Some(f) => {
                // (The targets' use stamps, as their lookups make.)
                let frame = crate::gpu::FRAMES.load(Ordering::Relaxed);
                for t in f.colors.iter().flatten().chain(f.depth.iter()) {
                    t.used.stamp(frame);
                }
                // (And the frames they were drawn into, `async_gfx`.)
                for t in f.colors.iter().flatten() {
                    if t.used.stamp_drawn(frame) {
                        images::drawn_again(&t.key);
                    }
                }
                if f.z_write || f.s_write || f.clear_z || f.clear_s {
                    if let Some(d) = &f.depth {
                        if d.used.stamp_drawn(frame) {
                            images::drawn_again(&d.key);
                        }
                        if f.s_write || f.clear_s {
                            d.used.stamp_stencil();
                        }
                    }
                }
                for k in 5..9 {
                    lap.mark(k);
                }
                (f, since(t0))
            }
            None => {
                // Arrays sampled with more layers than rendered so far. Before any target is looked
                // up: it may replace the image a target of this draw is in, which then would be
                // drawn into after it was dropped.
                match &ps {
                    Some(p) => self.grow_sampled_depth(&[&vs, p]),
                    None => self.grow_sampled_depth(&[&vs]),
                }
                if self.stopped {
                    return Err(super::STOPPED.into());
                }
                let lookup_gen = images::LOOKUP_GEN.load(Ordering::Acquire);
                // Color targets: enabled in CB_TARGET_MASK and CB_SHADER_MASK,
                // exported by the pixel shader with a non-zero export format.
                let mrt_mask = ps.as_ref().map(|p| p.tr.out.mrt_mask).unwrap_or(0);
                let col_format = target_formats(reg(0x28714), reg(0x2823C));
                note_packed_exports(reg(0x28714), reg(0x2823C));
                let target_mask = reg(0x28238) & reg(0x2823C);
                let mut colors: [Option<Target>; MAX_RT] = [None; MAX_RT];
                // Each colour target's metadata and clear words as bound now (`claim_meta`).
                let mut color_metas: [(u64, [u32; 2]); MAX_RT] = [(0, [0; 2]); MAX_RT];
                // CMASK targets: (metadata, width, height).
                let mut color_cmasks: [(u64, u32, u32); MAX_RT] = [(0, 0, 0); MAX_RT];
                let mut blend = [0u32; MAX_RT];
                let mut masks = [0u8; MAX_RT];
                // The vertices choose the layer (`translate::POS_LAYER`): every layer of the views.
                let layered = vs.tr.spec.ngg_mesh && vs.tr.spec.pos_xform & rdna::translate::POS_LAYER != 0;
                if cb_mode == 1 {
                    // The surfaces first: slots that bind slices of one array (the
                    // G-buffer: CB_COLOR_VIEW selects the slice, CB_COLOR_ATTRIB3
                    // gives no depth) need it with all their slices, or an image made
                    // for the first slot alone has one layer and the others clamp to
                    // it (the G-buffer made again after the title changed its display
                    // mode lost three of its four layers, FINDINGS.md 2026-10-21).
                    let mut surfs: [Option<Surface>; MAX_RT] = [None; MAX_RT];
                    for i in 0..MAX_RT as u32 {
                        let m = (target_mask >> (4 * i)) & 0xF;
                        if m == 0 || mrt_mask & (1 << i) == 0 || (col_format >> (4 * i)) & 0xF == 0 {
                            continue;
                        }
                        surfs[i as usize] = color_surface(cp, i)?;
                    }
                    for i in 0..MAX_RT {
                        let Some(s) = surfs[i] else { continue };
                        if s.ty3d {
                            continue;
                        }
                        let need = surfs.iter().flatten().filter(|o| o.base == s.base && !o.ty3d && (o.width, o.height) == (s.width, s.height)).map(|o| o.slice + 1).max().unwrap_or(1);
                        if let Some(x) = surfs[i].as_mut() {
                            x.layers = x.layers.max(need);
                        }
                    }
                    // A view of a later layer than the array's image has: grow it (after the
                    // work that used it), as depth arrays below. Before any slot's target is
                    // looked up: growing replaces the image.
                    for s in surfs.iter().flatten() {
                        let Some(old) = images::color_to_grow(s) else { continue };
                        self.end_rendering();
                        self.flush_for("array growth");
                        if self.stopped {
                            return Err(super::STOPPED.into());
                        }
                        images::with(|im| im.grow_layers(old, s.layers))?;
                    }
                    for i in 0..MAX_RT as u32 {
                        let m = (target_mask >> (4 * i)) & 0xF;
                        let Some(s) = surfs[i as usize] else { continue };
                        let t = if layered { images::target_layers(&s, view_layers(reg(0x28C60 + 0x3C * i + 0xC)))? } else { images::target(&s)? };
                        // A target this lookup made takes its first contents from its memory
                        // (`images::first_contents`).
                        images::first_contents(t.key, (reg(0x28EE0 + 4 * i) >> 14) & 0x1F, s.meta != 0 && !s.cmask);
                        if colors.iter().flatten().any(|c| c.view == t.view) {
                            self.report(format!("color target {:#x} bound to two MRT slots (second ignored)", s.base));
                            continue;
                        }
                        // Diagnosis (`DS_CB_DRAWS=<hex base>`): each program pair drawing to
                        // that colour target, once, with its draw's size.
                        if let Some(w) = cb_draws_watch().filter(|&w| w == s.base) {
                            static SEEN: parking_lot::Mutex<Vec<(u64, u64)>> = parking_lot::Mutex::new(Vec::new());
                            let key = (vs.addr, ps.as_ref().map_or(0, |p| p.addr));
                            let mut g = SEEN.lock();
                            if g.len() < 400 && !g.contains(&key) {
                                g.push(key);
                                crate::info!("cb draws {w:#x}: vs {:#x} ps {:#x} count {} instances {} depth_ctl {:#x}", key.0, key.1, a.count, a.instances, reg(0x28800));
                            }
                        }
                        colors[i as usize] = Some(t);
                        color_metas[i as usize] = (s.meta, s.clear);
                        if s.cmask {
                            color_cmasks[i as usize] = (s.meta, s.width, s.height);
                        }
                        blend[i as usize] = reg(0x28780 + 4 * i);
                        masks[i as usize] = images::cb_host_mask(reg(0x28C60 + 0x3C * i + 0x10), m as u8, blend[i as usize]);
                    }
                }
                // (Diagnosis: a colour target bound with another metadata than this thread's
                // draws last bound it with, `DS_TRACE_CLEARS`.)
                if images::trace_clears() {
                    for i in 0..MAX_RT {
                        if let Some(t) = &colors[i] {
                            let meta = color_metas[i].0;
                            let changed = BOUND_META.with(|m| m.borrow_mut().insert(t.key.base, meta) != Some(meta));
                            if changed {
                                crate::info!(
                                    "trace clears: draw binds {:#x} ({}x{}) as colour target {i} with metadata {meta:#x} (for flip {}, [{}] programs {:#x}/{:#x})",
                                    t.key.base,
                                    t.key.width,
                                    t.key.height,
                                    crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1,
                                    self.name,
                                    self.sync_readers[0],
                                    self.sync_readers[1]
                                );
                            }
                        }
                    }
                }
                lap.mark(5);
                // Depth/stencil.
                let dctl = reg(0x28800);
                let db_render = reg(0x28000);
                let dsurf = depth_surface(cp);
                let (has_z, has_s) = match &dsurf {
                    Some(s) => (images::aspects(s.format).contains(hal::Aspects::DEPTH) && reg(0x28040) & 3 != 0, images::has_stencil(s.format)),
                    None => (false, false),
                };
                let z_test = has_z && dctl & 2 != 0;
                let z_write = z_test && (dctl & 4 != 0 || ztest_always(ps.as_ref().map_or(0, |p| p.addr)) == Some(true));
                let s_test = has_s && dctl & 1 != 0;
                let sctl = reg(0x2842C);
                let refm = reg(0x28430);
                let refm_bf = reg(0x28434);
                // Diagnosis (`tune stencil_export 1`): draws whose pixel shader exports
                // the stencil test value (not translated: no stencil export on the
                // device) replace with 0 instead of the register's test value.
                let (refm, refm_bf) = if super::super::tune::stencil_export() == 1 && reg(0x2880C) & 2 != 0 { (refm & !0xFF, refm_bf & !0xFF) } else { (refm, refm_bf) };
                let s_write = s_test && (refm | refm_bf) & 0x00FF_0000 != 0 && sctl & 0xFF_FFFF != 0;
                if s_test {
                    note_stencil_gaps(ps.as_ref().map_or(0, |p| p.addr), dctl, sctl, refm, refm_bf, reg(0x2880C));
                }
                let clear_z = has_z && db_render & 1 != 0;
                let clear_s = has_s && db_render & 2 != 0;
                if z_test || s_test || clear_z || clear_s {
                    // A view of a later slice than the depth image has: grow it
                    // (after the work that used it) instead of a separate image.
                    let s = dsurf.as_ref().unwrap();
                    if let Some(old) = images::depth_to_grow(s.base, s.width, s.height, s.format, s.layers) {
                        self.end_rendering();
                        self.flush_for("depth growth");
                        if self.stopped {
                            return Err(super::STOPPED.into());
                        }
                        images::with(|im| im.grow_layers(old, s.layers))?;
                    }
                    // The same surface without a stencil plane so far: one image from here on.
                    if let Some(old) = images::depth_to_join(s) {
                        self.end_rendering();
                        self.flush_for("depth join");
                        if self.stopped {
                            return Err(super::STOPPED.into());
                        }
                        images::with(|im| im.join_depth(old, s))?;
                    }
                    // The same surface with another stencil buffer: its image has room for one.
                    if (s_test || clear_s) && !self.swap_stencil(s) {
                        return Err(super::STOPPED.into());
                    }
                }
                let depth = if z_test || s_test || clear_z || clear_s {
                    let s = dsurf.as_ref().unwrap();
                    Some(if layered { images::target_layers(s, s.layers.saturating_sub(s.slice))? } else { images::target(s)? })
                } else {
                    None
                };
                if draw_traces() {
                    trace_depth_attachment(vs.addr, ps.as_ref().map_or(0, |p| p.addr), &depth, z_write);
                }
                lap.mark(6);
                let mem_writes = vs.tr.plan.resources.iter().any(|r| r.written) || ps.as_ref().is_some_and(|p| p.tr.plan.resources.iter().any(|r| r.written));
                // A stencil test that never passes, on both faces, with nothing it stores: the
                // draw has no effect (`DS_NEVER_STENCIL=keep`: drawn as before, for A/B).
                // Madden 27's interface draws its masks' shapes so (stencil_ctl 0x3003, write
                // mask 0) between the ones that write them.
                let never = s_test
                    && dctl & (7 << 8) == 0
                    && (dctl & (1 << 7) == 0 || dctl & (7 << 20) == 0)
                    && !s_write
                    && !clear_z
                    && !clear_s
                    && !mem_writes
                    && !never_stencil_kept();
                if never {
                    NEVER_STENCIL_SKIPS.fetch_add(1, Ordering::Relaxed);
                    return Ok(false);
                }
                if colors.iter().all(Option::is_none) && !z_write && !s_write && !clear_z && !clear_s && !mem_writes {
                    #[cfg(unix)]
                    if fg_hudless { crate::gpu::framegen::note("HUDless skip: no writable attachments", format_args!("count {} instances {} cb_target {:#x} cb_shader {:#x}", a.count, a.instances, ctx_reg(cp, 0x28238), ctx_reg(cp, 0x2823c))); }
                    return Ok(false);
                }
                let attachless = colors.iter().all(Option::is_none) && depth.is_none();
                if attachless && !super::super::tune::attachless_draws() {
                    return Err("draw with only memory writes (no attachments) not supported yet (skipped)".into());
                }
                let mut area = (u32::MAX, u32::MAX);
                for t in colors.iter().flatten().chain(depth.iter()) {
                    area = (area.0.min(t.width), area.1.min(t.height));
                }
                if attachless {
                    // Memory side effects only: a rendering instance without
                    // attachments, shared by such draws; each draw's scissors (from
                    // its registers) limit what it rasterizes.
                    area = (ATTACHLESS_AREA, ATTACHLESS_AREA);
                    ATTACHLESS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                let (x0, y0, x1, y1) = scissor(cp, area);
                if x1 <= x0 || y1 <= y0 {
                    #[cfg(unix)]
                    if fg_hudless { crate::gpu::framegen::note("HUDless skip: empty scissor", format_args!("count {} instances {} cb_target {:#x} cb_shader {:#x}", a.count, a.instances, ctx_reg(cp, 0x28238), ctx_reg(cp, 0x2823c))); }
                    return Ok(false);
                }
                // Pipeline.
                let depth_clamp = depth_mode_of(clip, reg(0x2800C), hal::caps().viewport_clamp);
                let key = GfxKey {
                    vs: vs.tr.key,
                    ps: ps.as_ref().map(|p| p.tr.key).unwrap_or(0),
                    rect_gs: rect.then(|| rect_gs_mask(vs.tr.out.param_mask, ps.as_ref().map_or(0, |p| p.tr.out.in_mask))),
                    colors: colors.map(|c| c.map(|t| t.format.as_raw()).unwrap_or(hal::Format::UNDEFINED.as_raw())),
                    blend,
                    masks,
                    depth: depth.map(|d| d.format.as_raw()).unwrap_or(hal::Format::UNDEFINED.as_raw()),
                    topology_class: class,
                    depth_clamp,
                    fill: (if class == 2 { fill_of(ctx_reg(cp, 0x28814)) } else { 0 }) | ms_fill(cp, ps.is_some()),
                };
                let push_mode = match &ps {
                    Some(p) => super::push_fits(&[&vs, p]),
                    None => super::push_fits(&[&vs]),
                };
                // Consecutive draws mostly share their pipeline state: the key's
                // hash (also the persistent cache file's name, so its hasher stays)
                // is computed again only when the key changed on this thread.
                let hkey = {
                    let last = LAST_GFX_KEY.with(|c| c.get()).filter(|(k, _)| *k == key).map(|(_, h)| h);
                    let h = last.unwrap_or_else(|| {
                        let h = hash_gfx_key(&key);
                        LAST_GFX_KEY.with(|c| c.set(Some((key, h))));
                        h
                    });
                    super::push_key(h, push_mode)
                };
                let cached = gfx_pipe_use(hkey);
                let frame = crate::gpu::FRAMES.load(Ordering::Relaxed);
                // (Whether this draw makes its pipeline: `odd_formats` 2 counts it.)
                let mut made_here = false;
                let Pipe { pipeline, layout, set_layout, push } = match cached {
                    Some(x) => x,
                    None => {
                        // A first use. A draw that changes nothing lasting is
                        // left out while its pipeline is made in the
                        // background (`tune async_gfx`): no memory writes, no
                        // depth or stencil clear, and every target it writes
                        // one that draws wrote in 3 of the 4 frames before (a
                        // target drawn once, as a texture the title renders
                        // for later frames, waits).
                        // (A stored pipeline the inline helpers made within the budget.)
                        let mut inline_made: Option<Pipe> = None;
                        if super::super::tune::async_gfx() != 0 {
                            let per_frame = |t: &Target| t.used.drawn_before(frame) >= 3;
                            let why = if mem_writes {
                                Some(0)
                            } else if clear_z || clear_s {
                                Some(1)
                            } else if batched || gpu_pair.is_some() {
                                Some(4)
                            } else if !self.recording || sync_mode() || super::super::capture::capturing() || super::super::verify::enabled() || super::super::replay::replaying() {
                                Some(5)
                            } else if !colors.iter().flatten().all(per_frame) || ((z_write || s_write) && !depth.as_ref().is_some_and(per_frame)) {
                                Some(2)
                            } else {
                                None
                            };
                            // A pipeline the store holds is made here within the frame's
                            // budget (milliseconds; an object left out is missing from the
                            // frame).
                            let stored_inline = if why.is_none() && crate::gpu::pcache::stored_cheap('g', hkey) && !inline_late(hkey) {
                                let r = inline_ok(frame as u64);
                                if r.is_none() {
                                    INLINE_STATS[2].fetch_add(1, Ordering::Relaxed);
                                }
                                r
                            } else {
                                None
                            };
                            match why {
                                None if stored_inline.is_some() => {
                                    let (reserved, wait_ns) = stored_inline.unwrap();
                                    let t = std::time::Instant::now();
                                    let job = GfxJob { key, hkey, vs: (vs.tr.0.clone(), vs.addr), ps: ps.as_ref().map(|p| (p.tr.0.clone(), p.addr)), push_mode, stored: true, queued: t };
                                    let r = inline_make(job, wait_ns);
                                    inline_spent(frame as u64, reserved, t.elapsed().as_nanos() as u64);
                                    match r? {
                                        Some(p) => inline_made = Some(p),
                                        None => {
                                            ASYNC_GFX_STATS[0].fetch_add(1, Ordering::Relaxed);
                                            if lod_measure {
                                                if let Some(p) = &ps {
                                                    super::super::lodstats::carry(&p.resources);
                                                }
                                                ASYNC_GFX_WAITED[3].fetch_add(1, Ordering::Relaxed);
                                            }
                                            return Ok(false);
                                        }
                                    }
                                }
                                None => {
                                    if async_gfx_submit(&key, hkey, &vs, ps.as_ref(), push_mode) {
                                        // A draw that was to measure LOD statistics: its
                                        // textures report their recent measurements instead,
                                        // as the rotation's other draws do (`lodstats`).
                                        if lod_measure {
                                            if let Some(p) = &ps {
                                                super::super::lodstats::carry(&p.resources);
                                            }
                                            ASYNC_GFX_WAITED[3].fetch_add(1, Ordering::Relaxed);
                                        }
                                        #[cfg(unix)]
                                        if fg_hudless { crate::gpu::framegen::note("HUDless skip: pipeline compiling asynchronously", format_args!("count {} instances {} cb_target {:#x} cb_shader {:#x}", a.count, a.instances, ctx_reg(cp, 0x28238), ctx_reg(cp, 0x2823c))); }
                                        return Ok(false);
                                    }
                                }
                                Some(w) => {
                                    ASYNC_GFX_WAITED[w].fetch_add(1, Ordering::Relaxed);
                                    // The draws after this one: their pipelines queued
                                    // meanwhile (`Cp::prefetch_gfx`).
                                    if crate::gpu::compile::gfx_ahead() {
                                        cp.prefetch_gfx(&|a, n| self.writes_unfinished(a, n));
                                    }
                                }
                            }
                        }
                        // Waiting by default (`async_gfx` 0): the draws after this one queue
                        // their missing pipelines first, made in parallel while this one is.
                        if inline_made.is_none() && super::super::tune::async_gfx() == 0 && crate::gpu::compile::gfx_ahead() {
                            cp.prefetch_gfx(&|a, n| self.writes_unfinished(a, n));
                        }
                        let t = std::time::Instant::now();
                        let created = std::cell::Cell::new(inline_made.is_some());
                        let p = match inline_made {
                            Some(p) => p,
                            None => gfx_pipe_with(&key, hkey, (&**vs.tr, vs.addr), ps.as_ref().map(|p| (&**p.tr, p.addr)), push_mode, &created)?,
                        };
                        if compile_trace() {
                            crate::info!("first use: vs {:#x} ps {ps_addr:#x} key {hkey:#x} after {} ms{}", vs.addr, t.elapsed().as_millis(), if created.get() { "" } else { " (made by another thread)" });
                            if let Some(d) = ahead_gfx_diff(&key, &vs, ps.as_ref()) {
                                crate::info!("first use: vs {:#x} ps {ps_addr:#x} key {hkey:#x}: {d}", vs.addr);
                            }
                        }
                        made_here = created.get();
                        GFX_FIRST_USES[0].fetch_add(1, Ordering::Relaxed);
                        GFX_FIRST_USES[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        p
                    }
                };
                super::super::pipeuse::note_with(hkey, || super::super::precompile::used::graphics(hkey, (&vs.tr.0, vs.addr), ps.as_ref().map(|p| &p.tr.0), gfx_state(&key)));
                if super::super::tune::odd_formats() == 2 && (shaders::odd_formats(&vs.tr.spec.resources) || ps.as_ref().is_some_and(|p| shaders::odd_formats(&p.tr.spec.resources))) {
                    crate::gpu::compile::note_odd_draw(hkey, made_here);
                }
                let t_pipe = since(t0);
                lap.mark(7);
                // Profile: the step's parts by draw kind ([draws, grow ns, check
                // ns, pending, resolve ns]).
                let hz_t = profiling().then(std::time::Instant::now);
                let hz_t1 = hz_t.map(|_| std::time::Instant::now());
                // A fast clear pending on a bound target's metadata under another image is this
                // target's (`Exec::claim_meta`: the title reuses metadata blocks between targets).
                for (i, c) in colors.iter().enumerate() {
                    if let Some(t) = c {
                        self.claim_meta(t.key, color_metas[i].0, color_metas[i].1);
                    }
                }
                if let (Some(t), Some(s)) = (depth.as_ref(), dsurf.as_ref())
                    && t.key.layers == 1
                {
                    self.claim_meta(t.key, s.meta, s.clear);
                }
                if self.stopped {
                    return Err(super::STOPPED.into());
                }
                // The frames each target was drawn into (`async_gfx`). After the claims: a target that
                // counts as written since the block's fill is refused it (`Images::applied_fill`), and
                // a recorder that stopped there has written nothing.
                for t in colors.iter().flatten() {
                    if t.used.stamp_drawn(frame) {
                        images::drawn_again(&t.key);
                    }
                }
                if z_write || s_write || clear_z || clear_s {
                    if let Some(d) = &depth {
                        if d.used.stamp_drawn(frame) {
                            images::drawn_again(&d.key);
                        }
                        // (The stencil's own order: depth-only draws leave it, `stencil_written_last`.)
                        if s_write || clear_s {
                            d.used.stamp_stencil();
                        }
                    }
                }
                // Fast clears (metadata writes), reloads and block copies of the
                // attachments and textures.
                let mut used = std::mem::take(&mut self.keys_scratch);
                used.clear();
                used.extend(colors.iter().flatten().chain(depth.iter()).map(|t| t.key));
                let pending = super::super::tune::skip_steps() & 2 == 0
                    && match &ps {
                        Some(p) => super::image_hazards(&[&vs, p], &mut used),
                        None => super::image_hazards(&[&vs], &mut used),
                    };
                // A stencil feed due for the depth target counts only for a draw that uses its
                // stencil (DB_DEPTH_CONTROL.STENCIL_ENABLE) or clears it; others leave it due.
                let stencil_on = uses_stencil(reg(0x28800), reg(0x28000));
                // (With the switch off nothing takes a feed noted before: it must not count.)
                let feed_due = stencil_on
                    && super::super::tune::stencil_feed()
                    && images::STENCIL_DUE_N.load(Ordering::Relaxed) != 0
                    && depth.as_ref().is_some_and(|d| images::with(|im| im.stencil_feed_due(&d.key)));
                let pending = self.held_hit(&used) || pending || feed_due;
                if pending && expect.is_some() {
                    delta_mismatch(2, vs.addr, ps_addr);
                }
                let hz_t2 = hz_t.map(|_| std::time::Instant::now());
                if self.stopped {
                    return Err(super::STOPPED.into());
                }
                if pending {
                    super::RESOLVE_SITE.with(|s| s.set("draw"));
                    self.resolve_fast_clears(&used);
                    let targets: Vec<images::ImageKey> = colors.iter().flatten().chain(depth.iter()).map(|t| t.key).collect();
                    match &ps {
                        Some(p) => super::written_after_clears(&[&vs, p], &targets),
                        None => super::written_after_clears(&[&vs], &targets),
                    }
                    self.resolve_overwrites(&used);
                    self.sync_block_textures(&used);
                    self.sync_depth_views(&used);
                    if let Some(d) = depth.as_ref().filter(|d| stencil_on && images::has_stencil(d.key.format)) {
                        if clear_s {
                            // (A stencil clear by this draw comes after the view's write.)
                            if images::STENCIL_DUE_N.load(Ordering::Relaxed) != 0 {
                                images::with(|im| im.stencil_cleared(&d.key, false));
                            }
                        } else {
                            // DB_Z_INFO.NUM_SAMPLES [3:2]: log2 of the surface's samples.
                            let samples = 1u32 << ((reg(0x28040) >> 2) & 3);
                            self.feed_stencil(d, samples);
                        }
                    }
                    if self.stopped {
                        return Err(super::STOPPED.into());
                    }
                } else {
                    self.await_fixes(&used);
                }
                // After its fast clears: a CMASK target's metadata marks every quad drawn (the
                // image holds the clear colour itself, `record_fast_clears`).
                self.expand_cmasks(&color_cmasks);
                if super::super::images::htile_waits() && let Some(d) = &depth {
                    self.expand_htile(d.key);
                }
                if let (Some(t0), Some(t1), Some(t2)) = (hz_t, hz_t1, hz_t2) {
                    let h = &super::HAZARD_STEPS[kind];
                    h[0].fetch_add(1, Ordering::Relaxed);
                    h[1].fetch_add((t1 - t0).as_nanos() as u64, Ordering::Relaxed);
                    h[2].fetch_add((t2 - t1).as_nanos() as u64, Ordering::Relaxed);
                    h[3].fetch_add(pending as u64, Ordering::Relaxed);
                    h[4].fetch_add(t2.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                self.keys_scratch = used;
                lap.mark(8);
                let f = Fixed { colors, depth, area, scissor: (x0, y0, x1, y1), z_test, z_write, s_test, s_write, clear_z, clear_s, dctl, sctl, refm, refm_bf, pipe: Pipe { pipeline, layout, set_layout, push }, writes: mem_writes, hazard: pending, lookup_gen };
                if expect.is_some_and(|e| !f.same_as(&e)) {
                    delta_mismatch(1, vs.addr, ps_addr);
                }
                (f, t_pipe)
            }
        };
        let Fixed { colors, depth, area, scissor: (x0, y0, x1, y1), z_test, z_write, s_test, s_write, clear_z, clear_s, dctl, sctl, refm, refm_bf, pipe: Pipe { pipeline, layout, set_layout, push }, .. } = fixed;
        // Resources.
        match &ps {
            Some(p) => self.reserve(&[&vs, p], push),
            None => self.reserve(&[&vs], push),
        }
        if self.stopped {
            return Err(super::STOPPED.into());
        }
        if hal::labels_on() {
            let l = format!("{} draw ps {:#x}", self.name, ps.as_ref().map_or(0, |p| p.addr));
            self.label(&l);
        }
        if let Some(h) = &index_home {
            // Kept until the batch that draws completes (once per batch).
            if !self.keep_home(h.0, h.3.as_ref()) {
                return Err("the index buffer's video-memory home was dropped during the draw (draw skipped)".into());
            }
        }
        // Arguments the GPU takes: checked in this batch's prologue.
        let mesh_group = shaders::tess_mesh_group(mesh_group(cp.reg(Space::Uc, 0x25B), mesh_vpp(prim, fused).unwrap_or(1)));
        let gpu_args = match a.gpu {
            // (With the draw's record: `draw_triangle_subgroups`.)
            Some(_) if tri_mesh => None,
            Some(at) if vs.tr.spec.ngg_mesh => Some(self.args_record(at, rdna::kernels::ARGS_MESH, cp.args_flags(), mesh_group, 0, (0, 0), None)?),
            Some(at) if a.index.is_some() => Some(self.args_record(at, rdna::kernels::ARGS_INDEXED, cp.args_flags(), 0, a.count, (0, 0), buffer_source)?),
            Some(at) => Some(self.args_record(at, rdna::kernels::ARGS_PLAIN, cp.args_flags(), 0, 0, (0, 0), buffer_source)?),
            None => None,
        };
        // Indices in guest memory that a resident shadow holds newer data for.
        if let Some((addr, size)) = a.index {
            let t = profiling().then(std::time::Instant::now);
            self.flush_resident(Some(&[(addr, index_bytes(size))]))?;
            if let Some(t) = t {
                super::BEGIN_STATS[2].fetch_add(1, Ordering::Relaxed);
                super::BEGIN_STATS[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        lap.mark(9);
        // The vector is kept for the next draw (empty: it drains at the end).
        #[cfg(unix)]
        let fg_ui = if fg_hudless {
            self.end_rendering();
            Some(crate::gpu::framegen::transparent_ui(self.cmd())?)
        } else { None };
        let mut bounds = std::mem::take(&mut self.draw_bounds);
        bounds.clear();
        let mut sgpr_at = [0u64; 2];
        // Each stage's SGPR data ring (the one it binds: a stage's data goes to the system ring
        // when the video-memory ring is full, so the two can differ).
        let mut sgpr_rings = [hal::Buffer::default(); 2];
        let mut notes: [Option<([u64; 3], bool)>; 2] = [None; 2];
        // A buffer-delta draw's images and samplers are the last draw's
        // while their memos' generations and the frame hold.
        let gens_hold = (delta.is_some() || expect.is_some()) && self.delta.bind_gens.is_some_and(|g| g == super::bind_gens());
        let mut reused = 0;
        for k in 0..2 {
            let p: &mut Prepared = match k {
                0 => &mut vs,
                _ => match ps.as_mut() {
                    Some(p) => p,
                    None => break,
                },
            };
            if delta.is_some() || expect.is_some() {
                self.delta.count(if gens_hold { 9 } else { 10 });
            }
            if delta.is_some() && gens_hold && !p.has_resident_tables() {
                self.bind_reuse = Some(k);
                reused += 1;
            }
            #[cfg(gpu_metal)]
            if crate::gpu::cpu_profile::active() {
                let count = p.resources.iter().filter(|r| matches!(r, Resolved::Buffer(_))).count();
                VSHARP_BINDINGS[0].fetch_add(count as u64, Ordering::Relaxed);
                if shaders::gpu_vsharp() && !p.tr.spec.addresses {
                    VSHARP_BINDINGS[1].fetch_add(p.tr.spec.gpu_res.count_ones() as u64, Ordering::Relaxed);
                }
            }
            #[cfg(gpu_metal)]
            let mut b = if stage_keys.is_some() && self.draw_stage_cache[k].matches(p) {
                let mut cache = std::mem::take(&mut self.draw_stage_cache[k].images);
                let result = self.bind_stage_cached(p, false, Some(&mut cache));
                self.draw_stage_cache[k].images = cache;
                result?
            } else {
                self.bind_stage(p, false)?
            };
            #[cfg(not(gpu_metal))]
            let mut b = self.bind_stage(p, false)?;
            notes[k] = self.bind_note.take();
            if draw_traces() {
                trace_ps_binding(p, &b, notes[k], a);
            } else if k == 0 && vs_dump_take(p.addr) {
                // (`vsdump`: this draw's vertex stage bindings, as `DS_TRACE_PS` logs them.)
                TRACE_DRAW.with(|c| c.set(true));
                trace_ps_binding(p, &b, notes[k], a);
                TRACE_DRAW.with(|c| c.set(false));
            }
            if k == 1 && PS_DUMP_ANY.load(Ordering::Relaxed) {
                ps_dump(p);
            }
            // (`DS_DECAL_CHECK=<hex image base>`: the read-only buffers of draws whose pixel stage
            // stores to that image, as the CPU holds them now and where they are bound, for
            // `atprobe`'s comparison with what the GPU read.)
            if k == 1 && decal_check() != 0 {
                note_decal_bufs(p, &b);
            }
            // Menu & HUD Size: the composite samples our scaled copy of the interface layer.
            if k == 1 {
                if let Some((from, to)) = self.ui_sub {
                    for e in b.imgs.iter_mut().filter(|e| hal::binding_view(&e.2) == from) {
                        hal::set_binding_view(&mut e.2, to, false);
                    }
                }
                // Real upscaling's stage B: the output pass reads our composite and its size.
                if let Some((from, to)) = self.out_sub {
                    let mut n = 0;
                    for e in b.imgs.iter_mut().filter(|e| hal::binding_view(&e.2) == from) {
                        hal::set_binding_view(&mut e.2, to, true);
                        n += 1;
                    }
                    // (Its size constants only with its view swapped: else it reads the title's
                    // composite, at the render size.)
                    if let Some((r, o)) = self.up_consts.filter(|_| n > 0) {
                        let patched = patch_size_consts(&mut p.sgpr_data, r, o);
                        if super::super::upcomp::READ.fetch_add(1, Ordering::Relaxed) == 0 {
                            crate::info!("upscaler: the output pass reads the composite at {}x{} ({n} view(s) swapped, {patched} size constant block(s) given for it)", o.0, o.1);
                        }
                    }
                }
            }
            if self.stopped {
                return Err(super::STOPPED.into());
            }
            if gens_hold && expect.is_some() && !self.delta.bind_same(k, &b) {
                delta_mismatch(5, vs_addr, ps_addr);
            }
            let (ring, at) = self.bind_sgpr(p, &mut b)?;
            sgpr_at[k] = at;
            sgpr_rings[k] = ring;
            #[cfg(unix)]
            if k == 1 {
                if let Some(view) = fg_ui {
                    let binding = p.tr.out.bindings.iter().find(|b| matches!(b.kind, BindingKind::Image(0)))
                        .ok_or("FG composite missing sampled UI resource 0")?.binding;
                    let image = b.imgs.iter_mut().find(|b| b.0 == binding)
                        .ok_or("FG composite UI descriptor was not bound")?;
                    hal::set_binding_view(&mut image.2, view, false);
                }
            }
            bounds.push(b);
            lap.mark(10 + k.min(1));
        }
        if profiling() {
            // Buffer placements of the draw's stages (vertex stage first), under
            // the draw's profile key.
            let all: Vec<_> = bounds.iter().flat_map(|b| b.placements.iter().copied()).collect();
            super::note_placements(super::DRAW_KEY | if ps_addr != 0 { ps_addr } else { vs.addr }, [0; 3], false, &all);
        }
        let set = if push { None } else { Some(self.alloc_set(set_layout)?) };
        lap.mark(12);
        if let Some(set) = set {
            self.write_set(set, &bounds);
        }
        lap.mark(13);
        // A CP write left open (`tune cpw_lazy`) that this draw's buffers or
        // indices touch: its barrier first (ending the rendering instance).
        if !self.cpw_open.is_empty() && super::cpw_lazy_here() {
            let index = a.index.map(|(addr, size)| (addr, a.count as u64 * size as u64));
            let hit = self.cpw_hazard(bounds.iter().flat_map(|b| b.reads.iter().chain(b.writes.iter())).chain(index.iter()));
            if hit {
                if self.rendering.is_some() {
                    self.end_rendering();
                } else {
                    self.barrier();
                }
            }
        }
        let t_bind = since(t0);
        // (A buffer-delta draw keeps the instance: the draw before it
        // neither sampled nor stored an attachment of it. Unless its own preparation ended it: a
        // batch without room left for it is submitted (`reserve`), and the next command buffer
        // has neither the instance nor any dynamic state. Both are made again then, as a full
        // draw's.)
        let ended = self.rendering.is_none();
        if ended && delta.is_some() {
            DELTA_AGAIN.fetch_add(1, Ordering::Relaxed);
        }
        if fg_composite { self.end_rendering(); }
        let mut touches = true;
        if delta.is_none() || ended {
            // Rendering instance: reuse it while the attachments stay the same
            // and no attachment is both written and sampled in it (Vulkan's
            // rule for an image that is an attachment and a descriptor at once;
            // `tune feedback_exact`, else any sampled attachment ends it: ~266
            // instances per gate frame, each with a full barrier).
            let writes_ds = z_write || s_write || clear_z || clear_s;
            // This draw's writes of the depth attachment's [depth, stencil].
            let ds_writes = [z_write || clear_z, s_write || clear_s];
            let draw_writes = |img: hal::Image| colors.iter().flatten().any(|t| t.image == img) || (writes_ds && depth.as_ref().is_some_and(|d| d.image == img));
            let sampled_now = |img: hal::Image| bounds.iter().any(|b| b.images.contains(&img));
            let stored_now = |img: hal::Image| bounds.iter().any(|b| b.stored.contains(&img));
            // Its sampling of the depth attachment's [depth, stencil] (any view
            // that is not R8_UINT reads depth).
            let ds_sampled_now = |img: hal::Image| [bounds.iter().any(|b| b.images.contains(&img) && !b.stencil_views.contains(&img)), bounds.iter().any(|b| b.stencil_views.contains(&img))];
            let exact = super::super::tune::feedback_exact();
            let mut samples_attachment = false;
            let feedback = self.rendering.as_ref().is_some_and(|r| {
                let color = r.colors.iter().flatten().any(|t| {
                    let a = t.image;
                    let sampled = sampled_now(a);
                    samples_attachment |= sampled;
                    if !exact {
                        return sampled;
                    }
                    stored_now(a) || (sampled && (draw_writes(a) || r.written.contains(&a))) || (draw_writes(a) && r.sampled.contains(&a))
                });
                let ds = r.depth.as_ref().is_some_and(|t| {
                    let a = t.image;
                    let sampled = sampled_now(a);
                    samples_attachment |= sampled;
                    if !exact {
                        return sampled;
                    }
                    let now = ds_sampled_now(a);
                    stored_now(a) || (0..2).any(|k| (now[k] && (ds_writes[k] || r.ds_written[k])) || (ds_writes[k] && r.ds_sampled[k]))
                });
                color || ds
            });
            let same = self.rendering.as_ref().is_some_and(|r| r.colors == colors && r.depth == depth);
            if draw_traces() {
                trace_ps_targets(ps_addr, &colors, &depth);
            }
            if super::super::passmap::armed() {
                super::super::passmap::draw(&self.name, vs.addr, ps.as_ref(), &colors, &depth, !same);
            }
            if (!same || feedback) && !ended && expect.is_some() {
                delta_mismatch(3, vs.addr, ps_addr);
            }
            if samples_attachment && same {
                super::FEEDBACK[feedback as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // What the sampled attachment is and how this draw uses it
                // (statistics): [color written by the draw, color not written,
                // depth with depth writes, with stencil writes only, with a
                // clear only, depth not written, stored to].
                let r = self.rendering.as_ref().unwrap();
                let mut kinds = [false; 7];
                for t in r.colors.iter().flatten() {
                    if sampled_now(t.image) {
                        kinds[if draw_writes(t.image) { 0 } else { 1 }] = true;
                    }
                    if stored_now(t.image) {
                        kinds[6] = true;
                    }
                }
                if r.depth.as_ref().is_some_and(|d| sampled_now(d.image)) {
                    kinds[if z_write { 2 } else if s_write { 3 } else if clear_z || clear_s { 4 } else { 5 }] = true;
                }
                for (k, &on) in kinds.iter().enumerate() {
                    if on {
                        super::FEEDBACK_KINDS[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                if super::profiling_on() {
                    let ps_addr = ps.as_ref().map_or(0, |p| p.addr);
                    *super::FEEDBACK_PS.lock().get_or_insert_with(std::collections::HashMap::new).entry(ps_addr).or_default() += 1;
                }
            }
            if !same || feedback {
                if feedback {
                    self.end_rendering();
                } else {
                    self.end_rendering();
                }
                self.barrier_if_wanted(true);
                // Menu & HUD Size: the interface layer's scaled copy before the composite.
                if let Some(job) = self.ui_job.take() {
                    super::super::uiscale::record(self.cmd(), job);
                }
                self.begin_rendering(colors, depth, area);
            } else if super::super::tune::race_checks() && self.barrier_wanted {
                super::UNORDERED[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if super::super::tune::race_checks() {
                self.note_unordered(&bounds, &[vs.addr, ps_addr], true);
            }
            if super::job_census_on() {
                let ib = a.index.map(|(ad, sz)| (ad, a.count as u64 * sz as u64));
                super::job_note_reads(vs.addr, true, bounds.iter().flat_map(|b| b.reads.iter().copied()).chain(ib).collect());
            }
            if super::unordered_diag() {
                let ib = a.index.map(|(ad, sz)| (ad, a.count as u64 * sz as u64));
                self.note_draw_reads(&bounds, ib);
            }
            if let Some(r) = self.rendering.as_mut() {
                for t in r.colors.iter().flatten() {
                    let a = t.image;
                    if draw_writes(a) && !r.written.contains(&a) {
                        r.written.push(a);
                    }
                    if sampled_now(a) && !r.sampled.contains(&a) {
                        r.sampled.push(a);
                    }
                }
                if let Some(a) = r.depth.as_ref().map(|t| t.image) {
                    let now = ds_sampled_now(a);
                    for k in 0..2 {
                        r.ds_written[k] |= ds_writes[k];
                        r.ds_sampled[k] |= now[k];
                    }
                }
            }
            touches = self.rendering.as_ref().is_none_or(|r| r.colors.iter().flatten().chain(r.depth.iter()).any(|t| sampled_now(t.image) || stored_now(t.image)));
        }
        lap.mark(14);
        let c = hal::caps();
        let cmd = self.cmd();
        hal::checkpoint(cmd, hal::mark::DRAW, ps_addr);
        // Viewport 0 (PA_CL_VPORT_*): the hardware window transform maps
        // directly onto a Vulkan viewport (negative height for a flipped Y).
        // (The vertex stage applies the rest: `pos_xform`, keyed into its translation.)
        let vte = reg(0x28818);
        let (xs, xo, ys, yo, zs, zo) = (f32r(reg(0x2843C)), f32r(reg(0x28440)), f32r(reg(0x28444)), f32r(reg(0x28448)), f32r(reg(0x2844C)), f32r(reg(0x28450)));
        let (mut vp, approx) = window_transform(&|r| reg(r), area);
        if super::super::tune::first_sample() && samples_from(&|r| reg(r)).0 == 1 {
            let (x, y) = first_sample_at(&|r| reg(r), super::super::tune::first_sample_tested());
            (vp.x, vp.y) = (vp.x - x, vp.y - y);
        }
        if reg(0x28800) & 2 != 0 {
            super::super::present::note_viewport(vp.width, vp.height);
        }
        if let Some(m) = approx {
            self.report(m);
        }
        if draw_traces() && (trace_ps_addrs().contains(&vs.addr) || trace_bin_match(vs.addr)) {
            crate::info!(
                "trace vs {:#x} viewport at flip {}: {:?} xs {xs} xo {xo} ys {ys} yo {yo} zs {zs} zo {zo} vte {vte:#x} clip {:#x} zmin/zmax {}/{} depth ctl {:#x}",
                vs.addr,
                crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1,
                vp,
                reg(0x28810),
                f32r(reg(0x282D0)),
                f32r(reg(0x282D4)),
                reg(0x28800)
            );
        }
        let dyn_before = expect.map(|_| self.dyncache.sig());
        let dc = &mut self.dyncache;
        let untimed;
        {
            let rebound = dc.pipeline != pipeline;
            if rebound {
                super::note_vk(super::VK_GFX_PIPELINES);
                hal::Cmd::raw(cmd).bind_pipeline(hal::BindPoint::Graphics, pipeline);
                dc.pipeline = pipeline;
            }
            super::bind_descriptors(cmd, hal::BindPoint::Graphics, layout, set, &bounds, &mut dc.pushed[0], rebound);
            super::push_sgpr_bases(cmd, layout, if vs.tr.spec.ngg_mesh { hal::ShaderStages::MESH | hal::ShaderStages::FRAGMENT } else { hal::ShaderStages::VERTEX | hal::ShaderStages::FRAGMENT }, &bounds);
            if delta.is_none() || ended {
                let mut sc = hal::Rect { x: x0, y: y0, width: (x1 - x0) as u32, height: (y1 - y0) as u32 };
                // Diagnosis (control `tiny <ps>`): those draws cover one pixel
                // (their vertex work stays, pixel work goes).
                if TINY_ANY.load(Ordering::Relaxed) && TINY_SCISSOR.lock().contains(&ps_addr) {
                    sc.width = 1;
                    sc.height = 1;
                }
                // Depth/stencil clears requested through DB_RENDER_CONTROL.
                let clear = (clear_z || clear_s).then(|| {
                    let (depth, stencil) = (f32r(reg(0x2802C)), reg(0x28028) & 0xFF);
                    match (clear_z, clear_s) {
                        (true, true) => hal::ClearAttachment::DepthStencil(depth, stencil),
                        (true, false) => hal::ClearAttachment::Depth(depth),
                        _ => hal::ClearAttachment::Stencil(stencil),
                    }
                });
                let mode = reg(0x28814);
                // DS_NO_CULL=1 (diagnosis): no face culling.
                static NO_CULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let no_cull = *NO_CULL.get_or_init(|| std::env::var("DS_NO_CULL").ok().as_deref() == Some("1"));
                let cull = hal::CullMode::new(mode & 1 != 0 && !rect && !no_cull, mode & 2 != 0 && !rect && !no_cull);
                let front = if mode & 4 != 0 { hal::FrontFace::Clockwise } else { hal::FrontFace::CounterClockwise };
                // (A tessellation pipeline's draws are patches, `TESS_PIPELINES`.)
                let tess = c.bary_tess && TESS_PIPELINES.lock().contains(&hal::AsRaw::as_raw(pipeline));
                let restart = strip_restart(cp.reg(Space::Uc, 0x24B), reg(0x28A94), prim, a.index.is_some());
                if tess && (topology != hal::Topology::TriangleList || restart) {
                    let n = TESS_NON_LIST.fetch_add(1, Ordering::Relaxed);
                    if n.is_power_of_two() {
                        crate::warn!("draw: {} draws needing per-vertex values over {topology:?} (restart {restart}) drawn as patches", n + 1);
                    }
                }
                let topology = if tess { hal::Topology::PatchList } else { topology };
                let restart = restart && !tess;
                if matches!(prim, 3 | 5 | 6) && a.index.is_some() {
                    STRIPS[restart as usize].fetch_add(1, Ordering::Relaxed);
                }
                // DS_DEPTH_EQUAL_BIAS=<units> (diagnosis): EQUAL tests without
                // depth writes pass a little in front of the stored depth instead
                // (reversed Z when the depth clear value is 0); `always`: they
                // always pass (do the draw's fragments exist at all?).
                let eq_bias = equal_bias().filter(|_| z_test && !z_write && (dctl >> 4) & 7 == 2);
                let reversed = f32r(reg(0x2802C)) == 0.0;
                let z_always = z_test && ztest_always(ps_addr).is_some();
                let zop = match eq_bias {
                    _ if z_always => hal::CompareOp::Always,
                    Some(b) if b == f32::INFINITY => hal::CompareOp::Always,
                    Some(b) if b.abs() < f32::INFINITY && b.abs() >= EQUAL_SHIFT / 2.0 => hal::CompareOp::Equal,
                    Some(_) => {
                        if reversed {
                            hal::CompareOp::GreaterOrEqual
                        } else {
                            hal::CompareOp::LessOrEqual
                        }
                    }
                    None => compare_op(dctl >> 4),
                };
                // (`eqbias write`: a nearer or equal depth passes and is written, to see what these draws' depths are.)
                let eq_writes = eq_bias == Some(f32::NEG_INFINITY);
                let eq_bias = eq_bias.filter(|b| b.is_finite()).map(|b| if b >= EQUAL_SHIFT / 2.0 { b - EQUAL_SHIFT } else { b });
                let back = dctl & (1 << 7) != 0;
                // (DB_DEPTH_CONTROL's STENCILFUNC / STENCILFUNC_BF, compared and given to the face.)
                let ffunc = (dctl >> 8) & 7;
                let bfunc = if back { (dctl >> 20) & 7 } else { ffunc };
                let bs = if back { sctl >> 12 } else { sctl };
                let rb = if back { refm_bf } else { refm };
                let face = |w: u32, func: u32, refs: u32| hal::StencilFaceState {
                    fail: stencil_op(w),
                    pass: stencil_op(w >> 4),
                    depth_fail: stencil_op(w >> 8),
                    compare: compare_op(func),
                    reference: stencil_reference(w & 0xFFF, func, refs),
                    compare_mask: (refs >> 8) & 0xFF,
                    write_mask: (refs >> 16) & 0xFF,
                };
                // PA_SU_SC_MODE_CNTL.POLY_OFFSET_FRONT/BACK_ENABLE with
                // PA_SU_POLY_OFFSET_* (scale in 1/16 units).
                let poly_offset = mode & (3 << 11) != 0;
                let bias = if let (Some(units), false) = (eq_bias, poly_offset) {
                    Some([if reversed { units } else { -units }, 0.0, 0.0])
                } else if poly_offset {
                    let (sr, or) = if mode & (1 << 11) != 0 { (0x28B80, 0x28B84) } else { (0x28B88, 0x28B8C) };
                    Some([f32r(reg(or)), f32r(reg(0x28B7C)), f32r(reg(sr)) / 16.0])
                } else {
                    None
                };
                // DS_TRACE_DEPTH_DRAWS=<hex depth base or w<width>> (diagnosis): the first 400 draws into that
                // depth surface, with their depth, cull, polygon offset, clip, clamp and
                // conservative rasterization registers.
                {
                    // (`<hex base>[;<hex base>..]:<flip>`: from that flip on; `:<flip>:<hex mode>`: only
                    // draws whose PA_SU_SC_MODE_CNTL is that value.)
                    static WANT: std::sync::OnceLock<Option<(Vec<u64>, u64, Option<u32>)>> = std::sync::OnceLock::new();
                    static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    let want = WANT.get_or_init(|| {
                        let v = std::env::var("DS_TRACE_DEPTH_DRAWS").ok()?;
                        let mut it = v.split(':');
                        let b = it.next().unwrap_or("");
                        let f = it.next().unwrap_or("0");
                        let m = it.next().and_then(|x| u32::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok());
                        // (`w<width>`: depth surfaces of that width, wherever they lie: a title's
                        // render targets move between runs.)
                        let bases: Vec<u64> = b
                            .split([';', ','])
                            .filter_map(|x| match x.trim().strip_prefix('w') {
                                Some(w) => w.parse::<u64>().ok().map(|w| 1 << 63 | w),
                                None => u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok(),
                            })
                            .collect();
                        (!bases.is_empty()).then(|| (bases, f.trim().parse().unwrap_or(0), m))
                    });
                    let flip_now = || crate::hle::libs::videoout::QUEUED_FLIP.load(std::sync::atomic::Ordering::Relaxed) + 1;
                    if let Some((ws, s)) = want.as_ref().filter(|(_, f, m)| flip_now() >= *f && m.is_none_or(|m| m == mode)).and_then(|(ws, _, _)| Some((ws, depth_surface(cp)?))) {
                        let db_render = reg(0x28000);
                        if (ws.contains(&s.base) || ws.contains(&(1 << 63 | s.width as u64))) && SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 400 {
                            crate::info!(
                                "depth draw {:#x} flip {}: vs {vs_addr:#x} count {} instances {} indexed {} | depth control {dctl:#x} (test {z_test} write {z_write} func {}) clear {} | mode {mode:#x} (cull {:?} front {}) poly offset db fmt {:#x} clamp {} front {} x16 + {} back {} x16 + {} | clip {:#x} | db render {db_render:#x} override {:#x} override2 {:#x} | vport z [{}, {}] x {} {} y {} {} z scale {} offset {} vte {:#x} | cons raster {:#x} | aa config {:#x} | sc mode {:#x} | host viewport {:?} scissor {:?}",
                                s.base,
                                crate::hle::libs::videoout::QUEUED_FLIP.load(std::sync::atomic::Ordering::Relaxed) + 1,
                                a.count,
                                a.instances,
                                a.index.is_some(),
                                (dctl >> 4) & 7,
                                f32r(reg(0x2802C)),
                                cull,
                                mode & 4 != 0,
                                reg(0x28B78),
                                f32r(reg(0x28B7C)),
                                f32r(reg(0x28B80)),
                                f32r(reg(0x28B84)),
                                f32r(reg(0x28B88)),
                                f32r(reg(0x28B8C)),
                                reg(0x28810),
                                reg(0x2800C),
                                reg(0x28010),
                                f32r(reg(0x282D0)),
                                f32r(reg(0x282D4)),
                                f32r(reg(0x2843C)),
                                f32r(reg(0x28440)),
                                f32r(reg(0x28444)),
                                f32r(reg(0x28448)),
                                f32r(reg(0x2844C)),
                                f32r(reg(0x28450)),
                                reg(0x28818),
                                reg(0x28C54),
                                reg(0x28BE0),
                                reg(0x28A48),
                                vp,
                                sc,
                            );
                        }
                    }
                }
                let bc = [reg(0x28414), reg(0x28418), reg(0x2841C), reg(0x28420)];
                let st = hal::DrawState {
                    viewport: vp,
                    scissor: sc,
                    cull,
                    front,
                    topology,
                    restart,
                    depth_test: z_test,
                    depth_write: z_write || eq_writes,
                    depth_compare: zop,
                    stencil_test: s_test,
                    faces: [face(sctl, ffunc, refm), face(bs, bfunc, rb)],
                    bias,
                    blend: [f32r(bc[0]), f32r(bc[1]), f32r(bc[2]), f32r(bc[3])],
                    // DB_DEPTH_CONTROL bit 3; DB_DEPTH_BOUNDS_MIN / MAX.
                    depth_bounds: (reg(0x28800) & 8 != 0).then(|| [f32r(reg(0x28020)).clamp(0.0, 1.0), f32r(reg(0x28024)).clamp(0.0, 1.0)]),
                };
                if emit_state(cmd, dc, &st, clear, colors.iter().all(Option::is_none)) {
                    return Ok(true);
                }
            }
            if !ended && dyn_before.is_some_and(|b| b != dc.sig()) {
                delta_mismatch(4, vs.addr, ps_addr);
            }
            let base_vertex = a.base_vertex.unwrap_or(indx_offset(cp));
            lap.mark(15);
            // DS_PROFILE_GPU: timestamps around the draw, keyed by its shader.
            let qp = self.slots[self.cur].queries;
            let ti = self.batch_shaders.len() as u32;
            // Full-screen passes (a triangle or quad, one instance) count as
            // large: their cost is the pixels they shade.
            let work = if a.gpu.is_some() || a.count <= 4 && a.instances == 1 {
                u64::MAX
            } else {
                a.count as u64 * a.instances as u64
            };
            let timed = qp != hal::QueryPool::default() && ti < super::max_timed() && super::stamp_worth(Some(work), 16384);
            untimed = !timed;
            if timed {
                for k in 0..2 {
                    hal::Cmd::raw(cmd).write_timestamp(qp, super::STAMPS * ti + k);
                }
            }
            // Index buffers: a copy in video memory (the input assembler
            // fetches indices again for every instance; from system memory
            // across PCIe an instanced foliage draw took 4-8 ms, 0.2-0.3 ms
            // from video memory), made by the GPU at the batch's start, else
            // by the CPU now.
            if super::super::census::on() {
                if let Some((addr, size)) = a.index {
                    super::super::census::note(addr, a.count as u64 * size as u64, super::super::census::INDEX);
                }
            }
            let snap = index_home.as_ref().map(|h| (h.0, h.1, 0)).or_else(|| {
                a.index.and_then(|(addr, size)| {
                    let bytes = a.count as u64 * size as u64;
                    self.pre_copy(addr, bytes).or_else(|| self.snapshot(addr, bytes, crate::gpu::tune::snap_index()))
                })
            });
            // A batched pair's draw opens a run (`DrawRun`): one multi-draw
            // whose count, arguments and table the CPU appends to.
            let run_index = if batched {
                match a.index {
                    Some((_, size)) if snap.is_some() => {
                        let (sbuf, soff, sbias) = snap.unwrap();
                        Some(Some((sbuf, soff + sbias, size)))
                    }
                    Some((addr, size)) => {
                        let bytes = a.count as u64 * size as u64;
                        let Some((buffer, start, _)) = super::span(addr, bytes) else {
                            return Err(format!("index buffer {addr:#x}+{bytes:#x} is not mapped GPU memory (draw skipped)"));
                        };
                        if let Some(s) = super::CP_WRITES.latest(&[(addr, bytes)]) {
                            self.submit_behind(s);
                        }
                        Some(Some((buffer, addr - start, size)))
                    }
                    None => Some(None),
                }
            } else {
                None
            };
            if let Some(index) = run_index {
                let appendable = !(clear_z || clear_s);
                // A GPU-resolved pair's run: its later draws are appended from
                // this draw's bound SGPR data.
                let gpu_run = gpu_pair.as_ref().map(|d| Box::new(GpuDrawRun::new((vs_addr, ps_addr), d, &vs, ps.as_ref().unwrap(), [cp.reg(Space::Sh, 0x8B), cp.reg(Space::Sh, 0x0B)], base_slot, self.fe2_run_want())));
                let ps_ring = if sgpr_rings[1] == hal::Buffer::default() { sgpr_rings[0] } else { sgpr_rings[1] };
                self.draw_run_open(cmd, layout, a, base_vertex, index, [sgpr_rings[0], ps_ring], sgpr_at, appendable, gpu_run)?;
            } else {
            if vs.tr.spec.ngg_mesh && !MESH_PIPELINES.lock().contains(&hal::AsRaw::as_raw(pipeline)) {
                // (Checked: a mesh draw on a pipeline without the mesh stage crashed the driver.)
                static SEEN: AtomicU64 = AtomicU64::new(0);
                if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::warn!("gpu[{}]: mesh stage vs {:#x} drawn with pipeline {:#x}, not one made with its mesh stage (draw skipped)", self.name, vs.addr, hal::AsRaw::as_raw(pipeline));
                }
            } else if vs.tr.spec.ngg_mesh && !mesh_draw {
                return Err(format!("mesh stage vs {:#x} for a draw it does not take (`mesh_draws`; draw skipped)", vs.addr));
            } else if tri_mesh {
                self.draw_triangle_subgroups(cp, cmd, layout, a, base_vertex, prim, snap, vs.addr)?;
            } else if vs.tr.spec.ngg_mesh {
                static NOTED: AtomicU64 = AtomicU64::new(0);
                if NOTED.fetch_add(1, Ordering::Relaxed) < 6 {
                    crate::info!("gpu[{}]: mesh draw vs {:#x}: {} vertices (prim {prim}) x{} in groups of {}", self.name, vs.addr, a.count, a.instances, cp.reg(Space::Uc, 0x25B) & 0x1FF);
                }
                let vpp = mesh_vpp(prim, fused).unwrap_or(1);
                let strip = prim & 0x3F == 6;
                let form = (vpp - 1) << rdna::translate::mesh::NGG_VPP_SHIFT | if strip { rdna::translate::mesh::NGG_STRIP } else { 0 };
                // The console's subgroups of GE_CNTL.PRIM_GRP_SIZE points (`mesh::ngg_to_mesh`).
                let group = mesh_group;
                // DS_MESH_MODE (diagnosis): 1 leaves the program out, 2 its outputs, 3 culls its primitives, 4 shrinks
                // them 64 times about the centre.
                static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
                let mode = match *MODE.get_or_init(|| std::env::var("DS_MESH_MODE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) {
                    1 => rdna::translate::mesh::NGG_SKIP_BODY,
                    2 => rdna::translate::mesh::NGG_NO_OUTPUTS,
                    3 => rdna::translate::mesh::NGG_CULL_ALL,
                    4 => rdna::translate::mesh::NGG_SHRINK,
                    _ => 0,
                };
                // An index buffer: read by the mesh stage, from where the draw would have bound it.
                let (index_form, index_at) = match a.index {
                    None => (0, [0; 2]),
                    Some((addr, size)) => {
                        let (buffer, off) = match snap {
                            Some((sbuf, soff, sbias)) => (sbuf, soff + sbias),
                            None => {
                                let bytes = a.count as u64 * size as u64;
                                let Some((buffer, start, _)) = super::span(addr, bytes) else {
                                    return Err(format!("index buffer {addr:#x}+{bytes:#x} is not mapped GPU memory (draw skipped)"));
                                };
                                if let Some(s) = super::CP_WRITES.latest(&[(addr, bytes)]) {
                                    self.submit_behind(s);
                                }
                                (buffer, addr - start)
                            }
                        };
                        let at = match hal::buffer_address(buffer) {
                            0 => 0,
                            b => b + off,
                        };
                        let Some(w) = mesh_index_words(at, size) else {
                            return Err(format!("mesh stage vs {:#x}: indices of {size} bytes at {addr:#x} have no device address (draw skipped)", vs.addr));
                        };
                        w
                    }
                };
                let form = form | index_form;
                let words = match gpu_args {
                    Some((_, _, va)) => {
                        let at = va + 4 * rdna::kernels::ARGS_MESH_AT as u64;
                        [0, 0, at as u32, (at >> 32) as u32, 0, group | mode | form | rdna::translate::mesh::NGG_WORDS_AT]
                    }
                    None => [index_at[0], index_at[1], base_vertex as u32, a.count, a.first_instance, group | mode | form],
                };
                let mut bytes = [0u8; 24];
                for (b, w) in bytes.chunks_exact_mut(4).zip(words) {
                    b.copy_from_slice(&w.to_le_bytes());
                }
                // (With pushed bases the shared range, and the bases kept, `super::push_translated_at`.)
                super::push_translated_at(cmd, layout, hal::ShaderStages::MESH, rdna::translate::mesh::NGG_PUSH_OFFSET, &bytes);
                match gpu_args {
                    Some((buf, at, _)) => hal::Cmd::raw(cmd).draw_mesh_tasks_indirect(buf, at, 1, 4 * rdna::kernels::ARGS_RECORD),
                    None => hal::Cmd::raw(cmd).draw_mesh_tasks(rdna::translate::mesh::ngg_prims(a.count, vpp, strip).div_ceil(group), a.instances.max(1), 1),
                }
                if super::super::shaders::mesh_dump().is_some() {
                    mesh_dump_report(vs.addr);
                }
                // DS_MESH_SYNC=1 (diagnosis): the GPU drained after each mesh draw.
                static SYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *SYNC.get_or_init(|| std::env::var("DS_MESH_SYNC").ok().as_deref() == Some("1")) {
                    self.end_rendering_then_barrier();
                }
            } else {
            match a.index {
                Some((_, size)) if snap.is_some() => {
                    let (sbuf, soff, sbias) = snap.unwrap();
                    super::INDEX_SNAPS.fetch_add(1, Ordering::Relaxed);
                    super::INDEX_SNAP_BYTES.fetch_add(a.count as u64 * size as u64, Ordering::Relaxed);
                    let ty = if size == 4 { hal::IndexType::U32 } else { hal::IndexType::U16 };
                    hal::Cmd::raw(cmd).bind_index_buffer(sbuf, soff + sbias, ty);
                    match gpu_args {
                        Some((buf, at, _)) => hal::Cmd::raw(cmd).draw_indexed_indirect(buf, at, 1, 4 * rdna::kernels::ARGS_RECORD),
                        None => hal::Cmd::raw(cmd).draw_indexed(a.count, a.instances, 0, base_vertex, a.first_instance),
                    }
                }
                Some((addr, size)) => {
                    let bytes = a.count as u64 * size as u64;
                    let span = super::span(addr, bytes);
                    let Some((buffer, start, _)) = span else {
                        return Err(format!("index buffer {addr:#x}+{bytes:#x} is not mapped GPU memory (draw skipped)"));
                    };
                    let ty = if size == 4 { hal::IndexType::U32 } else { hal::IndexType::U16 };
                    if let Some(s) = super::CP_WRITES.latest(&[(addr, bytes)]) {
                        self.submit_behind(s);
                    }
                    hal::Cmd::raw(cmd).bind_index_buffer(buffer, addr - start, ty);
                    match gpu_args {
                        Some((buf, at, _)) => hal::Cmd::raw(cmd).draw_indexed_indirect(buf, at, 1, 4 * rdna::kernels::ARGS_RECORD),
                        None => hal::Cmd::raw(cmd).draw_indexed(a.count, a.instances, 0, base_vertex, a.first_instance),
                    }
                }
                None => match gpu_args {
                    Some((buf, at, _)) => hal::Cmd::raw(cmd).draw_indirect(buf, at, 1, 4 * rdna::kernels::ARGS_RECORD),
                    None => hal::Cmd::raw(cmd).draw(a.count, a.instances, base_vertex as u32, a.first_instance),
                },
            }
            }
            }
            if timed {
                for k in 2..4 {
                    hal::Cmd::raw(cmd).write_timestamp(qp, super::STAMPS * ti + k);
                }
                self.batch_shaders.push(super::DRAW_KEY | if ps_addr != 0 { ps_addr } else { vs.addr });
            } else {
                // The batch's commands (its GPU time by kind: `note_batch_by`,
                // the hitch reports; slow and lost batches name them).
                self.batch_shaders.push(super::DRAW_KEY | if ps_addr != 0 { ps_addr } else { vs.addr });
            }
            let why = super::unseen_draw([Some(&vs), ps.as_ref()].into_iter().flatten().zip(bounds.iter()).map(|(p, b)| super::unseen_by(&p.tr, b)));
            self.unseen.recorded(why);
            // (What it writes beside its targets and listed buffers: no hull pass goes ahead of it.)
            if self.hull_side.is_some() && [Some(&vs), ps.as_ref()].into_iter().flatten().zip(bounds.iter()).any(|(p, b)| super::unseen_by(&p.tr, b) != 0) {
                self.hull_side = None;
            }
            // (The draws appended to its run use its programs and bindings.)
            if let Some(r) = self.draw_run.as_mut().filter(|r| r.fresh) {
                r.unseen = why;
            }
        }
        #[cfg(unix)]
        if fg_hudless {
            self.end_rendering();
            if let Some(target) = colors[0] {
                crate::gpu::framegen::note("HUDless scheduled", format_args!("ps {ps_addr:#x}, target {:#x}, {}x{} {:?}", target.key.base, target.width, target.height, target.format));
                crate::gpu::defer::external(self.cmd(), Box::new(move |cmd| crate::gpu::framegen::capture_hudless(cmd, target)));
            } else {
                crate::gpu::framegen::note("HUDless draw skipped", "composite has no colour attachment 0");
            }
        }
        lap.mark(16);
        // Real upscaling's stage B: the title's composite drawn again at the upscaler's size.
        let redone = match self.up_plan.take().filter(|_| ps_addr == super::super::upcomp::SCENE_COMPOSITE_PS) {
            Some(plan) => {
                let bv = a.base_vertex.unwrap_or(indx_offset(cp));
                self.composite_up(plan, &mut bounds, layout, set_layout, push, &colors, &depth, a, bv, ps.as_ref(), vp, (x0, y0, x1, y1))
            }
            None => false,
        };
        // Frame generation's frame without the HUD: the output pass drawn again with an empty
        // interface layer, and the layer's alpha (`upscale::framegen`).
        let redone = redone || (ps_addr == super::super::uiscale::COMPOSITE_PS && super::super::upscale::framegen::active() && {
            let bv = a.base_vertex.unwrap_or(indx_offset(cp));
            self.output_hudless(&mut bounds, layout, set_layout, push, &colors, &depth, a, bv, ps.as_ref(), vp, (x0, y0, x1, y1))
        });
        // Another draw like it can be recorded on the state this one left
        // (`draw_repeat`): GPU-read arguments, indices and arguments in
        // homes, no buffer writes, no timestamps around it.
        let no_writes = bounds.iter().all(|b| b.writes.is_empty());
        // (Not after a batched draw: its pipeline's vertex stage reads its
        // SGPR data from the run's table by draw index.)
        let repeat = match (&index_home, a.index) {
            _ if batched || fg_composite || redone || a.gpu.is_some() => None,
            (Some(ih), Some((_, size))) if a.base_inst.is_some() && untimed && no_writes && self.recording && super::super::tune::draw_repeat() && !sync_mode() => {
                Some(Repeat { batch: self.batch_count, uses: 0, index: (0, size, 0), index_buf: ih.0, index_off: ih.1 })
            }
            _ => None,
        };
        // The stages' images and samplers for a buffer-delta draw after this
        // one: when both came from the binding memos for the same generations.
        if has_sig {
            let g = match notes {
                [Some((g0, true)), Some((g1, true))] if g0 == g1 => Some(g0),
                [Some((g0, true)), None] if ps.is_none() => Some(g0),
                _ => None,
            };
            // (Not again when every stage took them over: they are those.)
            if g.is_some() && reused < bounds.len() {
                for (k, b) in bounds.iter().enumerate() {
                    let s = &mut self.delta.bind[k];
                    s.imgs.clear();
                    s.imgs.extend_from_slice(&b.imgs);
                    s.img_arrays.clear();
                    s.img_arrays.extend_from_slice(&b.img_arrays);
                    s.images.clear();
                    s.images.extend_from_slice(&b.images);
                    s.stencil_views.clear();
                    s.stencil_views.extend_from_slice(&b.stencil_views);
                }
            }
            self.delta.bind_gens = g;
        }
        for b in bounds.drain(..) {
            if !b.sized_writes.is_empty() {
                // A held executor notes them for itself.
                if self.held {
                    self.held_note(&[], &b.sized_writes, None);
                } else {
                    crate::gpu::images::with(|im| im.note_overwrites_marked(&b.sized_writes, &b.marked_writes));
                }
            }
            for &(w, n) in &b.writes {
                self.note_write(w, n);
            }
            self.recycle(b);
        }
        self.draw_bounds = bounds;
        // (After everything this draw recorded.)
        self.repeat = repeat.map(|r| Repeat { uses: self.cmd_uses.get(), ..r });
        self.last_draw_end = (self.batch_count, self.cmd_uses.get());
        // What a buffer-delta draw after this one takes over.
        if expect.is_some() {
            DELTA_VERIFY[0].fetch_add(1, Ordering::Relaxed);
        }
        if delta.is_some() {
            self.delta.at = Some(self.last_draw_end);
        } else if has_sig && !fixed.writes && !fixed.hazard && !clear_z && !clear_s && !touches && !redone {
            let d = &mut self.delta;
            d.textures.clear();
            d.textures.extend(self.tex_scratch.iter().map(|x| x.0));
            d.used.clear();
            d.used.extend_from_slice(&self.keys_scratch);
            std::mem::swap(&mut d.images, &mut sig);
            (d.keys, d.index, d.fixed) = (keys, a.index.is_some(), Some(fixed));
            d.at = Some(self.last_draw_end);
        }
        self.delta_sig = sig;
        if let Some(r) = self.draw_run.as_mut().filter(|r| r.batch == self.batch_count && r.fresh) {
            r.uses = self.cmd_uses.get();
            r.fresh = false;
        }
        lap.mark(17);
        if super::laps() && !first {
            let c = &DELTA_COST[kind][was_delta as usize];
            c[0].fetch_add(lap.local.iter().sum::<u64>(), Ordering::Relaxed);
            c[1].fetch_add(1, Ordering::Relaxed);
            let depth_only = fixed.colors.iter().all(Option::is_none);
            let s = &STEPS_SPLIT[(kind == 2) as usize * 4 + depth_only as usize * 2 + was_delta as usize];
            for (k, v) in lap.local[..18].iter().enumerate() {
                s[k].fetch_add(*v, Ordering::Relaxed);
            }
            s[18].fetch_add(1, Ordering::Relaxed);
        }
        if super::laps() {
            // The pair census: a draw that was not a buffer-delta draw whose pair one of the
            // last draws of this rendering instance had (since the last dispatch).
            let pair = (vs_addr, ps_addr);
            let n = self.pair_ring_n as usize;
            if !was_delta && !first {
                let pos = (0..n.min(8)).find(|&k| self.pair_ring[(n - 1 - k) % 8] == pair);
                PAIR_CENSUS[0].fetch_add(1, Ordering::Relaxed);
                let slot = match pos {
                    Some(0) => 1,
                    Some(k) if k < 2 => 2,
                    Some(k) if k < 4 => 3,
                    Some(_) => 4,
                    None if n == 0 => 5,
                    None => 6,
                };
                PAIR_CENSUS[slot].fetch_add(1, Ordering::Relaxed);
            }
            if n == 0 || self.pair_ring[(n - 1) % 8] != pair {
                self.pair_ring[n % 8] = pair;
                self.pair_ring_n += 1;
            }
        }
        if super::profiling() {
            super::note_phases(&super::DRAW_PHASES, [t_prep, t_pipe, t_bind, since(t0)]);
            super::note_place(self.deferred, self.batch_shaders.len().saturating_sub(1), [t_prep, t_pipe, t_bind, since(t0)]);
        }
        if super::laps() {
            if first {
                super::DRAW_STEPS_FIRST[kind][18].fetch_add(1, Ordering::Relaxed);
            } else {
                super::DRAW_STEPS[kind][18].fetch_add(1, Ordering::Relaxed);
            }
            if gpu_open {
                let g = &super::DRAW_STEPS_GPU[kind];
                for (c, &ns) in g.iter().zip(lap.local.iter().take(18)) {
                    c.fetch_add(ns, Ordering::Relaxed);
                }
                g[18].fetch_add(1, Ordering::Relaxed);
            }
            lap.slow(&self.name, || format!("vs {vs_addr:#x} ps {ps_addr:#x}{}", if first { ", first of its batch" } else { "" }));
        }
        Ok(true)
    }
}

/// `DS_GPU_VERIFY=1`: GPU-resolved draws appended are also prepared in
/// full and compared (`Exec::gpu_draw_verify`; diagnosis).
fn gpu_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_GPU_VERIFY").ok().as_deref() == Some("1"))
}

/// Draws one run holds at most.
const DRAW_RUN_MAX: u32 = 64;

/// An open batched draw run (a GPU-resolved pair's): one multi-draw
/// (vkCmdDraw[Indexed]IndirectCount) reading its count, arguments and table
/// from the SGPR data ring, which draws right after it with the same
/// context state, translations, images and index buffer append to.
pub(crate) struct DrawRun {
    batch: u64,
    /// `cmd_uses` right after it (or its last append) was recorded; `fresh`
    /// until the full draw that opened it was recorded to its end.
    uses: u64,
    fresh: bool,
    /// The vertex stage's SGPR data ring (its count, arguments and table are there: the vertex
    /// stage reads its table entry through its own binding of that ring) and the pixel stage's
    /// (the ring its data is in, which it binds).
    ring: hal::Buffer,
    ps_ring: hal::Buffer,
    count: *mut u32,
    args: *mut u32,
    table: *mut u32,
    n: u32,
    max: u32,
    /// Its index buffer, index size and the offset the buffer is bound at
    /// (`draw_run_open`); None: not indexed.
    index: Option<(hal::Buffer, u32, u64)>,
    appendable: bool,
    /// A GPU-resolved pair's run (`draw_gpu_append`).
    gpu: Option<Box<GpuDrawRun>>,
    /// Its number in the run log (`DS_GPU_CHECKPOINTS=1`, `RUN_LOG`); 0: none.
    seq: u64,
    /// What its draws are to a clamp after them (`unseen_draw`, of its first draw).
    unseen: u8,
}

/// `DS_GPU_CHECKPOINTS=1`: a GPU-resolved run as recorded (`RUN_LOG`): its draws' sizes and
/// where their indices and vertices start against the run's index binding.
struct RunRec {
    seq: u64,
    exec: String,
    batch: u64,
    pair: (u64, u64),
    n: u32,
    max: u32,
    /// Index size and the binding's base offset (None: not indexed).
    index: Option<(u32, u64)>,
    /// The largest draw (count x instances) and its place in the run.
    big: u64,
    big_at: u32,
    /// First indices: the lowest, and the highest first + count.
    first_lo: u32,
    end_hi: u64,
    vertex_lo: i32,
    vertex_hi: i32,
    inst_hi: u32,
}

/// Numbers GPU-resolved runs for the checkpoints (`mark::RUN`).
static RUN_SEQ: AtomicU64 = AtomicU64::new(0);
/// The last `RUN_LOG_MAX` GPU-resolved runs (`DS_GPU_CHECKPOINTS=1`), printed when GPU work
/// stops (`run_log_report`): with the checkpoints' run numbers they name what a hung run held.
static RUN_LOG: Mutex<std::collections::VecDeque<RunRec>> = Mutex::new(std::collections::VecDeque::new());
const RUN_LOG_MAX: usize = 512;
/// Appended draws refused for their size (count x instances `HUGE_DRAW` or more): the full
/// path logs them (`note_huge_draw`).
static APPEND_HUGE: AtomicU64 = AtomicU64::new(0);

/// A draw appended to run `seq` (draw `at` of it): its size and starts in its record.
fn run_log_note(seq: u64, a: &DrawArgs, first: u32, base_vertex: i32, at: u32) {
    let mut g = RUN_LOG.lock();
    if let Some(r) = g.iter_mut().rev().find(|r| r.seq == seq) {
        let size = a.count as u64 * a.instances.max(1) as u64;
        if size > r.big {
            (r.big, r.big_at) = (size, at);
        }
        r.n = r.n.max(at + 1);
        r.first_lo = r.first_lo.min(first);
        r.end_hi = r.end_hi.max(first as u64 + a.count as u64);
        r.vertex_lo = r.vertex_lo.min(base_vertex);
        r.vertex_hi = r.vertex_hi.max(base_vertex);
        r.inst_hi = r.inst_hi.max(a.instances);
    }
}

/// The last GPU-resolved runs recorded (`DS_GPU_CHECKPOINTS=1`), oldest first ("" when none):
/// all `RUN_LOG_MAX`, so the checkpoints' run numbers find theirs.
pub(super) fn run_log_report() -> String {
    let g = RUN_LOG.lock();
    g.iter()
        .map(|r| {
            let index = r.index.map_or("not indexed".to_string(), |(s, base)| format!("{s}-byte indices bound at {base:#x}, first {}..{} (end; bytes {:#x})", r.first_lo, r.end_hi, r.end_hi * s as u64));
            format!(
                "      run #{} on {} batch {}: vs {:#x} ps {:#x}, {} of {} draws, the largest {} vertex invocations (draw {}), {index}, vertex offsets {}..{}, instances up to {}",
                r.seq, r.exec, r.batch, r.pair.0, r.pair.1, r.n, r.max, r.big, r.big_at, r.vertex_lo, r.vertex_hi, r.inst_hi
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// A GPU-resolved pair's open run (`gpures`, stage G4): per stage (vertex,
/// pixel) the SGPR data its first draw bound (the run roots' descriptors and
/// data in it), its user-data dword count and SH register RSRC2, the run
/// roots with their values, the per-item roots, the preparation (for the
/// ranges its per-item buffers reach) and the first draw's stages (their
/// images' pending work is checked per appended draw).
pub(crate) struct GpuDrawRun {
    pair: (u64, u64),
    templates: [Vec<u32>; 2],
    users: [usize; 2],
    rsrc2: [u32; 2],
    roots: [Vec<(super::super::gpures::Root, u64)>; 2],
    items: [Vec<super::super::gpures::Root>; 2],
    stages: [Prepared; 2],
    /// The user-data words the run's own descriptors take as they are
    /// (`Decided::run_user`), and the first draw's user data.
    run_user: [u32; 2],
    first_user: [[u32; 32]; 2],
    /// The vertex stage's user word that takes the start instance from
    /// `gl_BaseInstance` (`DrawArgs::base_inst`): its translation reads it
    /// there, so every draw of the run must.
    base_inst: Option<u16>,
    /// Front end 2: the epoch its first draw's checks needed
    /// (`Exec::fe2_run_want`); later draws append while no check needs a
    /// later one.
    fe2_want: u32,
}

impl GpuDrawRun {
    fn new(pair: (u64, u64), d: &super::super::gpures::DrawDecided, vs: &Prepared, ps: &Prepared, rsrc2: [u32; 2], base_inst: Option<u16>, fe2_want: u32) -> GpuDrawRun {
        let roots = |k: usize, p: &Prepared| d.stages[k].run_roots.iter().map(|&r| (r, super::super::gpures::root_value(r, &p.user))).collect();
        GpuDrawRun {
            pair,
            templates: [vs.sgpr_data.clone(), ps.sgpr_data.clone()],
            users: [vs.tr.spec.user_sgprs as usize, ps.tr.spec.user_sgprs as usize],
            rsrc2,
            roots: [roots(0, vs), roots(1, ps)],
            items: [d.stages[0].item_roots.clone(), d.stages[1].item_roots.clone()],
            stages: [vs.clone(), ps.clone()],
            run_user: [d.stages[0].run_user, d.stages[1].run_user],
            first_user: [std::array::from_fn(|i| vs.user.get(i).copied().unwrap_or(0)), std::array::from_fn(|i| ps.user.get(i).copied().unwrap_or(0))],
            base_inst,
            fe2_want,
        }
    }
}

/// [runs opened, draws appended, runs that could not append (opened
/// without room), appends refused (another index buffer, images, a
/// recording meanwhile...); runs that could not append by why: a clear,
/// no room in the ring, indices at an offset not a multiple of their size].
static BATCH_DRAWS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The alignment of a draw run's index binding when first indices from
/// offset 0 would pass u32 (`draw_run_open`).
const INDEX_BASE_ALIGN: u64 = 1 << 30;

/// The first index of a draw whose indices are at byte `o` of buffer `b`
/// (`size` bytes each, `count` of them) in a run whose index binding is
/// `run` (`DrawRun::index`); None: it cannot join the run.
fn run_first_index(run: Option<(hal::Buffer, u32, u64)>, b: hal::Buffer, o: u64, size: u32, count: u32) -> Option<u32> {
    let (rb, rsize, base) = run?;
    if rb != b || rsize != size || o < base || (o - base) % size as u64 != 0 {
        return None;
    }
    let first = (o - base) / size as u64;
    (first + count as u64 <= u32::MAX as u64).then_some(first as u32)
}

/// Status part: `BATCH_DRAWS`.
pub(super) fn batch_line() -> String {
    let v: Vec<u64> = BATCH_DRAWS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if v[0] == 0 {
        return String::new();
    }
    format!(
        "    batched draws (GPU-resolved pairs): {} runs, {} draws appended ({:.1} per run), {} runs without room to append (a clear {}, no room in the ring {}, indices at an offset not a multiple of their size {}), {} appends refused ({} of them for their size)\n",
        v[0],
        v[1],
        (v[0] + v[1]) as f64 / v[0] as f64,
        v[2],
        v[4],
        v[5],
        v[6],
        v[3],
        APPEND_HUGE.load(Ordering::Relaxed)
    )
}

impl Exec {
    /// Records a batched pair's draw as a new run: its count, arguments and
    /// table in the SGPR data ring (`ring`, which the stages bind whole), the
    /// table's offset as push constant byte 0 (the vertex stage reads its
    /// draw's entry by DrawIndex), the index buffer bound at a base, offset 0
    /// or the 1 GiB boundary below the draw's indices when first indices
    /// (u32) do not reach them from 0 (front end 2's mirror spans 32 GiB),
    /// each draw's first index its byte offset from there / size (at its own
    /// offset and not appendable if not a multiple), one indirect-count draw.
    #[allow(clippy::too_many_arguments)]
    fn draw_run_open(&mut self, cmd: hal::CmdBuffer, layout: hal::PipelineLayout, a: &DrawArgs, base_vertex: i32, index: Option<(hal::Buffer, u64, u32)>, rings: [hal::Buffer; 2], at: [u64; 2], appendable: bool, gpu: Option<Box<GpuDrawRun>>) -> Result<(), String> {
        // (The table in the vertex stage's ring: before 2026-12-01 it went to the pixel stage's,
        // the ring its data happened to land in; when the 512 KiB video-memory ring filled
        // between the two stages, the vertex stage read its table entry from the other ring and
        // its draws read wild addresses: FINDINGS.md 2026-12-01 "Item runs".)
        let [ring, ps_ring] = rings;
        let which = if self.slots[self.cur].rings[1].is_some_and(|r| r.0 == ring) { 1 } else { 0 };
        let rec = if index.is_some() { 5u64 } else { 4 };
        let mut max = DRAW_RUN_MAX as u64;
        let off = loop {
            let bytes = 16 + 4 * (rec + rdna::translate::BATCH_DRAW_ENTRY_DWORDS as u64) * max;
            if let Some(o) = self.ring_alloc(which, bytes) {
                break o;
            }
            if max == 1 {
                return Err("SGPR data ring exhausted (batched draw run)".into());
            }
            max = 1;
        };
        let Some((_, ring_ptr)) = self.slots[self.cur].rings[which] else { return Err("no SGPR data ring".into()) };
        let args_off = off + 16;
        let table_off = args_off + 4 * rec * max;
        let (index, first, at_base) = match index {
            Some((b, o, size)) if o % size as u64 == 0 => {
                let base = if o / size as u64 + a.count as u64 <= u32::MAX as u64 { 0 } else { o & !(INDEX_BASE_ALIGN - 1) };
                (Some((b, base, size)), ((o - base) / size as u64) as u32, true)
            }
            Some((b, o, size)) => (Some((b, o, size)), 0, false),
            None => (None, 0, true),
        };
        if !appendable {
            BATCH_DRAWS[4].fetch_add(1, Ordering::Relaxed);
        } else if max == 1 {
            BATCH_DRAWS[5].fetch_add(1, Ordering::Relaxed);
        } else if !at_base {
            BATCH_DRAWS[6].fetch_add(1, Ordering::Relaxed);
        }
        let appendable = appendable && max > 1 && at_base;
        // (`DS_GPU_CHECKPOINTS=1`: a GPU-resolved run gets a number, its checkpoint before its
        // multi-draw, and a record; a hang then names the run and what it held.)
        let seq = if gpu.is_some() && hal::checkpoints_on() {
            let s = RUN_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
            hal::checkpoint(cmd, hal::mark::RUN, s);
            let mut g = RUN_LOG.lock();
            if g.len() >= RUN_LOG_MAX {
                g.pop_front();
            }
            g.push_back(RunRec {
                seq: s,
                exec: self.name.clone(),
                batch: self.batch_count,
                pair: gpu.as_ref().map_or((0, 0), |g| g.pair),
                n: 1,
                max: max as u32,
                index: index.map(|(_, base, size)| (size, base)),
                big: a.count as u64 * a.instances.max(1) as u64,
                big_at: 0,
                first_lo: first,
                end_hi: first as u64 + a.count as u64,
                vertex_lo: base_vertex,
                vertex_hi: base_vertex,
                inst_hi: a.instances,
            });
            s
        } else {
            0
        };
        unsafe {
            let count = ring_ptr.add(off as usize) as *mut u32;
            let args = ring_ptr.add(args_off as usize) as *mut u32;
            let table = ring_ptr.add(table_off as usize) as *mut u32;
            if index.is_some() {
                for (k, v) in [a.count, a.instances, first, base_vertex as u32, a.first_instance].into_iter().enumerate() {
                    args.add(k).write(v);
                }
            } else {
                for (k, v) in [a.count, a.instances, base_vertex as u32, a.first_instance].into_iter().enumerate() {
                    args.add(k).write(v);
                }
            }
            table.write((at[0] / 4) as u32);
            table.add(1).write((at[1] / 4) as u32);
            count.write(1);
            let t = (table_off / 4) as u32;
            super::push_translated(cmd, layout, hal::ShaderStages::VERTEX | hal::ShaderStages::FRAGMENT, &t.to_le_bytes());
            match index {
                Some((b, o, size)) => {
                    let ty = if size == 4 { hal::IndexType::U32 } else { hal::IndexType::U16 };
                    hal::Cmd::raw(cmd).bind_index_buffer(b, o, ty);
                    hal::Cmd::raw(cmd).draw_indexed_indirect_count(ring, args_off, ring, off, max as u32, 20);
                }
                None => hal::Cmd::raw(cmd).draw_indirect_count(ring, args_off, ring, off, max as u32, 16),
            }
            if index.is_some() {
                // The index binding moved off the draw before's.
                self.repeat = None;
            }
            self.draw_run = Some(DrawRun {
                batch: self.batch_count,
                uses: 0,
                fresh: true,
                ring,
                ps_ring,
                count,
                args,
                table,
                n: 1,
                max: max as u32,
                index: index.map(|(b, base, size)| (b, size, base)),
                appendable,
                gpu,
                seq,
                unseen: super::unseen::DRAW,
            });
        }
        BATCH_DRAWS[0].fetch_add(1, Ordering::Relaxed);
        if !appendable {
            BATCH_DRAWS[2].fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    /// A GPU-resolved pair's draw right after the last draw of its open run
    /// (`GpuDrawRun`) with the run's context state: when its run roots hold
    /// the run's values, its per-item chains' pages and ranges are in the
    /// page table, the run's images have no pending work and its indices lie
    /// in the run's index buffer, its arguments, table entry and SGPR data
    /// (the run's first draw's, with its own user data) are appended to the
    /// run, before any preparation: no stage is resolved, synced or bound on
    /// the CPU. None: the full path records it (a new run).
    pub(super) fn draw_gpu_append(&mut self, cp: &Cp, a: &DrawArgs, vs_addr: u64, ps_addr: u64) -> Result<Option<bool>, String> {
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::Draw);
        let _detail = crate::gpu::timeline::detail("record: GPU draw append");
        if diag_full_path() {
            return Ok(None);
        }
        let Some(mut run) = self.draw_run.take() else { return Ok(None) };
        let r = self.draw_gpu_append_to(&mut run, cp, a, vs_addr, ps_addr);
        self.draw_run = Some(run);
        r
    }

    fn draw_gpu_append_to(&mut self, r: &mut DrawRun, cp: &Cp, a: &DrawArgs, vs_addr: u64, ps_addr: u64) -> Result<Option<bool>, String> {
        let stats = &super::GPU_DRAW_APPENDS;
        // Step times of appends (`DS_STEP_LAPS`): checks, imports, image
        // hazards, indices, SGPR data and arguments.
        let mut t = super::laps().then(std::time::Instant::now);
        let mut laps = [0u64; 5];
        let mut mark = |k: usize| {
            if let Some(t0) = t.as_mut() {
                let now = std::time::Instant::now();
                laps[k] = (now - *t0).as_nanos() as u64;
                *t0 = now;
            }
        };
        let at = (self.batch_count, self.cmd_uses.get());
        let Some(g) = r.gpu.as_ref() else { return Ok(None) };
        if g.stages.iter().any(|p| p.has_resident_tables()) { return Ok(None); }
        if g.pair != (vs_addr, ps_addr) || !r.appendable || r.fresh || (r.batch, r.uses) != at || r.n >= r.max || r.index.is_some() != a.index.is_some() || a.base_inst != g.base_inst || self.rendering.is_none() || self.stopped || [cp.reg(Space::Sh, 0x8B), cp.reg(Space::Sh, 0x0B)] != g.rsrc2 {
            stats[3].fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        let vs_user: [u32; 32] = std::array::from_fn(|i| cp.reg(Space::Sh, 0x8C + i as u32));
        let ps_user: [u32; 32] = std::array::from_fn(|i| cp.reg(Space::Sh, 0x0C + i as u32));
        let users: [&[u32]; 2] = [&vs_user[..g.users[0].min(32)], &ps_user[..g.users[1].min(32)]];
        if (0..2).any(|k| g.roots[k].iter().any(|&(root, v)| super::super::gpures::root_value(root, users[k]) != v) || (0..32).any(|j| g.run_user[k] & (1 << j) != 0 && users[k].get(j).copied().unwrap_or(0) != g.first_user[k][j])) {
            stats[1].fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        // The guest memory the run's first draw was resolved from, unchanged:
        // a CP write between draws (no command recorded) rewrites a run root's
        // block in place (a 4x4 transform at the same pointer, `DS_GPU_VERIFY`),
        // which the copied SGPR data would miss.
        if !shaders::words_unchanged(&g.stages[0]) || !shaders::words_unchanged(&g.stages[1]) {
            stats[1].fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        // (A draw of absurd size goes to the full path, which logs it: `APPEND_HUGE`.)
        if a.count as u64 * a.instances.max(1) as u64 >= HUGE_DRAW {
            APPEND_HUGE.fetch_add(1, Ordering::Relaxed);
            stats[3].fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        mark(0);
        if super::super::fe2::on() {
            // Front end 2 (stage F3): the run's bindings were checked for the
            // view its first draw had; this draw's per-item chains are placed
            // now.
            if self.fe2_want(crate::gpu::precache::epoch() as u32) > g.fe2_want {
                super::F3_REFUSED[super::F3_VIEW].fetch_add(1, Ordering::Relaxed);
                stats[3].fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
            for k in 0..2 {
                let st = &g.stages[k];
                if self.fe2_gpu_ranges(&st.found, st.addr, users[k]).is_err() {
                    stats[3].fetch_add(1, Ordering::Relaxed);
                    return Ok(None);
                }
            }
        } else {
            for k in 0..2 {
                let st = &g.stages[k];
                if !super::gpu_pages_mapped(&g.items[k], users[k]) || !super::gpu_res_imported(&st.found, st.addr, st.tr.spec.gpu_res, users[k]) {
                    stats[3].fetch_add(1, Ordering::Relaxed);
                    return Ok(None);
                }
            }
        }
        if gpu_verify() {
            self.gpu_draw_verify(cp, g);
        }
        mark(1);
        // Pending work on the run's images, as for a batched draw (the
        // textures' CPU writes were checked by the run's first draw).
        let mut used = std::mem::take(&mut self.keys_scratch);
        used.clear();
        if let Some(rd) = &self.rendering {
            used.extend(rd.colors.iter().flatten().chain(rd.depth.iter()).map(|t| t.key));
        }
        let pending = super::image_hazards(&[&g.stages[0], &g.stages[1]], &mut used);
        let pending = self.held_hit(&used) || pending;
        self.keys_scratch = used;
        if pending {
            stats[3].fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        mark(2);
        // Indices, placed as the full path places them: in the run's buffer.
        let base_vertex = a.base_vertex.unwrap_or(indx_offset(cp));
        let first = match a.index {
            Some((addr, size)) => {
                let bytes = a.count as u64 * size as u64;
                let h = self.home_bind(addr, bytes, false, super::HomeUse::Index);
                if h.is_none() {
                    self.sync_for(&[(addr, bytes)], SYNC_DRAW_INDICES);
                }
                if self.stopped {
                    return Err(super::STOPPED.into());
                }
                if let Some(h) = &h {
                    if !self.keep_home(h.0, h.3.as_ref()) {
                        stats[2].fetch_add(1, Ordering::Relaxed);
                        return Ok(None);
                    }
                }
                self.flush_resident(Some(&[(addr, bytes)]))?;
                let snap = h.as_ref().map(|h| (h.0, h.1, 0)).or_else(|| self.pre_copy(addr, bytes).or_else(|| self.snapshot(addr, bytes, crate::gpu::tune::snap_index())));
                let (b, o) = match snap {
                    Some((b, off, bias)) => (b, off + bias),
                    None => {
                        let Some((buffer, start, _)) = super::span(addr, bytes) else {
                            stats[2].fetch_add(1, Ordering::Relaxed);
                            return Ok(None);
                        };
                        if let Some(s) = super::CP_WRITES.latest(&[(addr, bytes)]) {
                            self.submit_behind(s);
                        }
                        (buffer, addr - start)
                    }
                };
                let Some(first) = run_first_index(r.index, b, o, size, a.count) else {
                    stats[2].fetch_add(1, Ordering::Relaxed);
                    return Ok(None);
                };
                first
            }
            None => 0,
        };
        if (self.batch_count, self.cmd_uses.get()) != at || self.rendering.is_none() || self.stopped {
            stats[3].fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        mark(3);
        // Both stages' SGPR data: the run's first draw's with this draw's
        // user data, each in its stage's ring (the stages bind them whole).
        let mut items = [0u64; 2];
        for k in 0..2 {
            let want = if k == 0 { r.ring } else { r.ps_ring };
            let which = if self.slots[self.cur].rings[1].is_some_and(|x| x.0 == want) { 1 } else { 0 };
            let bytes = 4 * g.templates[k].len() as u64;
            let Some(off) = self.ring_alloc(which, bytes) else {
                stats[3].fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            };
            let Some((ring, rp)) = self.slots[self.cur].rings[which] else { return Ok(None) };
            if ring != want {
                stats[3].fetch_add(1, Ordering::Relaxed);
                return Ok(None);
            }
            unsafe {
                let dst = rp.add(off as usize) as *mut u32;
                std::ptr::copy_nonoverlapping(g.templates[k].as_ptr(), dst, g.templates[k].len());
                std::ptr::copy_nonoverlapping(users[k].as_ptr(), dst, users[k].len().min(g.templates[k].len()));
            }
            items[k] = off;
        }
        unsafe {
            let n = r.n as usize;
            if r.index.is_some() {
                let e = r.args.add(5 * n);
                for (k, v) in [a.count, a.instances, first, base_vertex as u32, a.first_instance].into_iter().enumerate() {
                    e.add(k).write(v);
                }
            } else {
                let e = r.args.add(4 * n);
                for (k, v) in [a.count, a.instances, base_vertex as u32, a.first_instance].into_iter().enumerate() {
                    e.add(k).write(v);
                }
            }
            let t = r.table.add(rdna::translate::BATCH_DRAW_ENTRY_DWORDS as usize * n);
            t.write((items[0] / 4) as u32);
            t.add(1).write((items[1] / 4) as u32);
            r.n += 1;
            r.count.write(r.n);
        }
        if r.seq != 0 {
            run_log_note(r.seq, a, first, base_vertex, r.n - 1);
        }
        self.batch_shaders.push(super::DRAW_KEY | ps_addr);
        self.unseen.recorded(r.unseen);
        stats[0].fetch_add(1, Ordering::Relaxed);
        DRAWN.fetch_add(1, Ordering::Relaxed);
        mark(4);
        if t.is_some() {
            let l = &super::GPU_APPEND_LAPS;
            l[0].fetch_add(1, Ordering::Relaxed);
            for (k, ns) in laps.iter().enumerate() {
                l[1 + k].fetch_add(*ns, Ordering::Relaxed);
            }
        }
        Ok(Some(true))
    }

    /// `DS_GPU_VERIFY=1` (diagnosis): an appended draw's stages prepared as
    /// the full path would prepare them, compared with what the append takes
    /// from the run's first draw: the data of the loads the CPU resolves for
    /// the run, the run's descriptors, and per item a formatted buffer's
    /// format and whether its data is GPU-written. The first differences are
    /// logged with the pair (counted in `GPU_VERIFY`).
    fn gpu_draw_verify(&mut self, cp: &Cp, g: &GpuDrawRun) {
        let masks = [(g.stages[0].tr.spec.gpu_loads, g.stages[0].tr.spec.gpu_res), (g.stages[1].tr.spec.gpu_loads, g.stages[1].tr.spec.gpu_res)];
        let fresh = {
            let _b = shaders::batched_draw(true);
            let _m = shaders::gpu_draw_masks(Some(masks));
            let vs = match g.base_inst {
                Some(s) => shaders::with_base_instance(s, || shaders::prepare_ngg(cp)),
                None => shaders::prepare_ngg(cp),
            };
            match (vs, shaders::prepare_ps(cp)) {
                (Ok(v), Ok(p)) => [v, p],
                _ => return,
            }
        };
        let v = &super::GPU_VERIFY;
        v[0].fetch_add(1, Ordering::Relaxed);
        let mut found: Vec<String> = Vec::new();
        for k in 0..2 {
            let (first, now) = (&g.stages[k], &fresh[k]);
            if !std::sync::Arc::ptr_eq(&first.found.tr, &now.found.tr) && first.tr.key != now.tr.key {
                // Which part of the specialization differs.
                let (a, b) = (&first.tr.spec, &now.tr.spec);
                let mut what: Vec<String> = Vec::new();
                for (i, (x, y)) in a.resources.iter().zip(b.resources.iter()).enumerate() {
                    if x != y {
                        what.push(format!("resource {i} {x:?} -> {y:?}{}", if i < 64 && a.gpu_res & (1u64 << i) != 0 { " (per item)" } else { "" }));
                    }
                }
                if a.resources.len() != b.resources.len() {
                    what.push("resource count".into());
                }
                let mut a2 = a.clone();
                a2.resources = b.resources.clone();
                if a2 != *b {
                    what.push(format!("other fields: {a2:?} -> {b:?}"));
                }
                found.push(format!("stage {k} ({:#x}) translated differently: {}", first.addr, what.join(", ")));
                continue;
            }
            // Load data the CPU resolves for the run.
            let mut at = rdna::translate::SGPR_DATA_USER as usize;
            for (j, l) in first.tr.plan.loads.iter().enumerate() {
                let n = l.dwords as usize;
                if j < 64 && first.tr.spec.gpu_loads & (1u64 << j) == 0 {
                    let (a, b) = (g.templates[k].get(at..at + n), now.sgpr_data.get(at..at + n));
                    if a != b {
                        found.push(format!("stage {k} ({:#x}) run load {j} ({:?}+{:#x} x{n}) differs: run {:x?}, now {:x?}", first.addr, l.ptr, l.offset, a, b));
                    }
                }
                at += n;
            }
            // The run's descriptors; per-item buffers' formats and data.
            for (i, (r0, r1)) in first.resources.iter().zip(now.resources.iter()).enumerate() {
                let item = i < 64 && first.tr.spec.gpu_res & (1u64 << i) != 0;
                if !item && r0 != r1 {
                    found.push(format!("stage {k} ({:#x}) run resource {i} differs: run {r0:?}, now {r1:?}", first.addr));
                }
                if let (true, shaders::Resolved::Buffer(vb)) = (item, r1) {
                    if first.tr.plan.resources[i].formatted {
                        if let Some(rdna::translate::ResSpec::Buffer { format, dst_sel }) = first.tr.spec.resources.get(i) {
                            if vb.format != *format || vb.dst_sel != *dst_sel {
                                found.push(format!("stage {k} ({:#x}) item buffer {i} format {}/{:#x} against the translation's {format}/{dst_sel:#x}", first.addr, vb.format, vb.dst_sel));
                            }
                        }
                    }
                    let (a, n) = (vb.base, vb.extent().max(4));
                    let rr = [(a, n)];
                    if super::super::homes::overlaps(a, n) || self.overlaps_pending(&rr) || super::INFLIGHT.latest(&rr).is_some() || super::CP_WRITES.latest(&rr).is_some() {
                        found.push(format!("stage {k} ({:#x}) item buffer {i} at {a:#x}+{n:#x} is GPU-written data", first.addr));
                    }
                }
            }
        }
        if !found.is_empty() {
            let n = v[1].fetch_add(1, Ordering::Relaxed);
            if n < 40 {
                crate::info!("gpu[{}]: GPU-resolved draw of vs {:#x} ps {:#x} (verify): {}", self.name, g.pair.0, g.pair.1, found.join("; "));
            }
        }
    }

    /// A GPU-resolved pair's draw recorded in full: whether a per-item
    /// buffer's data is where the CPU path would not read guest memory (a
    /// video-memory home, pending GPU or CP writes, a resident shadow) or
    /// not imported; the first such finding.
    pub(super) fn gpu_draw_check(&mut self, vs: &Prepared, ps: &Prepared) -> Option<String> {
        for p in [vs, ps] {
            for (i, r) in p.resources.iter().enumerate().take(64) {
                if p.tr.spec.gpu_res & (1u64 << i) == 0 {
                    continue;
                }
                let Resolved::Buffer(v) = r else { continue };
                let (a, n) = (v.base, v.extent().max(4));
                let rr = [(a, n)];
                let what = if super::super::homes::overlaps(a, n) {
                    "in a video-memory home"
                } else if self.overlaps_pending(&rr) || super::INFLIGHT.latest(&rr).is_some() || super::CP_WRITES.latest(&rr).is_some() {
                    "written by pending GPU or CP work"
                } else if self.resident.iter().any(|x| x.guest < a + n && a < x.guest + x.range) {
                    "in a resident shadow"
                } else if super::span(a, n).is_none() {
                    "not imported"
                } else {
                    continue;
                };
                return Some(format!("{:#x}'s buffer {i} at {a:#x}+{n:#x} is {what}", p.addr));
            }
        }
        None
    }

}

/// `profile reset`: the draw statistics of this module.
pub(super) fn reset_draw_stats() {
    for c in DRAW_DIFFS.iter().chain(CONSEC_DIFFS.iter()).chain(BATCH_CANDS.iter()).chain(PREP_REPEAT.iter()).chain(DELTA.iter()).chain(DELTA_VERIFY.iter()).chain(DELTA_BIND.iter()).chain(STEPS_SPLIT.iter().flatten()) {
        c.store(0, Ordering::Relaxed);
    }
}

/// The draw-difference statistics (`DRAW_DIFFS`, `CONSEC_DIFFS`): with
/// `DS_PROFILE_GPU=1` or `DS_DRAW_STATS=1` (without the timestamps of the
/// former, which keep timed draws from `draw_repeat`).
fn draw_stats() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::profiling() || std::env::var("DS_DRAW_STATS").ok().as_deref() == Some("1"))
}

/// Draws after a draw of the same programs on the same executor, by what
/// differs: [nothing, the user data only, buffer resources (images the
/// same), image resources]; and draws of other programs (profiling).
static DRAW_DIFFS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
/// The same for draws right after the draw before them (nothing recorded
/// between, the same context state): [nothing different, the user data
/// only, buffer resources, image resources].
static CONSEC_DIFFS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A draw's programs and hashes of its buffer resources, image and sampler
/// resources and user data.
fn draw_sig(vs: &shaders::Prepared, ps: Option<&shaders::Prepared>) -> [u64; 5] {
    use std::hash::{Hash, Hasher};
    let (mut hb, mut hi, mut hu) = (std::collections::hash_map::DefaultHasher::new(), std::collections::hash_map::DefaultHasher::new(), std::collections::hash_map::DefaultHasher::new());
    for p in std::iter::once(vs).chain(ps) {
        for r in p.resources.iter() {
            match r {
                shaders::Resolved::Buffer(v) => v.hash(&mut hb),
                shaders::Resolved::Global(a, n) => (a, n).hash(&mut hb),
                shaders::Resolved::Image(t) => t.hash(&mut hi),
                shaders::Resolved::ImageTable(e) => e.hash(&mut hi),
                shaders::Resolved::Sampler(sm) => sm.hash(&mut hi),
                shaders::Resolved::ResidentTable { base, count, stride, class } => (base, count, stride, class).hash(&mut hi),
            }
        }
        let n = p.sgpr_data.len().min(rdna::translate::SGPR_DATA_USER as usize);
        p.sgpr_data[..n].hash(&mut hu);
    }
    [vs.addr, ps.map_or(0, |p| p.addr), hb.finish(), hi.finish(), hu.finish()]
}

/// Batched-draw candidates (right after a like draw, buffers differing):
/// [arguments read by the CPU or none, GPU-read arguments 20 bytes after the
/// draw before's, at the same address, elsewhere; the same index base, one
/// within 64 MiB, farther, not indexed].
static BATCH_CANDS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

fn note_draw_diff(last: &mut [u64; 5], sig: [u64; 5], consecutive: bool) -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    let k = if sig[0] != last[0] || sig[1] != last[1] {
        4
    } else if sig[2] == last[2] && sig[3] == last[3] {
        if sig[4] == last[4] { 0 } else { 1 }
    } else if sig[3] == last[3] {
        2
    } else {
        3
    };
    DRAW_DIFFS[k].fetch_add(1, Relaxed);
    if consecutive && k < 4 {
        CONSEC_DIFFS[k].fetch_add(1, Relaxed);
    }
    *last = sig;
    k
}

/// Diagnosis (`DS_IMM_CHECK=<hex vertex program address>`, 2026-11-19): that program's draws (a
/// pass-through vertex program: position xyz through the buffer descriptor in user data 0-3,
/// colour xyzw through 4-7) have their positions read from guest memory as they are recorded;
/// non-finite ones and ones beyond 1e3 are logged (`imm check:`), with the first draws' as
/// samples.
fn imm_check() -> Option<u64> {
    static D: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("DS_IMM_CHECK").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()))
}

/// `DS_IMM_CHECK`: [draws checked, draws with a bad position, lines logged, rechecks, data
/// changed at a recheck, changes logged].
pub static IMM_CHECKS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `DS_IMM_CHECK`'s recheck: the checked draws' positions as recorded (draw number, ms, base,
/// the first four vertices' 48 bytes), looked at again 4-40 ms later.
static IMM_SNAPS: parking_lot::Mutex<std::collections::VecDeque<(u64, f64, u64, [u32; 12])>> = parking_lot::Mutex::new(std::collections::VecDeque::new());

fn imm_recheck(now: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut g = IMM_SNAPS.lock();
    while let Some(&(k, at, base, then)) = g.front() {
        if now - at < 4.0 {
            break;
        }
        g.pop_front();
        if now - at > 40.0 || !super::super::cp::guest_readable(base, 48) {
            continue;
        }
        let cur: [u32; 12] = std::array::from_fn(|i| unsafe { std::ptr::read_volatile(::platform::guestspace::host(((base + 4 * i as u64)) as u64) as *const u32) });
        IMM_CHECKS[3].fetch_add(1, Relaxed);
        if cur != then {
            IMM_CHECKS[4].fetch_add(1, Relaxed);
            if IMM_CHECKS[5].fetch_add(1, Relaxed) < 300 {
                let f = |w: &[u32; 12]| w.chunks(3).map(|c| format!("{:.3},{:.3},{:.3}", f32::from_bits(c[0]), f32::from_bits(c[1]), f32::from_bits(c[2]))).collect::<Vec<_>>().join(" ");
                crate::info!("imm recheck: draw {k} at {base:#x} changed {:.1} ms after it was recorded: then {}; now {}", now - at, f(&then), f(&cur));
            }
        }
    }
}

fn imm_check_draw(cp: &Cp, args: &DrawArgs, prog: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let ud = |i: u32| cp.reg(Space::Sh, 0x8C + i);
    let (d0, d1, d2, d3) = (ud(0), ud(1), ud(2), ud(3));
    let base = d0 as u64 | ((d1 & 0xFFFF) as u64) << 32;
    let stride = ((d1 >> 16) & 0x3FFF) as u64;
    let n = args.count.min(16) as u64;
    let first = args.base_vertex.unwrap_or(0).max(0) as u64;
    let k = IMM_CHECKS[0].fetch_add(1, Relaxed);
    let mut bad = Vec::new();
    let mut all = Vec::new();
    for i in 0..n {
        let a = base + (first + i) * stride;
        if !super::super::cp::guest_readable(a, 12) {
            bad.push(format!("v{i} unreadable at {a:#x}"));
            continue;
        }
        let p: [f32; 3] = unsafe { [std::ptr::read_volatile(::platform::guestspace::host(a as u64) as *const f32), std::ptr::read_volatile(::platform::guestspace::host(((a + 4)) as u64) as *const f32), std::ptr::read_volatile(::platform::guestspace::host(((a + 8)) as u64) as *const f32)] };
        if p.iter().any(|x| !x.is_finite() || x.abs() > 1e3) {
            bad.push(format!("v{i} {p:?} at {a:#x}"));
        }
        all.push(format!("{:.3},{:.3},{:.3}", p[0], p[1], p[2]));
    }
    let cbase = ud(4) as u64 | ((ud(5) & 0xFFFF) as u64) << 32;
    let now = crate::log::elapsed_ms();
    imm_recheck(now);
    if stride == 12 && n >= 4 && super::super::cp::guest_readable(base + first * 12, 48) {
        let a = base + first * 12;
        let snap: [u32; 12] = std::array::from_fn(|i| unsafe { std::ptr::read_volatile(::platform::guestspace::host(((a + 4 * i as u64)) as u64) as *const u32) });
        let mut g = IMM_SNAPS.lock();
        if g.len() < 4096 {
            g.push_back((k, now, a, snap));
        }
    }
    if !bad.is_empty() {
        IMM_CHECKS[1].fetch_add(1, Relaxed);
        if IMM_CHECKS[2].fetch_add(1, Relaxed) < 300 {
            crate::info!("imm check: draw {k} of {prog:#x}: V# {d0:08x} {d1:08x} {d2:08x} {d3:08x} (base {base:#x}, stride {stride}, colours at {cbase:#x}), count {} first {first}: bad {}; all {}", args.count, bad.join("; "), all.join(" "));
        }
    } else if k < 6 || k % 20000 == 0 {
        crate::info!("imm check: draw {k} of {prog:#x} (sample): V# {d0:08x} {d1:08x} {d2:08x} {d3:08x} (base {base:#x}, stride {stride}, colours at {cbase:#x}), count {} first {first}: {}", args.count, all.join(" "));
    }
}

/// `DS_SKIP_NGG` / `DS_SKIP_PS`: code-hash ranges `[lo, hi)` (a single hash stands for itself).
fn skip_ranges() -> &'static (Vec<(u64, u64)>, Vec<(u64, u64)>) {
    static S: std::sync::OnceLock<(Vec<(u64, u64)>, Vec<(u64, u64)>)> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let p = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
        let ranges = |var: &str| -> Vec<(u64, u64)> {
            std::env::var(var).map_or(Vec::new(), |v| {
                v.split(';')
                    .filter(|e| !e.trim().is_empty())
                    .filter_map(|e| match e.split_once('-') {
                        Some((a, b)) => Some((p(a)?, p(b)?)),
                        None => p(e).map(|a| (a, a.saturating_add(1))),
                    })
                    .collect()
            })
        };
        let r = (ranges("DS_SKIP_NGG"), ranges("DS_SKIP_PS"));
        if !r.0.is_empty() || !r.1.is_empty() {
            crate::info!("gpu: draws left out by program code hash (`DS_SKIP_NGG` {:x?}, `DS_SKIP_PS` {:x?})", r.0, r.1);
        }
        r
    })
}

fn skip_progs_on() -> bool {
    let r = skip_ranges();
    !r.0.is_empty() || !r.1.is_empty()
}

thread_local! {
    /// Programs this thread has left out (each logged once a thread).
    static SKIPPED_PROGS: std::cell::RefCell<std::collections::HashSet<u64>> = std::cell::RefCell::new(std::collections::HashSet::new());
}

fn skip_by_program(cp: &Cp) -> bool {
    let (ngg, ps) = skip_ranges();
    let inside = |r: &[(u64, u64)], addr: u64| -> Option<u64> {
        if r.is_empty() || addr == 0 {
            return None;
        }
        let h = super::super::shaders::program_hash(addr).ok()?;
        r.iter().any(|&(lo, hi)| h >= lo && h < hi).then_some(h)
    };
    let (na, pa) = (shaders::ngg_addr(cp), shaders::ps_addr_run(cp));
    let hit = inside(ngg, na).map(|h| ("NGG", h, na)).or_else(|| inside(ps, pa).map(|h| ("pixel", h, pa)));
    match hit {
        Some((k, h, a)) => {
            if SKIPPED_PROGS.with(|s| s.borrow_mut().insert(h)) {
                crate::info!("gpu: draws of the {k} program {h:#018x} (at {a:#x}) left out");
            }
            true
        }
        None => false,
    }
}

fn skip_depth() -> Option<u64> {
    static D: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("DS_SKIP_DEPTH").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()))
}

/// Diagnosis (`DS_VIEW_CENSUS=<hex lo>-<hex hi>`): the words a draw's stages read inside that
/// range (the title's per-view block: one version per pass), kept per (frame: the graphics CP's
/// flips executed, depth target, colour target 0) by address; from frame 300 on, a frame's
/// target pair whose draws read two values at one address is logged once the frame is 3 behind
/// (`view census: ...`: the addresses that differ, each value's draws, first vertex program and
/// recording threads; at most 400 lines).
fn view_census_range() -> Option<(u64, u64)> {
    static R: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        let v = std::env::var("DS_VIEW_CENSUS").ok()?;
        let (a, b) = v.split_once('-')?;
        let p = |x: &str| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok();
        Some((p(a)?, p(b)?))
    })
}

/// A value's draws: [count, first vertex program], the recording threads seen.
type ViewValue = (u64, u64, Vec<String>);
#[allow(clippy::type_complexity)]
static VIEW_CENSUS: parking_lot::Mutex<Option<std::collections::BTreeMap<u64, HashMap<(u64, u64, [u32; 4]), std::collections::BTreeMap<u64, HashMap<u32, ViewValue>>>>>> = parking_lot::Mutex::new(None);
static VIEW_CENSUS_LOGGED: AtomicU64 = AtomicU64::new(0);
/// Minority signatures logged so far (pass, value, vertex program) -> times: each at most 30.
#[allow(clippy::type_complexity)]
static VIEW_CENSUS_SIGS: parking_lot::Mutex<Option<HashMap<(u64, u64, [u32; 4], u32, u64), u32>>> = parking_lot::Mutex::new(None);

fn note_view_census(cp: &Cp, lo: u64, hi: u64, vs: &shaders::Prepared, ps: Option<&shaders::Prepared>) {
    let frame = super::super::FRAMES.load(Ordering::Relaxed);
    if frame < 300 {
        return;
    }
    let mut seen: Vec<(u64, u32)> = Vec::new();
    for p in std::iter::once(vs).chain(ps) {
        let mut k = 0usize;
        for &(a, len) in &p.found.reads {
            let m = (len / 4) as usize;
            for j in 0..m {
                let addr = a + 4 * j as u64;
                if addr >= lo && addr < hi {
                    if let Some(&w) = p.found.words.get(k + j) {
                        seen.push((addr, w));
                    }
                }
            }
            k += m;
        }
    }
    if seen.is_empty() {
        return;
    }
    let depth = depth_surface(cp).map_or(0, |s| s.base);
    let cb0 = (ctx_reg(cp, 0x28C60) as u64) << 8 | ((ctx_reg(cp, 0x28E40) as u64 & 0xFF) << 40);
    // (The viewport too: a shadow atlas's cascades share a depth target, each with its own view.)
    let vport = [ctx_reg(cp, 0x2843C), ctx_reg(cp, 0x28440), ctx_reg(cp, 0x28444), ctx_reg(cp, 0x28448)];
    let thread = crate::log::thread_name();
    let mut g = VIEW_CENSUS.lock();
    let m = g.get_or_insert_with(std::collections::BTreeMap::new);
    let t = m.entry(frame).or_default().entry((depth, cb0, vport)).or_default();
    for (addr, w) in seen {
        let e = t.entry(addr).or_default().entry(w).or_insert_with(|| (0, vs.addr, Vec::new()));
        e.0 += 1;
        if e.2.len() < 4 && !e.2.contains(&thread) {
            e.2.push(thread.clone());
        }
    }
    // Frames 3 behind: logged where an address read two values, then dropped.
    while let Some((&f, _)) = m.iter().next() {
        if f + 3 > frame {
            break;
        }
        let targets = m.remove(&f).unwrap();
        for ((d, c, vp), addrs) in targets {
            let differing: Vec<(&u64, &HashMap<u32, ViewValue>)> = addrs.iter().filter(|(_, vals)| vals.len() > 1).collect();
            if differing.is_empty() || VIEW_CENSUS_LOGGED.load(Ordering::Relaxed) >= 2000 {
                continue;
            }
            // (Logged where one value holds most of the group's draws and others are few: the
            // shape of draws that took another pass's view.)
            let (_, vals0) = differing[0];
            let total: u64 = vals0.values().map(|x| x.0).sum();
            let top = vals0.values().map(|x| x.0).max().unwrap_or(0);
            if top * 10 < total * 7 {
                continue;
            }
            VIEW_CENSUS_LOGGED.fetch_add(1, Ordering::Relaxed);
            let (a0, vals) = differing[0];
            let mut v: Vec<(&u32, &ViewValue)> = vals.iter().collect();
            v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
            // (Each minority signature at most 30 times: steady ones stop, rare ones stay.)
            {
                let mut sg = VIEW_CENSUS_SIGS.lock();
                let sm = sg.get_or_insert_with(HashMap::new);
                let mut fresh = false;
                for (w, x) in v.iter().skip(1) {
                    let n = sm.entry((d, c, vp, **w, x.1)).or_insert(0);
                    *n += 1;
                    if *n <= 30 {
                        fresh = true;
                    }
                }
                if !fresh {
                    continue;
                }
            }
            let parts: Vec<String> = v.iter().map(|(w, x)| format!("{w:08x}: {} draws (vs {:#x}; {})", x.0, x.1, x.2.join(" "))).collect();
            crate::info!("view census: frame {f} depth {d:#x} cb0 {c:#x} viewport {:08x} {:08x} {:08x} {:08x}: {} of {} addresses read two or more values; at {a0:#x}: {}", vp[0], vp[1], vp[2], vp[3], differing.len(), addrs.len(), parts.join("; "));
        }
    }
}

/// Draws with the programs and user data of a draw of a recent flip:
/// [draws, then per distance 1-4 flips back: such repeats, of them with
/// unchanged words read by their preparation] (`DS_DRAW_STATS`: a
/// cross-flip preparation cache's hits).
static PREP_REPEAT: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// [flip, the keys -> words hash of this flip and the four before].
#[allow(clippy::type_complexity)]
static PREP_SEEN: parking_lot::Mutex<(u64, [Option<HashMap<u64, u64>>; 5])> = parking_lot::Mutex::new((0, [None, None, None, None, None]));

fn note_prep_repeat(vs: &shaders::Prepared, ps: Option<&shaders::Prepared>) {
    let mut hk = super::super::fx::FxHasher::default();
    let mut hw = super::super::fx::FxHasher::default();
    for p in std::iter::once(vs).chain(ps) {
        p.addr.hash(&mut hk);
        p.user.hash(&mut hk);
        p.found.words.hash(&mut hw);
    }
    let (key, words) = (hk.finish(), hw.finish());
    let frame = super::super::FRAMES.load(Ordering::Relaxed);
    let mut g = PREP_SEEN.lock();
    if g.0 != frame {
        // One map per flip: the oldest dropped.
        g.1.rotate_right(1);
        g.1[0] = Some(HashMap::new());
        g.0 = frame;
    }
    PREP_REPEAT[0].fetch_add(1, Ordering::Relaxed);
    for d in 1..5 {
        if let Some(&w) = g.1[d].as_ref().and_then(|m| m.get(&key)) {
            PREP_REPEAT[2 * d - 1].fetch_add(1, Ordering::Relaxed);
            if w == words {
                PREP_REPEAT[2 * d].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    g.1[0].get_or_insert_with(HashMap::new).insert(key, words);
}

/// The status line of `PREP_REPEAT`.
pub(super) fn prep_repeat_line() -> String {
    let r: Vec<u64> = PREP_REPEAT.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    if r[0] == 0 {
        return String::new();
    }
    let parts: Vec<String> = (1..5).map(|d| format!("{d} back {:.1}% ({:.1}% with unchanged words)", 100.0 * r[2 * d - 1] as f64 / r[0] as f64, 100.0 * r[2 * d] as f64 / r[0] as f64)).collect();
    format!("    draws with the programs and user data of a draw of a recent flip (of {}): {}\n", r[0], parts.join(", "))
}

/// Status part: `DRAW_DIFFS`.
pub(super) fn draw_diff_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let v: Vec<u64> = DRAW_DIFFS.iter().map(|c| c.load(Relaxed)).collect();
    if v.iter().sum::<u64>() == 0 {
        return String::new();
    }
    let c: Vec<u64> = CONSEC_DIFFS.iter().map(|x| x.load(Relaxed)).collect();
    let b: Vec<u64> = BATCH_CANDS.iter().map(|x| x.load(Relaxed)).collect();
    format!(
        "    draws after a draw of the same programs (same executor): nothing different {}, the user data only {}, buffer resources (same images) {}, image resources {}; after other programs {}; right after it with the same context state (nothing recorded between): nothing different {}, the user data only {}, buffer resources {}, image resources {}; of the last, arguments by the CPU or none {}, GPU-read arguments next to the last's {}, at the same address {}, elsewhere {}; index base the same {}, within 64 MiB {}, farther {}, not indexed {}\n",
        v[0], v[1], v[2], v[3], v[4], c[0], c[1], c[2], c[3], b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]
    )
}


#[cfg(test)]
mod window_tests {
    use super::*;
    use rdna::translate::{POS_GL_Z, POS_NEG_X, POS_SCREEN, POS_XY_RAW, SCREEN_EXTENT};

    fn regs(r: &[(u32, u32)]) -> impl Fn(u32) -> u32 + '_ {
        move |a| r.iter().find(|x| x.0 == a).map_or(0, |x| x.1)
    }

    const DX: u32 = 1 << 19;

    /// The usual transform (all six enables, DX clip space): x = offset - scale, 2 scale wide;
    /// depth offset .. offset + scale; the stage does nothing.
    #[test]
    fn full_transform() {
        let r = [(0x28818, 0x43F), (0x28810, DX), (0x2843C, 960f32.to_bits()), (0x28440, 960f32.to_bits()), (0x28444, (-540f32).to_bits()), (0x28448, 540f32.to_bits()), (0x2844C, 1f32.to_bits())];
        let (vp, a) = window_transform(&regs(&r), (1920, 1080));
        assert!(a.is_none());
        assert_eq!((vp.x, vp.y, vp.width, vp.height, vp.min_depth, vp.max_depth), (0.0, 1080.0, 1920.0, -1080.0, 0.0, 1.0));
        assert_eq!(pos_xform(0x43F, DX, 960f32.to_bits()), 0);
    }

    /// A draw run once a sample lies at its first sample; one run once a pixel, or interpolating at
    /// the centre, or without multisampling, stays where it is.
    #[test]
    fn the_first_sample_of_a_draw_run_once_a_sample() {
        // (Black Flag's copy of the scene: samples at -4/16 and 4/16.)
        let r = [(0x28BE0, 0x21_0002), (0x28A48, 3), (0x286CC, 1), (0x28A4C, 1 << 16), (0x28804, 2 << 4), (0x28BF8, 0x44C4_4CCC)];
        assert_eq!(first_sample_at(&regs(&r), false), (-0.25, -0.25));
        for (reg, v) in [(0x28BE0, 0), (0x28A48, 2), (0x286CC, 2), (0x28A4C, 0), (0x28804, 0)] {
            let mut q = r;
            q.iter_mut().find(|x| x.0 == reg).unwrap().1 = v;
            assert_eq!(first_sample_at(&regs(&q), false), (0.0, 0.0), "register {reg:#x} {v:#x}");
        }
        let mut q = r;
        q[5].1 = 0x26;
        assert_eq!(first_sample_at(&regs(&q), false), (0.375, 0.125));
    }

    /// A draw tested against depth laid down at the pixel's centre stays there; one without a depth
    /// test, or whose test always passes, moves.
    #[test]
    fn a_depth_tested_draw_stays_where_its_depth_was_drawn() {
        let at = |depth: u32, tested| {
            let r = [(0x28BE0, 0x20_8002), (0x28A48, 3), (0x286CC, 0x3B01), (0x28A4C, 0x603_0000), (0x28804, 0x10_0222), (0x28BF8, 0x444C_C4CC), (0x28800, depth)];
            first_sample_at(&regs(&r), tested)
        };
        // (Modern Warfare 4's scene after its depth pass: EQUAL, then GREATER_OR_EQUAL, no writes.)
        for depth in [0x7002A3, 0x200223, 0x7002E3, 0x200263] {
            assert_eq!(at(depth, false), (0.0, 0.0), "depth control {depth:#x}");
            assert_eq!(at(depth, true), (-0.25, -0.25), "depth control {depth:#x}, as before");
        }
        // (Black Flag's copies of the scene: no test, or ALWAYS with depth written.)
        for depth in [0x700770, 0x700771, 0x700777, 0x7002F1] {
            assert_eq!(at(depth, false), (-0.25, -0.25), "depth control {depth:#x}");
        }
    }

    /// -1..1 clip-space z: the range spans offset - scale .. offset + scale (the stage moves z);
    /// a negative X scale: mirrored by the stage, the viewport |scale| wide at the same place.
    #[test]
    fn gl_depth_and_mirrored_x() {
        let r = [(0x28818, 0x43F), (0x2843C, (-100f32).to_bits()), (0x28440, 100f32.to_bits()), (0x28444, 50f32.to_bits()), (0x28448, 50f32.to_bits()), (0x2844C, 0.5f32.to_bits()), (0x28450, 0.5f32.to_bits())];
        let (vp, _) = window_transform(&regs(&r), (200, 100));
        assert_eq!((vp.x, vp.width, vp.min_depth, vp.max_depth), (0.0, 200.0, 0.0, 1.0));
        assert_eq!(pos_xform(0x43F, 0, (-100f32).to_bits()), POS_GL_Z | POS_NEG_X);
        // The mirror: x/w = 1 is screen 100 * 1 + 100 = 0 on the console; the stage's -1 lands
        // at 0 in the viewport too.
        assert_eq!(vp.x + (-1.0 + 1.0) * vp.width / 2.0, 0.0);
    }

    /// Pre-transformed vertices (no X/Y scale or offset): the SCREEN_EXTENT viewport from the
    /// window offset when vertices take it.
    #[test]
    fn screen_space_vertices() {
        let r = [(0x28818, 0x130), (0x28810, DX), (0x2844C, 1f32.to_bits()), (0x28814, 1 << 16), (0x28200, (16u32 << 16) | 0xFFF8)];
        let (vp, a) = window_transform(&regs(&r), (640, 480));
        assert!(a.is_none());
        assert_eq!((vp.x, vp.y, vp.width, vp.height), (-8.0, 16.0, SCREEN_EXTENT, SCREEN_EXTENT));
        assert_eq!(pos_xform(0x130, DX, 0), POS_SCREEN | POS_XY_RAW);
        // Partly enabled X/Y: approximated and said so.
        assert!(window_transform(&regs(&[(0x28818, 0x3)]), (64, 64)).1.is_some());
    }

    /// The window offset moves the window, generic and viewport scissors unless their
    /// WINDOW_OFFSET_DISABLE is set; the screen scissor never.
    #[test]
    fn scissors_take_the_window_offset() {
        let tl = |x: u32, y: u32| x | y << 16;
        let r = [(0x28200, 10 | 20 << 16), (0x28204, tl(0, 0)), (0x28208, tl(100, 100)), (0x28030, tl(0, 0)), (0x28034, tl(1000, 1000))];
        assert_eq!(scissor_of(&regs(&r), (1000, 1000)), (10, 20, 110, 120));
        let r = [(0x28200, 10 | 20 << 16), (0x28204, tl(0, 0) | 1 << 31), (0x28208, tl(100, 100))];
        assert_eq!(scissor_of(&regs(&r), (1000, 1000)), (0, 0, 100, 100));
        assert!(depth_clamp_of(1 << 16) && depth_clamp_of(1 << 26) && !depth_clamp_of(DX));
        // The console clamps fragment depth to the viewport's range unless DB_RENDER_OVERRIDE
        // bit 16 says not to; z clipping off is clamping already; a host that cannot clamp
        // while clipping keeps clipping only.
        assert_eq!(depth_mode_of(DX, 0, true), DEPTH_RANGE_CLAMP);
        assert_eq!(depth_mode_of(DX, 1 << 16, true), 0);
        assert_eq!(depth_mode_of(DX | 1 << 27, 0, true), DEPTH_NO_CLIP);
        assert_eq!(depth_mode_of(DX, 0, false), 0);
        // POLY_MODE off: filled; dual mode: the front type (lines), or the back's (points) when
        // front faces are culled; triangles as triangles: filled.
        assert_eq!(fill_of(1 << 5), 0);
        assert_eq!(fill_of(1 << 3 | 1 << 5 | 2 << 8), 1);
        assert_eq!(fill_of(1 << 3 | 1 << 5 | 1), 2);
        assert_eq!(fill_of(1 << 3 | 2 << 5 | 2 << 8), 0);
    }
}

#[cfg(test)]
mod stencil_use_tests {
    #[test]
    fn only_draws_that_test_write_or_clear_the_stencil_take_its_feed() {
        // GR's and MW4's own registers: depth test and write on, stencil off.
        assert!(!super::uses_stencil(0x0070_0766, 0));
        assert!(!super::uses_stencil(0x0000_0076, 1)); // a depth clear only
        assert!(super::uses_stencil(0x0000_0201, 0)); // stencil test EQUAL
        assert!(super::uses_stencil(0, 2)); // a stencil clear
    }
}

#[cfg(test)]
mod geometry_stage_tests {
    use super::{merged_lines_for_draw, mesh_draws, mesh_group, mesh_index_words, mesh_vpp, view_layers};

    #[test]
    fn merged_lines_require_a_supported_mesh_draw() {
        let indexed_gpu_count = mesh_draws(2, true, true, true);
        assert!(!indexed_gpu_count);
        assert!(!merged_lines_for_draw(true, indexed_gpu_count));
        let supported = mesh_draws(2, true, true, false);
        assert!(supported && merged_lines_for_draw(true, supported));
        let mesh_device = false;
        assert!(!merged_lines_for_draw(true, mesh_device && supported));
        assert!(!merged_lines_for_draw(false, supported));
    }

    #[test]
    fn indexed_lists_take_a_joined_mesh_stage() {
        // (prim, fused, indexed, gpu)
        assert!(mesh_draws(4, true, true, false) && mesh_draws(2, true, true, false));
        assert!(!mesh_draws(4, false, true, false) && !mesh_draws(1, false, true, false));
        assert!(!mesh_draws(6, true, true, false) && mesh_draws(6, true, false, false));
        // (An ordinary vertex program's lines stay lines; its points go on.)
        assert!(!mesh_draws(2, false, false, false) && mesh_draws(2, true, false, false) && mesh_draws(1, false, false, false));
        assert!(!mesh_draws(4, true, true, true) && mesh_draws(1, false, false, true));
    }

    #[test]
    fn index_words_of_a_mesh_draw() {
        use rdna::translate::mesh::{NGG_INDEX32, NGG_INDEXED};
        assert_eq!(mesh_index_words(0x12_3456_7892, 2), Some((NGG_INDEXED, [0x3456_7892, 0x12])));
        assert_eq!(mesh_index_words(0x12_3456_7894, 4), Some((NGG_INDEXED | NGG_INDEX32, [0x3456_7894, 0x12])));
        assert_eq!((mesh_index_words(0, 2), mesh_index_words(0x1002, 4), mesh_index_words(0x1000, 1)), (None, None, None));
    }

    #[test]
    fn triangles_take_a_mesh_stage_only_with_a_geometry_stage() {
        for (prim, plain, fused) in [(1, Some(1), Some(1)), (2, None, Some(2)), (4, None, Some(3)), (6, None, Some(3)), (5, None, None), (0x11, None, None), (12, None, None)] {
            assert_eq!((mesh_vpp(prim, false), mesh_vpp(prim, true)), (plain, fused), "prim {prim}");
        }
    }

    #[test]
    fn subgroups_hold_each_triangles_own_vertices() {
        assert_eq!(mesh_group(64 | 64 << 9, 3), 21);
        assert_eq!(mesh_group(8 | 64 << 9, 3), 8);
        assert_eq!(mesh_group(64 | 2 << 9, 3), 1);
        assert_eq!(mesh_group(256, 3), 85);
        // (Points and lines as before: PRIM_GRP_SIZE alone.)
        assert_eq!((mesh_group(64 | 64 << 9, 1), mesh_group(0, 2)), (64, 1));
        assert_eq!((mesh_group(0x6432, 2), mesh_group(64, 2), mesh_group(8 | 64 << 9, 2)), (25, 64, 8));
    }

    #[test]
    fn layers_of_a_view() {
        // (A colour table: slices 0 to 32 of 32, cut to the image's at the view.)
        assert_eq!((view_layers(0x40000), view_layers(0), view_layers(5 | 9 << 13)), (33, 1, 5));
    }
}

#[cfg(test)]
mod stencil_tests {
    use super::*;

    /// REPLACE_OP writes the op value (DB_STENCILREFMASK bits 24-31): with a function that compares
    /// nothing, it is the Vulkan reference (a G-buffer draw stamping a material's class: stencil_ctl
    /// 0x40, ref 0x80ffff00, ALWAYS); where the test value is compared, or REPLACE_TEST writes it too,
    /// the test value stays and the draw counts as a gap.
    #[test]
    fn replace_op_writes_the_op_value_where_nothing_else_needs_the_reference() {
        const ALWAYS: u32 = 7;
        const NEVER: u32 = 0;
        const EQUAL: u32 = 2;
        assert_eq!(stencil_reference(0x040, ALWAYS, 0x80ff_ff00), 0x80);
        assert_eq!(stencil_reference(0x040, NEVER, 0x11ff_ff00), 0x11);
        assert!(!replace_op_gap(0x040, ALWAYS, 0x80ff_ff00));
        // Compared against the test value: it stays, a gap.
        assert_eq!(stencil_reference(0x040, EQUAL, 0x80ff_ff05), 0x05);
        assert!(replace_op_gap(0x040, EQUAL, 0x80ff_ff05));
        // REPLACE_TEST on another op: both values are written, the test value stays.
        assert_eq!(stencil_reference(0x043, ALWAYS, 0x80ff_ff05), 0x05);
        // No REPLACE_OP: the test value, as before, and no gap.
        assert_eq!(stencil_reference(0x030, ALWAYS, 0x80ff_ff05), 0x05);
        assert!(!replace_op_gap(0x030, EQUAL, 0x80ff_ff05));
        // Op and test values alike: no gap either way.
        assert!(!replace_op_gap(0x040, EQUAL, 0x0505_ff05));
        // Adds and subtracts step by the op value: a gap unless it is 1 (Vulkan steps by 1).
        assert!(!step_gap(0x050, 0x01ff_ff00));
        assert!(step_gap(0x050, 0x04ff_ff00));
        assert!(step_gap(0x900, 0x00ff_ff00));
        assert!(!step_gap(0x040, 0x04ff_ff00));
    }
}

#[cfg(test)]
mod strip_restart_tests {
    use super::strip_restart;

    /// Either register's RESET_EN cuts an indexed strip or fan; not MATCH_ALL_BITS alone, a list,
    /// or a draw without indices.
    #[test]
    fn an_indexed_strip_is_cut_by_either_register() {
        for prim in [3, 5, 6] {
            assert!(strip_restart(1, 0, prim, true) && strip_restart(0, 1, prim, true) && strip_restart(3, 0, prim, true));
            assert!(!strip_restart(0, 0, prim, true) && !strip_restart(2, 0, prim, true) && !strip_restart(1, 1, prim, false));
        }
        assert!(!strip_restart(1, 1, 4, true) && !strip_restart(1, 1, 0x11, true));
    }
}

#[cfg(test)]
mod depth_copy_tests {
    use super::*;

    /// Street Fighter 6's pass (its registers), and what is none: the same surface decompressed in
    /// place, a pass that tests, writes or clears depth, and a draw without decompression.
    #[test]
    fn a_decompression_into_another_surface_is_a_copy() {
        let pass = [
            (0x28000, 0x60), (0x28800, 0), (0x28040, 0x2000_0183), (0x28044, 0x2000_0181), (0x2801C, 0x086F_077F),
            (0x28048, 0x2019_8A00), (0x2804C, 0x2018_4300), (0x28050, 0x2018_8B00), (0x28054, 0x2018_4300), (0x28014, 0x2018_3E00),
        ];
        let copy = |changes: &[(u32, u32)]| {
            let mut cp = Cp::new("depth-copy-test", false);
            for &(at, v) in pass.iter().chain(changes) {
                assert!(cp.write_reg(Space::Ctx, (at - 0x28000) / 4, v));
            }
            depth_copy_surfaces(&cp)
        };
        let (src, dst) = copy(&[]).expect("the title's pass");
        assert_eq!((src.base, dst.base, src.width, src.height), (0x20_198A_0000, 0x20_188B_0000, 1920, 2160));
        assert_eq!((dst.width, dst.height, dst.format), (src.width, src.height, src.format));
        // The stencil plane and the HTILE stay the first surface's.
        assert_eq!((src.stencil_base, dst.stencil_base, dst.meta), (0x20_1843_0000, 0, 0));
        assert!(src.meta != 0 && dst.planes[0].is_some() && dst.planes[1].is_none());
        // A stencil plane written elsewhere too goes along; a base's high bits count.
        assert_eq!(copy(&[(0x28054, 0x2018_0000)]).unwrap().1.stencil_base, 0x20_1800_0000);
        assert_eq!(copy(&[(0x28050, 0x2019_8A00), (0x28070, 1)]).unwrap().1.base, 0x120_198A_0000);
        for none in [(0x28050, 0x2019_8A00), (0x28050, 0), (0x28000, 0), (0x28000, 0x61), (0x28800, 2), (0x28800, 1), (0x28040, 0)] {
            assert!(copy(&[none]).is_none(), "{none:x?}");
        }
    }
}

#[cfg(all(test, gpu_vulkan))]
mod metadata_pass_tests {
    use super::*;
    static RESOLVES: AtomicU64 = AtomicU64::new(0);
    fn count_resolve(_: &Exec) { RESOLVES.fetch_add(1, Ordering::Relaxed); }

    /// Bind only through metadata passes: clear once, then preserve intervening output.
    #[test]
    #[ignore = "requires a Vulkan GPU; run alone through evo-turn and the GPU lock"]
    fn metadata_only_pass_applies_its_clear_once() {
        crate::hle::kernel::time::init();
        crate::gpu::fe2::specs_as_hosted();
        crate::gpu::vk::init().unwrap();
        let mut cp = Cp::new("metadata-pass-test", false);
        let mut exec = Exec::new("metadata-pass-test").unwrap();
        let args = DrawArgs { count: 3, instances: 1, index: None, base_vertex: Some(0), first_instance: 0, base_inst: None, gpu: None };
        let full = hal::Subresources { aspects: hal::Aspects::COLOR, base_level: 0, levels: 1, base_layer: 0, layers: 1 };
        let fill = |target: &images::Target, rgba| images::with(|im| im.one_shot(|cmd| {
            let barrier = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE);
            let cmd = hal::Cmd::raw(cmd);
            cmd.barrier(hal::Stages::ALL, hal::Stages::ALL, &[barrier], &[]);
            cmd.clear_color_image(target.image, hal::Layout::General, hal::ClearColor::Float(rgba), &[full]);
            cmd.barrier(hal::Stages::ALL, hal::Stages::ALL, &[barrier], &[]);
        }));
        let read = |target: &images::Target| images::with(|im| im.read_back(target.image, target.format, 16, 16)).unwrap();
        let set = |cp: &mut Cp, addr: u32, value: u32| { assert!(cp.write_reg(Space::Ctx, (addr - 0x28000) / 4, value)); };
        for (i, cmask) in [false, true].into_iter().enumerate() {
            let base = 0x7bc0_0000 + i as u64 * 0x100000;
            let meta = 0x7be0_0000 + i as u64 * 0x10000;
            set(&mut cp, 0x28808, 2 << 4);
            set(&mut cp, 0x28238, 0xf);
            set(&mut cp, 0x28c60, (base >> 8) as u32);
            set(&mut cp, 0x28e40, 0);
            set(&mut cp, 0x28c70, (10 << 2) | if cmask { 1 << 13 } else { 1 << 28 });
            set(&mut cp, 0x28c7c, (meta >> 8) as u32);
            set(&mut cp, 0x28c94, (meta >> 8) as u32);
            set(&mut cp, 0x28ec0, (15 << 14) | 15);
            set(&mut cp, 0x28ee0, 0);
            let surface = color_surface(&cp, 0).unwrap().unwrap();
            assert_eq!((surface.meta, surface.cmask, surface.format), (meta, cmask, hal::Format::R8G8B8A8_UNORM));
            // This image holds old output, but has NEVER been bound with its metadata.
            let target = images::target(&Surface { meta: 0, cmask: false, ..surface }).unwrap();
            fill(&target, [1.0, 0.0, 0.0, 1.0]);
            assert!(read(&target).chunks_exact(4).all(|p| p == [255, 0, 0, 255]));
            images::with(|im| im.note_meta_fill(meta, 0x1000, 0));
            assert_eq!(exec.draw_prepare(&cp, &args, false, &mut false), Ok(false));
            exec.flush_for("metadata pass test");
            // Read the original image directly: binding the target here would hide the bug.
            let pixels = read(&target);
            assert_eq!(pixels.len(), 16 * 16 * 4);
            assert!(pixels.iter().all(|&b| b == 0), "metadata-only pass did not apply its pending clear (cmask={cmask}): {:?}", &pixels[..16]);
            assert!(!images::with(|im| im.clears_pending(&[target.key])));
            fill(&target, [0.0, 1.0, 0.0, 1.0]);
            for mode in [5, 6] {
                set(&mut cp, 0x28808, mode << 4);
                assert_eq!(exec.draw_prepare(&cp, &args, false, &mut false), Ok(false));
                exec.flush_for("metadata decompress test");
                assert!(read(&target).chunks_exact(4).all(|p| p == [0, 255, 0, 255]), "decompression erased intervening output");
            }
            // A held batch clearing ANOTHER target is no reason to resolve this one.
            let other = images::ImageKey { base: base + 0x40000, ..target.key };
            exec.held = true;
            exec.held_clears.insert(other, (meta + 0x4000, Some(0), None, 0));
            RESOLVES.store(0, Ordering::Relaxed);
            let old = super::super::CLEAR_PROBE.with(|p| p.replace(Some(count_resolve)));
            let result = exec.draw_prepare(&cp, &args, false, &mut false);
            super::super::CLEAR_PROBE.with(|p| p.set(old));
            exec.held = false;
            exec.held_clears.remove(&other);
            exec.held_keys.clear();
            assert_eq!(result, Ok(false));
            assert_eq!(RESOLVES.load(Ordering::Relaxed), 0, "unrelated held work triggered a clear resolution");
            assert!(read(&target).chunks_exact(4).all(|p| p == [0, 255, 0, 255]));
        }
        // A held fill of metadata not yet associated with an image must be replayed by
        // its owner, never silently dropped or published from this speculative pass.
        let (base, meta) = (0x7c10_0000u64, 0x7c30_0000u64);
        set(&mut cp, 0x28808, 2 << 4);
        set(&mut cp, 0x28c60, (base >> 8) as u32);
        set(&mut cp, 0x28c70, (10 << 2) | (1 << 28));
        set(&mut cp, 0x28c94, (meta >> 8) as u32);
        let surface = color_surface(&cp, 0).unwrap().unwrap();
        let target = images::target(&Surface { meta: 0, ..surface }).unwrap();
        fill(&target, [1.0, 0.0, 0.0, 1.0]);
        let mut held = Exec::new("held-metadata-pass-test").unwrap();
        held.held = true;
        held.held_note(&[(meta, 0x1000)], &[(meta, 0x1000)], Some(((meta, 0x1000), 0)));
        assert_eq!(held.draw_prepare(&cp, &args, false, &mut false), Err(super::super::STOPPED.into()));
        assert!(held.stopped);
        assert!(!images::with(|im| im.clears_pending(&[target.key])));
        assert!(read(&target).chunks_exact(4).all(|p| p == [255, 0, 0, 255]));
        held.held = false;
        held.held_fills.clear();
    }
}
