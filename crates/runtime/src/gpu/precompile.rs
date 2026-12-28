//! Compute pipelines made when the title creates their shader objects
//! (`tune precompile`).
//!
//! The title creates a shader object (`sceAgcCreateShader`) for each program
//! of a shader file it loads (.csdr: the engine's at boot, a level's materials
//! and particle effects as they load), well before the programs first run,
//! and many more than run (5,646 compute objects against ~340 programs
//! dispatched in a first session to the courtyard). A first dispatch
//! otherwise compiles its pipeline on the command processor (0.2-2.9 s for
//! the large programs; `gpu::compile` scans ahead from there), in every
//! first session and again whenever the translations change (a new build).
//!
//! A program's translation spec comes from its dispatch: the registers the
//! object carries (RSRC2, the thread-group size; wave64 follows from the
//! code) and the descriptors bound then (image dimensions and number
//! classes, typed buffers' formats), which no object holds. So every first
//! translation of a compute program records its spec by code hash
//! (`learn`), in a file that outlives the pipeline store (`DS_SPECS`, else
//! local-data/shader-specs.txt). With `precompile` 2 (the default) a created object
//! whose program was seen before has its pipelines made from those specs on
//! `tune precompile_workers` threads at the lowest priority, under the keys
//! its dispatches look up (`shaders::translate_for_spec`,
//! `exec::precompile_translation`); 3 also makes the guess from the object
//! alone (`shaders::guess_compute_spec`; equal to 86% of a first session's
//! first translations, 2026-11-02 night, and most objects never run). With 1, and above, each
//! first translation is also compared with that guess (status line).
//!
//! Graphics pipelines the same way: each one created records both stages'
//! specs and its state (`learn_gfx`; target and depth formats, blend, write
//! masks, primitive class, depth clamp), and once the title has created
//! objects for both of a learned pipeline's programs it is made
//! (`exec::precompile_gfx_translations`).
//!
//! The learned programs' code is kept too (`<store>.code`: code hash, word
//! count, words; local data like the pipeline store), so every learned
//! pipeline whose programs' code is there is made from the start of a
//! session (`early`), before the title loads them: a first session's ~500
//! compute pipelines take ~330 s of compiles, more than the boot leaves if
//! they start only when the objects are created.

pub(crate) mod shared;
pub(crate) mod used;

use parking_lot::{Condvar, Mutex};
use rdna::translate::{ImageDim, Learn, MrtSpec, NumClass, PsInput, ResSpec, Spec};
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

/// A compute shader object's registers: RSRC2, the thread-group size and
/// the dispatch modifier (`sceAgcCreateShader`).
#[derive(Clone, Copy)]
struct Created {
    rsrc2: u32,
    local: [u32; 3],
    modifier: u32,
    registration: Option<u64>,
}

/// Compute programs by address, as their shader objects describe them.
static CREATED: Mutex<Option<HashMap<u64, Created>>> = Mutex::new(None);
fn remember_created(addr: u64, object: Option<Created>) {
    let mut created=CREATED.lock();
    if let Some(object)=object {created.get_or_insert_with(HashMap::new).insert(addr,object);}
    else if let Some(map)=created.as_mut(){map.remove(&addr);}
}
fn current_created(addr: u64) -> Option<Created> {
    let object=CREATED.lock().as_ref()?.get(&addr).copied()?;
    (object.registration==guest_gpu::shader_metadata::shader_registration(addr)).then_some(object)
}
pub(super) fn created_matches(addr:u64, rsrc2:u32, local:[u32;3], modifier:u32) -> bool {
    current_created(addr).is_some_and(|c|c.rsrc2==rsrc2 && c.local==local && c.modifier==modifier)
}

/// Exports to raster outputs identify graphics code even if a freed shader address still
/// has an older compute object's registers. Keep it on the graphics recipe path.
pub(super) fn graphics_program(addr:u64, code:&[rdna::Inst]) -> bool {
    let graphics=code.iter().any(|i|i.name()==Some("exp") && matches!(i.exp_target(),0..=8|12..=15|32..=63));
    if graphics {remember_created(addr,None);}
    graphics
}

/// Shader objects the title created since `take_objects` last took them, by address, and when the
/// last came.
static NEW_OBJECTS: Mutex<(Option<std::collections::HashSet<u64>>, Option<std::time::Instant>)> = Mutex::new((None, None));

fn note_object(addr: u64) {
    let mut n = NEW_OBJECTS.lock();
    n.0.get_or_insert_with(Default::default).insert(addr);
    n.1 = Some(std::time::Instant::now());
}

/// How many programs the title has handed over since `take_objects`, and how long ago the last.
pub(super) fn new_objects() -> (usize, Option<std::time::Duration>) {
    let n = NEW_OBJECTS.lock();
    match n.0.as_ref().map_or(0, |s| s.len()) {
        0 => (0, None),
        k => (k, n.1.map(|t| t.elapsed())),
    }
}

/// The programs handed over since the last call: a compute one's RSRC2, thread-group size and
/// dispatch modifier beside its address, None for a vertex or pixel program.
pub(super) fn take_objects() -> Vec<(u64, Option<(u32, [u32; 3], u32)>)> {
    let new = NEW_OBJECTS.lock().0.take().unwrap_or_default();
    let of = |a: u64| current_created(a).map(|c| (c.rsrc2, c.local, c.modifier));
    new.into_iter().map(|a| (a, of(a))).collect()
}

/// The compute object created last at `addr`: its RSRC2, thread-group size and dispatch modifier.
pub(super) fn object_of(addr: u64) -> Option<(u32, [u32; 3], u32)> {
    current_created(addr).map(|c| (c.rsrc2, c.local, c.modifier))
}

/// Whether dispatches of the program `code_hash` were recorded: with a learned spec, or as a version
/// used (one a list's build served from the start has no other line).
pub(super) fn recorded(code_hash: u64) -> bool {
    learned(|m| m.contains_key(&code_hash)) || USED.lock().as_ref().is_some_and(|m| m.contains_key(&code_hash))
}

/// The game's list says that the program `h` waits for data, the player's own records do not (yet):
/// those name the form it no longer runs in, and are passed by for this session.
fn forget_plain(h: u64) {
    learned(|m| m.remove(&h));
    // (Versions used in the waiting form are of the form it runs in now: kept.)
    if let Some(m) = USED.lock().as_mut() {
        m.retain(|k, (waits, _)| *k != h || *waits);
    }
    if let Some(m)=USED_SPECS.lock().as_mut() {m.retain(|k,(waits,_)|*k!=h||*waits);}
    if let Some(m)=EXACT.lock().as_mut() {m.retain(|(code,id),s|*code!=h||*id==exact_id(spec_hash_of(s),true));}
}

/// The recorded graphics pipelines whose programs are all there now that those of the code hashes
/// `new` (with their addresses) are: (index, a number that names the recipe).
pub(super) fn recipes_with(new: &[(u64, u64)]) -> Vec<(usize, u64)> {
    use std::hash::{Hash, Hasher};
    // (Lock order as in `classify`: the learned pipelines, then the addresses.)
    gfx_learned(|g| {
        let mut present = HASH_ADDR.lock();
        let present = present.get_or_insert_with(HashMap::new);
        present.extend(new.iter().copied());
        let mut ids: Vec<usize> = new.iter().filter_map(|(h, _)| g.by_hash.get(h)).flatten().copied().collect();
        ids.sort_unstable();
        ids.dedup();
        ids.into_iter()
            .filter(|&i| {
                let r = &g.recipes[i].1;
                (present.contains_key(&r.vs) || r.vs_seen.exact.is_some()) && (r.ps == 0 || present.contains_key(&r.ps) || r.ps_seen.as_ref().is_some_and(|s| s.exact.is_some()))
            })
            .map(|i| {
                let mut h = std::collections::hash_map::DefaultHasher::new();
                g.recipes[i].1.hash(&mut h);
                (i, h.finish())
            })
            .collect()
    })
}

/// The graphics pipelines draws ran, where a session recorded any (`used::told_graphics`).
static USED_GFX: Mutex<Option<std::collections::HashSet<GfxRecipe>>> = Mutex::new(None);

/// A complete draw-use record proves this version, independent of inventory/filter switches.
fn graphics_witnessed(used: Option<&std::collections::HashSet<GfxRecipe>>, recipe: &GfxRecipe) -> bool {
    used.is_some_and(|used| used.contains(recipe))
}

/// The compute versions dispatches ran or asked for, each exactly (`used::told_exact`).
static USED_EXACT: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
static USED_SPECS:Mutex<Option<HashMap<u64,(bool,Vec<Spec>)>>>=Mutex::new(None);

/// Whether a draw is on record as having run the graphics recipe: the store's own line says only that
/// it was made. `DS_BEFORE_PLAY_USED=0`: every recorded one counts.
pub(super) fn recipe_used(index: usize) -> bool {
    !by_use()
        || gfx_learned(|g| g.recipes.get(index).map(|(_, r)| r.clone())).is_some_and(|r| USED_GFX.lock().as_ref().is_some_and(|u| u.contains(&r)))
}

/// The witness is a complete used recipe, or a primary row of the shipped list.
pub(super) fn ahead_graphics(index:usize)->bool {
    !shared::loading::has_list() || recipe_used(index) || (shared::loading::is_listed(index) && !shared::loading::is_secondary(index))
}
fn used_compute(h:u64)->bool {
    USED_SPECS.lock().as_ref().is_some_and(|u|u.contains_key(&h))
}

/// The same full recipe identity used by before-play and the app.
pub(crate) fn recipe_entry_id(index:usize)->Option<u64> {
    use std::hash::{Hash,Hasher};
    gfx_learned(|g|g.recipes.get(index).map(|(_,r)|{
        let mut h=std::collections::hash_map::DefaultHasher::new();r.hash(&mut h);h.finish()
    }))
}

/// The folder of the shader lists.
pub(super) fn store_dir() -> Option<std::path::PathBuf> {
    STORE.get().and_then(|p| p.parent()).map(|p| p.to_path_buf())
}

/// Programs whose first translation was compared (addresses).
static COMPARED: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);

/// What a dispatch adds to a program's spec: RSRC2, the thread-group size,
/// wave64, the resources' specs and whether it ran batched (runs of
/// consecutive dispatches, `shaders::batchable`: its translation differs).
#[derive(Clone, PartialEq, Eq, Hash)]
struct Seen {
    rsrc2: u32,
    local: [u32; 3],
    wave64: bool,
    resources: Vec<ResSpec>,
    batched: bool,
    /// `Spec::learn` (token `L<n>`, written only when set).
    learn: Learn,
    /// `Spec::partial` (token `P0` or `P1`); None: a line from before 2026-12-29, which does not say.
    partial: Option<bool>,
}

impl Seen {
    /// What a version says of itself.
    fn told(spec: &Spec) -> Seen {
        Seen { rsrc2: spec.cs_rsrc2, local: spec.cs_local_size, wave64: spec.wave64, resources: spec.resources.clone(), batched: spec.batched, learn: spec.learn, partial: Some(spec.partial) }
    }

    fn key_resources(&mut self, code: u64, insts: &[rdna::Inst], plan: &rdna::analysis::Plan) {
        let mut spec = self.spec(0, code);
        super::shaders::key_learned_spec(code, insts, plan, &mut spec);
        self.resources = spec.resources;
    }

    /// The spec it stands for, of the program `code_hash` at `addr`.
    fn spec(&self, addr: u64, code_hash: u64) -> Spec {
        let s = super::shaders::compute_spec(addr, code_hash, self.rsrc2, self.local, self.wave64, self.resources.clone(), self.batched);
        let mut spec = Spec { learn: self.learn, ..s };
        if self.partial == Some(true) {
            super::shaders::make_partial(&mut spec);
        }
        spec
    }

    /// The forms a program recorded as this one runs in before it, too: unbatched until its batched
    /// form is ready, and with whole groups until a dispatch's size ends inside one. Which of them a
    /// start records is chance (a second start of GTA VI on one store used 9 programs unbatched that
    /// the first had recorded batched only, and 9 whole recorded partial only; 2026-12-29). Not the
    /// other way round: a batched form is made beside the game and nothing waits for it, and most
    /// programs never have a partial dispatch.
    fn simpler(&self) -> Vec<Seen> {
        let mut out = Vec::new();
        let partials: &[Option<bool>] = if self.partial == Some(true) { &[Some(false), Some(true)] } else { &[self.partial] };
        for &partial in partials {
            for batched in [false, true] {
                let s = Seen { batched, partial, ..self.clone() };
                if s != *self && (self.batched || !batched) {
                    out.push(s);
                }
            }
        }
        out
    }

    /// Whether `other`, which says whether its groups were whole, is this line saying more.
    fn told_by(&self, other: &Seen) -> bool {
        self.partial.is_none() && other.partial.is_some() && Seen { partial: None, ..other.clone() } == *self
    }
}

/// The specs dispatches used, by code hash, with the program's rank (the
/// order in which programs were first dispatched, loaded from the store,
/// then appended to it), and the store's path.
static LEARNED: Mutex<Option<HashMap<u64, (u32, Vec<Seen>)>>> = Mutex::new(None);
static STORE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// A stage of a learned graphics pipeline: what its draws' registers and
/// descriptors put in its spec (`shaders::vertex_spec`, `pixel_spec`).
#[derive(Clone, PartialEq, Eq, Hash)]
struct StageSeen {
    user_sgprs: u16,
    wave64: bool,
    base_instance: Option<u16>,
    ps_input_addr: u32,
    ps_inputs: Vec<PsInput>,
    mrt: [MrtSpec; 8],
    early_tests: bool,
    early_ok: bool,
    depth_side: rdna::translate::DepthSide,
    /// A pixel stage of a draw measuring LOD statistics where they are
    /// decided per draw (`shaders::lod_per_draw`: its depth tests stay after
    /// the shader and it keeps them; the other draws' variant has none).
    lod_measure: bool,
    resources: Vec<ResSpec>,
    /// Vertex stage: `Spec::pos_xform` (token `x<n>`, written only when set).
    pos_xform: u32,
    /// `Spec::learn` (token `L<n>`, written only when set).
    learn: Learn,
    /// Full draw specialization for newly recorded stages (including mesh GS state).
    exact: Option<String>,
    /// Recorded scalar-load plan: CPU, data, or V#s. None for legacy rows.
    mode: Option<u8>,
    /// A fused stage's two independently hashed code halves and relative link offset.
    fused: Option<super::shaders::FusedCode>,
}

impl StageSeen {
    fn of(s: &Spec) -> StageSeen {
        let lod_measure = s.stage == rdna::translate::Stage::Fragment && s.lod_stats && !s.batched && !s.early_tests && !s.early_ok && super::shaders::lod_per_draw();
        StageSeen { user_sgprs: s.user_sgprs, wave64: s.wave64, base_instance: s.base_instance_sgpr, ps_input_addr: s.ps_input_addr, ps_inputs: s.ps_inputs.clone(), mrt: s.mrt, early_tests: s.early_tests, early_ok: s.early_ok, depth_side: s.depth_side, lod_measure, resources: s.resources.clone(), pos_xform: s.pos_xform, learn: s.learn, exact: None, mode: None, fused: None }
    }

    fn recorded(tr: &super::shaders::Translated, code: u64, fused: Option<super::shaders::FusedCode>) -> Option<Self> {
        let words = tr.spec.to_words();
        // A future unsupported field must not silently become another pipeline's recipe.
        if Spec::from_words(&words).as_ref() != Some(&tr.spec) { GFX_NOT_RECORDED[1].fetch_add(1, Ordering::Relaxed); return None; }
        let mut seen = Self::of(&tr.spec);
        seen.exact = Some(words);
        seen.mode = Some(super::shaders::captured_plan_mode(tr, code).or_else(|| {
            GFX_NOT_RECORDED[2].fetch_add(1, Ordering::Relaxed);
            None
        })?);
        seen.fused = fused;
        Some(seen)
    }
}

/// A learned graphics pipeline: its programs' code hashes (pixel 0: none),
/// their stages and the state.
#[derive(Clone, PartialEq, Eq, Hash)]
struct GfxRecipe {
    vs: u64,
    vs_seen: StageSeen,
    ps: u64,
    ps_seen: Option<StageSeen>,
    state: super::exec::GfxState,
}

/// Learned graphics pipelines with their ranks, by program hash, and those
/// queued already.
#[derive(Default)]
struct GfxLearned {
    recipes: Vec<(u32, GfxRecipe)>,
    set: std::collections::HashSet<GfxRecipe>,
    by_hash: HashMap<u64, Vec<usize>>,
    queued: std::collections::HashSet<usize>,
}

static GFX: Mutex<Option<GfxLearned>> = Mutex::new(None);
/// The programs whose code is in the code file (or on its way there).
static STORED_CODES: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
/// Programs' code by code hash: the code file's (`<store>.code`), this session's, and that of the
/// programs a list names, which is in no file yet (`STORED_CODES`).
static CODES: Mutex<Option<HashMap<u64, std::sync::Arc<Vec<u32>>>>> = Mutex::new(None);
/// Compute programs whose learned specs were queued (by code hash): made
/// once per session, early or when their object was created.
static QUEUED_HASHES: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
/// Store lines read or written so far (ranks of new entries).
static LINES: AtomicU64 = AtomicU64::new(0);
/// Programs of created objects by code hash (their addresses).
static HASH_ADDR: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);

/// [shader objects, first translations, with an object, guesses equal,
/// equal but for buffers of unknown format, then the first field that
/// differed: wave64, thread-group size, RSRC2, user data, resource count,
/// a buffer, an image's dimension, class or depth view, another resource,
/// another field; translations after the first; specs learned, specs
/// loaded].
static STATS: [AtomicU64; 21] = [const { AtomicU64::new(0) }; 21];
const OBJECTS: usize = 0;
const FIRSTS: usize = 1;
const WITH_OBJECT: usize = 2;
const EQUAL: usize = 3;
const UNKNOWN_FORMAT: usize = 4;
const DIFF: usize = 5;
const DIFF_NAMES: [&str; 10] = ["wave64", "thread-group size", "RSRC2", "user data", "resource count", "a buffer", "an image's dimension", "an image's class", "an image's depth view", "another field"];
const LATER: usize = 15;
const LEARNT: usize = 16;

/// Compute specs learned so far: the self-play's per-step yield (`prepplay`).
pub fn learned_count() -> u64 {
    STATS[LEARNT].load(Ordering::Relaxed)
}
const LOADED: usize = 17;
/// Programs' code loaded, kept this session, pipelines queued early.
const CODES_LOADED: usize = 18;
const CODES_KEPT: usize = 19;
const EARLY: usize = 20;
/// Dispatch modifier bit 5 (the initiator's USE_THREAD_DIMENSIONS) against `Spec::partial` of first
/// translations: [set and partial, set and whole, clear and partial, clear and whole].
static BY_THREADS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Dispatch modifier bit 15 against the wave64 of first translations:
/// [set and wave64, set and wave32] (the rest: clear).
static MODIFIER: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Translations the dispatch path made itself for programs with learned
/// specs (`first_translation`): [any, one of whose learned specs gives the
/// same key spec (precompile not done with it yet, or it failed), none
/// does (the key spec differs)].
static MISSES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The fields in which two specs' Debug forms differ (diagnostics).
fn spec_diff(a: &Spec, b: &Spec) -> String {
    let (fa, fb) = (format!("{a:?}"), format!("{b:?}"));
    // Fields at top level: split on ", " outside brackets.
    let split = |s: &str| -> Vec<String> {
        let (mut out, mut cur, mut depth) = (Vec::new(), String::new(), 0i32);
        let body = s.trim_start_matches("Spec {").trim_end_matches('}');
        let chars: Vec<char> = body.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            match c {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                _ => {}
            }
            if c == ',' && depth == 0 {
                out.push(cur.trim().to_string());
                cur.clear();
            } else {
                cur.push(c);
            }
            i += 1;
        }
        if !cur.trim().is_empty() {
            out.push(cur.trim().to_string());
        }
        out
    };
    let (xa, xb) = (split(&fa), split(&fb));
    let diffs: Vec<String> = xa.iter().zip(xb.iter()).filter(|(x, y)| x != y).map(|(x, y)| format!("{x} | {}", y.split_once(':').map_or(y.as_str(), |(_, v)| v.trim()))).collect();
    if xa.len() != xb.len() {
        return format!("field counts {} and {}", xa.len(), xb.len());
    }
    diffs.join("; ")
}

/// Where learned specs are kept (`main`: DS_SPECS, else under local-data).
pub fn set_store(path: std::path::PathBuf) {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    super::pipeuse::set_path(&path);
    // (Compile times beside the learned specs: they outlive translator versions as these do.)
    if let Some(dir) = path.parent() {
        super::ctimes::open(dir);
        super::refusals::open(dir);
    }
    let _ = STORE.set(path);
}

/// The pipelines of the last sessions made at the session's start, from the stores
/// (`pipelines_ahead`).
static LIVE_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// What that made: [compute pipelines made, their ns, compute there already, compute failed,
/// graphics made, their ns, graphics there already, graphics not wanted once translated,
/// graphics failed, ms from the jobs' listing to the last one done, jobs queued, jobs done].
static LIVE: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
static LIVE_BEGAN: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// A job of `pipelines_ahead` is done: the last one says so, with the time the list took (what
/// the session's start paid for it, beside the status line's counts).
fn live_done() {
    let n = LIVE[11].fetch_add(1, Ordering::Relaxed) + 1;
    if n == LIVE[10].load(Ordering::Relaxed) {
        let ms = LIVE_BEGAN.get().map_or(0, |t| t.elapsed().as_millis() as u64);
        LIVE[9].store(ms, Ordering::Relaxed);
        crate::info!(
            "gpu: pipelines ahead: all {n} jobs done {:.1} s after their listing: {} compute and {} graphics pipelines made and kept",
            ms as f64 / 1e3,
            LIVE[0].load(Ordering::Relaxed),
            LIVE[4].load(Ordering::Relaxed)
        );
    }
}

/// With `precompile` below 2 (GTA VI's runs: 0, since the pass of level 2 compiled pipelines
/// nobody needed, 1,306 of them in one run), nothing was made ahead of a first use but what a
/// scan of the commands ahead found: 571 compute pipelines were missing at their dispatch and
/// 498 graphics pipelines at their draw in its first cutscenes (fb1, 2026-12-20: 8.8 s and
/// 5.1 s on the command processors, nearly all made from stored binaries). From the session's
/// start the precompile workers, at the lowest priority, now make and keep the pipelines the
/// last sessions used (`pipeuse::ahead_rank`: `DS_PIPE_AHEAD_SESSIONS`, 2) whose binaries the
/// pipeline store holds, in the order of their first use then: from the exact key specs
/// (compute) and the learned recipes (graphics) with the programs' kept code. Never a compile:
/// one not stored stays with its first use. Needs no shader objects (a title may create none).
/// Learning stays on with it (`learning`). `DS_PIPE_AHEAD=0`: not. A session after one without
/// it has no uses recorded yet: its gain begins with the next. Started by the Linux port's
/// main only: elsewhere the pipelines stay with their first uses as before. GTA VI's first
/// cutscenes with it (pa5, 2026-12-20): 964 compute and 433 graphics pipelines made 5.9 s
/// after the list, first uses without a pipeline 573 -> 86 compute, 584 -> 371 graphics.
pub fn pipelines_ahead() {
    if super::tune::precompile() >= 2 || TR_ONLY.load(Ordering::Relaxed) || std::env::var("DS_PIPE_AHEAD").ok().as_deref() == Some("0") {
        return;
    }
    LIVE_ONLY.store(true, Ordering::Relaxed);
    ensure_workers();
}

/// Whether first translations and created graphics pipelines are learned: `precompile` 1 and
/// above, with the last sessions' pipelines made ahead (`pipelines_ahead`), which reads
/// them, and with `DS_TR_AHEAD` set (`tr_ahead_wanted`).
pub(crate) fn learning() -> bool {
    super::tune::precompile() > 0 || LIVE_ONLY.load(Ordering::Relaxed) || tr_ahead_wanted()
}

/// The jobs of `pipelines_ahead`: each program with an exact key spec, and each learned
/// graphics recipe, whose pipeline one of the last sessions used and the store holds, by its
/// place in the order of first use; with `DS_PIPE_AHEAD=2` a rectangle list's recipes after
/// them (their key needs the translations).
fn live_jobs() -> Vec<(u32, Job)> {
    let mut by_hash: HashMap<u64, u32> = HashMap::new();
    for (h, _, spec, _) in exact_work() {
        if let Some(r) = super::exec::compute_ahead_rank(super::shaders::key_for_spec(h, &spec)) {
            let e = by_hash.entry(h).or_insert(r);
            *e = (*e).min(r);
        }
    }
    let mut jobs: Vec<(u32, Job)> = by_hash.into_iter().map(|(h, r)| (r, Job::Code(h))).collect();
    let codes: std::collections::HashSet<u64> = CODES.lock().as_ref().map(|m| m.keys().copied().collect()).unwrap_or_default();
    let recipes: Vec<(usize, GfxRecipe)> = gfx_learned(|g| g.recipes.iter().enumerate().filter(|(_, (_, r))| codes.contains(&r.vs) && (r.ps == 0 || codes.contains(&r.ps))).map(|(i, (_, r))| (i, r.clone())).collect());
    let rects = std::env::var("DS_PIPE_AHEAD").ok().as_deref() == Some("2");
    for (i, r) in recipes {
        // (A rectangle list's key needs its stages' translations: GTA VI's 691 such recipes were
        // translated at the start of pa5, 2026-12-20, and none was wanted. Left to their draws
        // unless `DS_PIPE_AHEAD=2`.)
        if r.state.rect {
            if rects {
                jobs.push((1 << 30, Job::Gfx(i)));
            }
            continue;
        }
        let Some((vs, ps)) = gfx_specs(&r, 0, 0) else { continue };
        let keys = (super::shaders::key_for_spec(r.vs, &vs), ps.map_or(0, |p| super::shaders::key_for_spec(r.ps, &p)));
        if let Some(rank) = super::exec::gfx_ahead_rank(keys.0, keys.1, &r.state) {
            jobs.push((rank, Job::Gfx(i)));
        }
    }
    jobs
}

/// The key specs of a learned graphics recipe's stages (the programs at `vs_addr` / `ps_addr`,
/// 0 unknown), as `run_gfx` translates them; None when the vertex stage is being dumped.
fn gfx_specs(r: &GfxRecipe, vs_addr: u64, ps_addr: u64) -> Option<(Spec, Option<Spec>)> {
    let v = &r.vs_seen;
    // Exact records already carry graphics mode bits. Compute defaults would change their keys.
    let mut vs = match &v.exact {
        Some(words) => Spec::from_words(words)?,
        None => Spec { learn: v.learn, ..super::shaders::vertex_spec(vs_addr, v.user_sgprs, v.wave64, v.base_instance, v.resources.clone(), v.pos_xform)? },
    };
    if vs.stage != rdna::translate::Stage::Vertex { return None; }
    let mut ps = match &r.ps_seen {
        Some(p) if r.ps != 0 => {
            let spec = match &p.exact {
                Some(words) => Spec::from_words(words)?,
                None => Spec { learn: p.learn, ..super::shaders::pixel_spec(ps_addr, p.user_sgprs, p.wave64, p.ps_input_addr, p.ps_inputs.clone(), p.mrt, p.early_tests, p.early_ok, p.depth_side, p.resources.clone(), p.lod_measure) },
            };
            if spec.stage != rdna::translate::Stage::Fragment { return None; }
            Some(spec)
        }
        _ => None,
    };
    super::shaders::table_policy_spec(&mut vs);
    if let Some(ps) = ps.as_mut() { super::shaders::table_policy_spec(ps); }
    Some((vs, ps))
}

fn stored_stage(h: u64, seen: &StageSeen, addr: u64, spec: Spec) -> Result<std::sync::Arc<super::shaders::Translated>, String> {
    if let Some(source) = seen.fused {
        if source.hash() != h { return Err("fused stage hash does not match its parts".into()); }
        let front = code_of(source.front).ok_or("no code for fused stage's front half")?;
        let back = code_of(source.back).ok_or("no code for fused stage's back half")?;
        return super::shaders::translate_fused_for_spec(&front, &back, source, spec, seen.mode);
    }
    match code_of(h) {
        Some(code) => super::shaders::translate_code_for_spec_mode(&code, h, spec, seen.mode),
        None if addr != 0 && seen.exact.is_none() => super::shaders::translate_for_spec(addr, spec),
        None => Err("no code for recorded stage".into()),
    }
}

fn stage_code_words(h: u64, seen: &StageSeen, codes: &HashMap<u64, std::sync::Arc<Vec<u32>>>) -> Option<usize> {
    match seen.fused {
        Some(source) if source.hash() == h => Some(codes.get(&source.front)?.len() + codes.get(&source.back)?.len()),
        Some(_) => None,
        None => Some(codes.get(&h)?.len()),
    }
}

/// A program's compute pipelines of the last sessions made and kept, from its kept code and
/// exact key specs (`pipelines_ahead`).
fn live_code(h: u64) {
    let Some(code) = code_of(h) else { return };
    let mut specs: Vec<Spec> = EXACT.lock().as_ref().map(|m| m.iter().filter(|((eh, _), _)| *eh == h).map(|(_, s)| s.clone()).collect()).unwrap_or_default();
    specs.sort_by_key(|s| super::exec::compute_ahead_rank(super::shaders::key_for_spec(h, s)));
    for spec in specs {
        if super::exec::compute_ahead_rank(super::shaders::key_for_spec(h, &spec)).is_none() {
            continue;
        }
        // (With a new translation store each is a translation and a write: paced by the writer.)
        super::trcache::wait_backlog(32);
        let t = std::time::Instant::now();
        let key=super::shaders::key_for_spec(h,&spec);
        let made = shared::guard::build(key,||super::shaders::translate_code_for_spec(&code, h, spec).map(|tr| {
            let made = super::exec::compute_live_ahead(&tr);
            if !super::exec::compute_pipe_ready(&tr) {
                super::shaders::release_unused(tr);
            }
            made
        }));
        match made {
            Ok(Some(true)) => {
                LIVE[0].fetch_add(1, Ordering::Relaxed);
                LIVE[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            Ok(Some(false)) => {
                LIVE[2].fetch_add(1, Ordering::Relaxed);
            }
            Ok(None) => {}
            Err(e) => {
                if LIVE[3].fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::info!("gpu: pipelines ahead: cs {h:#018x} not translated from its kept code: {e}");
                }
            }
        }
    }
}

/// Translations only, no pipelines (`translate_ahead`).
static TR_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Translations made ahead that way: [compute, graphics pipelines' stages, ns].
static TR_AHEAD: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A session whose translation store is new (a translator of another source hash made the
/// earlier ones, `trcache::fresh`) while `precompile` is 0: the learned programs whose code is
/// kept are translated on the precompile workers at the lowest priority from the session's
/// start, into the store, without their pipelines (those the pipeline store keeps by the
/// translation's code: most are made from their binaries). Each fail-forward build of the
/// translator otherwise met every program first at its draw or dispatch, translated it on a
/// recorder (sp1 on v189z: 1,860 programs, translation hitches up to 45 ms), and the runs
/// judging it saw a cold first boot. Off unless `DS_TR_AHEAD=1` (a new store; `=2`: whether
/// the store is new or not): on, GTA VI's boot (v191z, c191) translated 2,650 compute programs
/// in 234 s of the workers and queued 1.2 GB of store writes while the title loaded, and its
/// loading screen lasted ~55 s longer; translations ahead need their writes paced first.
/// `DS_TR_AHEAD` set (1 or 2): graphics pipelines are learned with their programs' code also
/// while `precompile` is 0 (`exec::draw`), for the translations ahead of a later new store.
pub fn tr_ahead_wanted() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| matches!(std::env::var("DS_TR_AHEAD").ok().as_deref(), Some("1" | "2")))
}

pub fn translate_ahead() {
    let env = std::env::var("DS_TR_AHEAD").ok();
    let on = match env.as_deref() {
        Some("1") => super::trcache::fresh(),
        Some("2") => true,
        _ => false,
    };
    if super::tune::precompile() != 0 || !on {
        return;
    }
    TR_ONLY.store(true, Ordering::Relaxed);
    crate::info!("gpu: the translation store is new: learned programs translated ahead, without pipelines (DS_TR_AHEAD=0: not)");
    ensure_workers();
}

/// Reads the store once (compute specs and graphics pipelines; a line's
/// index is its rank).
fn load() {
    static DONE_LOADING: std::sync::Once = std::sync::Once::new();
    DONE_LOADING.call_once(|| {
        let mut m: HashMap<u64, (u32, Vec<Seen>)> = HashMap::new();
        let mut g = GfxLearned::default();
        let mut exact: HashMap<(u64, u64), Spec> = HashMap::new();
        let mut waiting: std::collections::BTreeMap<u64, (u32, Vec<Spec>)> = std::collections::BTreeMap::new();
        // (Read as text even with bytes that are not: a write cut by a power loss; such lines are
        // passed, the rest read.)
        if let Some(text) = STORE.get().and_then(|p| std::fs::read(p).ok()).map(|b| String::from_utf8_lossy(&b).into_owned()) {
            let dead = dead_recipes(&text);
            *UNNUMBERED.lock() = Some(unnumbered_recipes(&text));
            for (k, line) in text.lines().enumerate() {
                let rank = k as u32;
                if line.starts_with("G ") && gfx_rules(line).is_some_and(|n| n != super::compbench::PREPARATION_RULES) {
                    GFX_DEAD[2].fetch_add(1, Ordering::Relaxed);
                } else if let Some(r) = line.strip_prefix("G ").and_then(parse_gfx) {
                    if dead.contains(&recipe_digest(&r)) {
                        GFX_DEAD[1].fetch_add(1, Ordering::Relaxed);
                    } else if !super::tablelearn::serves_here(r.vs_seen.learn, rdna::translate::Stage::Vertex) || r.ps_seen.as_ref().is_some_and(|p| !super::tablelearn::serves_here(p.learn, rdna::translate::Stage::Fragment)) {
                        // (Made ahead it would be a pipeline no draw asks for.)
                    } else if super::tune::odd_formats() == 1 && (super::shaders::odd_formats(&r.vs_seen.resources) || r.ps_seen.as_ref().is_some_and(|p| super::shaders::odd_formats(&p.resources))) {
                        // (Known, so that a draw making it does not write it again.)
                        g.set.insert(r);
                        GFX_ODD.fetch_add(1, Ordering::Relaxed);
                    } else if g.set.insert(r.clone()) {
                        add_recipe(&mut g, rank, r);
                        STATS[LOADED].fetch_add(1, Ordering::Relaxed);
                    }
                } else if let Some(rest) = line.strip_prefix("W ") {
                    // (As a K line, of a program that waits for data: `exact_line`.)
                    if let Some(Ok((h, _, spec))) = parse_exact(rest) {
                        if super::shaders::known_waiters() && super::tablelearn::serves_here(spec.learn, spec.stage) && local_ok(spec.cs_local_size) {
                            waiting.entry(h).or_insert_with(|| (rank, Vec::new())).1.push(spec);
                        }
                    }
                } else if let Some(rest) = line.strip_prefix("K ") {
                    // (A compute pipeline's exact key spec, `note_compute_pipeline`: taken whole only
                    // (its checksum: a line cut short by a power loss could read as another spec),
                    // for this build's preparation rules (others' key specs are not this one's: a
                    // change of how key specs are formed changes the rules, and the whole
                    // preparation is made again), kept under the hash its words give; one
                    // recorded under another counted, a sign that the hasher changed.)
                    match parse_exact(rest) {
                        Some(Ok((_, _, spec))) if !super::tablelearn::serves_here(spec.learn, spec.stage) => {}
                        Some(Ok((h, sh, spec))) => {
                            let got = spec_hash_of(&spec);
                            if got != sh {
                                EXACT_STATS[2].fetch_add(1, Ordering::Relaxed);
                            }
                            if exact.insert((h, got), spec).is_none() {
                                EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        Some(Err(())) => {
                            EXACT_STATS[4].fetch_add(1, Ordering::Relaxed);
                        }
                        None => {
                            EXACT_STATS[3].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                } else if let Some((h, s)) = parse(line).filter(|(_, s)| local_ok(s.local) && super::tablelearn::serves_here(s.learn, rdna::translate::Stage::Compute)) {
                    let v = &mut m.entry(h).or_insert_with(|| (rank, Vec::new())).1;
                    if !v.contains(&s) {
                        v.push(s);
                        STATS[LOADED].fetch_add(1, Ordering::Relaxed);
                    }
                }
                LINES.store(k as u64 + 1, Ordering::Relaxed);
            }
        }
        // A program known to wait runs in that form alone: its older lines name the other one.
        super::shaders::know_waiters(waiting.keys().copied());
        exact.retain(|(h, _), _| !waiting.contains_key(h));
        for (h, (rank, specs)) in waiting {
            m.insert(h, (rank, Vec::new()));
            for spec in specs {
                let s = Seen::told(&spec);
                let v = &mut m.get_mut(&h).unwrap().1;
                if !v.contains(&s) {
                    v.push(s);
                    STATS[LOADED].fetch_add(1, Ordering::Relaxed);
                }
                exact.insert((h, exact_id(spec_hash_of(&spec), true)), spec);
            }
        }
        let uses = STORE.get().and_then(|p| std::fs::read(p.with_file_name("shader-used.txt")).ok()).map(|b| String::from_utf8_lossy(&b).into_owned());
        let used_specs=uses.as_deref().map(used::told_specs);
        for (&h,(waits,specs)) in used_specs.iter().flatten() {
            if !*waits && super::shaders::gpu_loads(h)==rdna::analysis::GpuLoads::Data {continue;}
            if *waits {
                super::shaders::know_waiters(std::iter::once(h));
                exact.retain(|(code,_),_|*code!=h);
            }
            for spec in specs {
                exact.insert((h,exact_id(spec_hash_of(spec),*waits)),spec.clone());
            }
        }
        *USED_SPECS.lock()=used_specs;
        *USED.lock() = uses.as_deref().map(used::told);
        *USED_GFX.lock() = uses.as_deref().map(used::told_graphics);
        // A binary served from a shared list may never have added a legacy G row.
        // Its full used record is sufficient to prepare it next time.
        for r in USED_GFX.lock().as_ref().into_iter().flatten() {
            let exists=if r.vs==0 {g.recipes.iter().any(|(_,old)|old==r)}
                else {g.by_hash.get(&r.vs).is_some_and(|ids|ids.iter().any(|&i|g.recipes[i].1==*r))};
            if !exists {add_recipe(&mut g,0,r.clone());}
        }
        *USED_EXACT.lock() = uses.as_deref().map(used::told_exact);
        let mut codes: HashMap<u64, std::sync::Arc<Vec<u32>>> = HashMap::new();
        if let Some(b) = code_path().and_then(|p| std::fs::read(p).ok()) {
            let (passed, bad);
            (codes, passed, bad) = parse_codes(&b);
            if passed > 0 {
                crate::warn!("gpu: the learned programs' code file has a damaged part ({passed} bytes passed, {bad} records not matching their hash; a write cut short, e.g. by a power loss): the records after it read");
            }
        }
        STATS[CODES_LOADED].fetch_add(codes.len() as u64, Ordering::Relaxed);
        *LEARNED.lock() = Some(m);
        *GFX.lock() = Some(g);
        *STORED_CODES.lock() = Some(codes.keys().copied().collect());
        *CODES.lock() = Some(codes);
        *EXACT.lock() = Some(exact);
    });
}

/// The exact key specs of the compute pipelines sessions made (`note_compute_pipeline`), by (code
/// hash, spec hash): the store's `K` lines. [loaded, kept this session, loaded under another hash,
/// lines not read (cut short, damaged, unknown words), lines of other preparation rules].
static EXACT: Mutex<Option<HashMap<(u64, u64), Spec>>> = Mutex::new(None);
pub(crate) static EXACT_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// FNV-1a over `b` (a `K` line's checksum).
pub(super) fn fnv64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |a, &x| (a ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

/// A `K` line (without its `K `): `<code hash> <spec hash> r<rules> <spec words> <checksum>`.
/// Some(Ok): its code hash, spec hash and spec; Some(Err): whole, of other preparation rules;
/// None: not read.
fn parse_exact(rest: &str) -> Option<Result<(u64, u64, Spec), ()>> {
    let (body, sum) = rest.rsplit_once(' ')?;
    if u64::from_str_radix(sum, 16).ok()? != fnv64(body.as_bytes()) {
        return None;
    }
    let mut w = body.splitn(4, ' ');
    let h = u64::from_str_radix(w.next()?, 16).ok()?;
    let sh = u64::from_str_radix(w.next()?, 16).ok()?;
    let rules: u32 = w.next()?.strip_prefix('r')?.parse().ok()?;
    if rules != super::compbench::PREPARATION_RULES {
        return Some(Err(()));
    }
    Some(Ok((h, sh, Spec::from_words(w.next()?)?)))
}

/// A spec's place in `EXACT`: its hash, another one for the form that reads its data on the GPU.
fn exact_id(sh: u64, waits: bool) -> u64 {
    sh ^ if waits { 0x5741_4954 } else { 0 }
}

/// A `K` line for `parse_exact`; `W` when the version reads its data on the GPU
/// (`shaders::know_waiters`): its plan, so its resources too, are not those of a `K`.
fn exact_line(h: u64, sh: u64, waits: bool, spec: &Spec) -> String {
    let body = format!("{h:016x} {sh:016x} r{} {}", super::compbench::PREPARATION_RULES, spec.to_words());
    format!("{} {body} {:016x}\n", if waits { "W" } else { "K" }, fnv64(body.as_bytes()))
}

/// A spec's hash as pipeline keys take it.
fn spec_hash_of(s: &Spec) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

/// A compute pipeline this session made (`exec::compute_pipe_create`, at a dispatch, in the
/// background or ahead): its exact key spec kept once, with its program's code, so that the
/// compute step makes it again after a driver update, a version that translates differently or a
/// store the driver refuses (`exact_work`). Until 2026-11-21 only the learned specs were kept, and
/// they cannot name batched programs' address variants, LOD-statistics variants or every
/// buffer-format mix: a store the compute step made again left ~330 compute pipelines to the first
/// session. The compute step's own pipelines (no program address) are not kept. Only the check
/// and a queue's push here, on the creating thread (a command processor's, often): the code and
/// the store's line are written by a thread of their own (`exact_writer`; done inline at first,
/// the character creation's frames hitched 5 times as much and the self-play's menu presses
/// repeated).
pub(crate) fn note_compute_pipeline(addr: u64, tr: &super::shaders::Translated) {
    // (`DS_EXACT_SPECS=0`, a test: none kept.)
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("DS_EXACT_SPECS").ok().as_deref() == Some("0")) {
        return;
    }
    if addr == 0 {
        return;
    }
    let Ok((h, sh, waits)) = kept_compute(tr) else { return };
    load();
    {
        let mut g = EXACT.lock();
        let m = g.get_or_insert_with(HashMap::new);
        if m.contains_key(&(h, exact_id(sh, waits))) {
            return;
        }
        m.insert((h, exact_id(sh, waits)), tr.spec.clone());
    }
    EXACT_JOBS.lock().push_back((addr, h, sh, waits, tr.spec.clone()));
    if !EXACT_WRITER.swap(true, Ordering::Relaxed) {
        let _ = std::thread::Builder::new().name("exact-specs".into()).spawn(exact_writer);
    }
    EXACT_CV.notify_one();
}

/// The code hash and spec hash a compute version is kept under, and whether it reads its data on
/// the GPU; else why it is not kept.
fn kept_compute(tr: &super::shaders::Translated) -> Result<(u64, u64, bool), &'static str> {
    if tr.spec.stage != rdna::translate::Stage::Compute || !local_ok(tr.spec.cs_local_size) {
        return Err("not a compute program with a workgroup size of the console's");
    }
    // (Not a diagnosis's variants: probes, dumps, outlier counts, exact ballasts; the review of
    // 2026-11-21.)
    let d = &tr.spec;
    if d.probe.is_some() || d.dump.is_some() || d.outlier.is_some() || d.mark_twice || d.touch_twice || d.part_twice || d.pt_linear || d.dep_loads || d.marks_untouched {
        return Err("a diagnosis's variant");
    }
    let sh = spec_hash_of(&tr.spec);
    let plan_key = tr.key ^ sh.rotate_left(1);
    let h = crate::gpu::shaders::unsalted(plan_key ^ (tr.spec.user_sgprs as u64) << 48 ^ (tr.spec.user_base as u64) << 56);
    // (By the translation itself: one made before its program was found waiting is the other form.)
    match crate::gpu::shaders::captured_plan_mode(tr, h) {
        Some(0) => Ok((h, sh, false)),
        Some(1) if crate::gpu::shaders::known_waiters() => Ok((h, sh, true)),
        _ => Err("its program was found waiting for data, so its form is this session's own"),
    }
}

/// The exact specs waiting for their code and line (`note_compute_pipeline`).
static EXACT_JOBS: Mutex<std::collections::VecDeque<(u64, u64, u64, bool, Spec)>> = Mutex::new(std::collections::VecDeque::new());
static EXACT_CV: Condvar = Condvar::new();
static EXACT_WRITER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Keeps each queued spec's program code and writes their lines, those queued together in one
/// append, below normal priority.
fn exact_writer() {
    crate::log::set_thread_name("exact-specs");
    unsafe {
        crate::platform::os::Win32::System::Threading::SetThreadPriority(crate::platform::os::Win32::System::Threading::GetCurrentThread(), crate::platform::os::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL);
    }
    loop {
        let busy = EXACT_BUSY.lock();
        let jobs: Vec<(u64, u64, u64, bool, Spec)> = {
            let mut g = EXACT_JOBS.lock();
            if g.is_empty() {
                drop(busy);
                while g.is_empty() {
                    EXACT_CV.wait(&mut g);
                }
                continue;
            }
            g.drain(..).collect()
        };
        exact_write(jobs);
        drop(busy);
    }
}

/// Held while queued specs are written (`exact_flush` waits for a batch in hand).
static EXACT_BUSY: Mutex<()> = Mutex::new(());

/// The queued specs' code kept and their lines written. A spec whose code could not be kept (its
/// program unmapped or replaced meanwhile) leaves the map, so that its next creation queues it
/// again (the review of 2026-11-21).
fn exact_write(jobs: Vec<(u64, u64, u64, bool, Spec)>) {
    let mut lines = String::new();
    for (addr, h, sh, waits, spec) in jobs {
        keep_code(addr, h);
        if CODES.lock().as_ref().is_some_and(|c| c.contains_key(&h)) {
            EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
            lines.push_str(&exact_line(h, sh, waits, &spec));
        } else if let Some(m) = EXACT.lock().as_mut() {
            m.remove(&(h, exact_id(sh, waits)));
        }
    }
    if !lines.is_empty() {
        store_line(&lines);
    }
}

/// At the session's end: the specs still queued written (the writer's batch in hand first, 2 s at
/// most: a writer held up does not hold the end).
pub(crate) fn exact_flush() {
    super::pipeuse::flush();
    if let Some(_busy) = EXACT_BUSY.try_lock_for(std::time::Duration::from_secs(2)) {
        let jobs: Vec<(u64, u64, u64, bool, Spec)> = EXACT_JOBS.lock().drain(..).collect();
        if !jobs.is_empty() {
            exact_write(jobs);
        }
    }
}

/// The exact key specs sessions made whose program's code is kept (`--precompile-all`'s list), each
/// with whether a dispatch is on record as having run or asked for it.
pub(crate) fn exact_work() -> Vec<(u64, std::sync::Arc<Vec<u32>>, Spec, bool)> {
    load();
    let codes = CODES.lock().clone().unwrap_or_default();
    let used = USED_EXACT.lock().clone().unwrap_or_default();
    EXACT.lock().as_ref().map(|m| m.iter().filter_map(|((h, _), s)| Some((*h, codes.get(h)?.clone(), s.clone(), !by_use() || used.contains(&(*h, spec_hash_of(s)))))).collect()).unwrap_or_default()
}

/// Fill the disk store with each recorded compute variant that has kept code.
#[cfg(unix)]
pub(crate) fn prebuild_translations(store: std::path::PathBuf, requested: usize) -> Result<i32, String> {
    use std::sync::atomic::AtomicUsize;
    use super::shaders::PrebuildTranslation;

    super::trcache::open_prebuild(store)?;
    // Normal GPU setup creates the mirror before settling how programs reach the
    // bases, which is part of the live translation key.
    if !super::exec::enabled() {
        return Err("--prebuild-translations requires GPU execution to be enabled".into());
    }
    if let Some(b) = rdna::translate::base_push() {
        crate::info!("translation prebuild: base addresses pushed (no address in the keys){}", if b.long_from_header { "; long programs read their header" } else { "" });
    } else {
        crate::info!("translation prebuild: dynamic addresses");
    }

    let began = std::time::Instant::now();
    let mut work = exact_work();
    let records = EXACT.lock().as_ref().map_or(0, HashMap::len);
    let missing_code = records.saturating_sub(work.len());
    work.sort_unstable_by_key(|(h, code, s, _)| (std::cmp::Reverse(code.len()), *h, spec_hash_of(s)));
    let workers = bounded_translation_workers(requested).min(work.len());
    crate::info!("translation prebuild: {records} recorded variants, {} with code, {workers} workers", work.len());
    let next = AtomicUsize::new(0);
    let counts: [AtomicUsize; 3] = std::array::from_fn(|_| AtomicUsize::new(0));
    let error = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    if error.lock().is_some() {
                        break;
                    }
                    let Some((h, code, spec, _)) = work.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                    match super::shaders::prebuild_translation(code, *h, spec) {
                        Ok(PrebuildTranslation::Existing) => { counts[0].fetch_add(1, Ordering::Relaxed); }
                        Ok(PrebuildTranslation::Written) => { counts[1].fetch_add(1, Ordering::Relaxed); }
                        Ok(PrebuildTranslation::Refused(reason)) => {
                            if counts[2].fetch_add(1, Ordering::Relaxed) < 12 {
                                crate::warn!("translation prebuild: {h:016x}/{:016x}: {reason}", spec_hash_of(spec));
                            }
                        }
                        Err(reason) => {
                            error.lock().get_or_insert(reason);
                            break;
                        }
                    }
                }
            });
        }
    });
    let [existing, written, refused] = counts.map(|n| n.into_inner());
    crate::info!("translation prebuild: {existing} valid existing, {written} written, {refused} refused, {missing_code} without code in {:.1}s", began.elapsed().as_secs_f64());
    if let Some(reason) = error.into_inner() {
        crate::error!("translation prebuild stopped: {reason}");
        return Ok(2);
    }
    Ok(i32::from(refused != 0 || missing_code != 0))
}

#[cfg(unix)]
fn init_graphics_prebuild_profile() -> Result<(), String> {
    // Normal GPU setup creates the mirror before settling how programs reach the
    // bases, which is part of the live translation key.
    if !super::exec::enabled() {
        return Err("graphics prebuild requires GPU execution to be enabled".into());
    }
    if let Some(b) = rdna::translate::base_push() {
        crate::info!("graphics prebuild: base addresses pushed (no address in the keys){}", if b.long_from_header { "; long programs read their header" } else { "" });
    } else {
        crate::info!("graphics prebuild: dynamic addresses");
    }

    Ok(())
}

/// Replays recorded pipeline inputs with their live creation paths. Each driver
/// handle is released after creation, allowing the normal disk store to serve it later.
#[cfg(all(unix, gpu_vulkan))]
pub(crate) fn prebuild_graphics(shaders: &std::path::Path, requested: usize) -> Result<i32, String> {
    use std::sync::atomic::AtomicUsize;

    super::pcache::background_process();
    super::pcache::open_prebuild(&shaders.join("pipelines"))?;
    init_graphics_prebuild_profile()?;
    let replay_set = super::hal::gfx_replay::work(shaders)?;
    let graphics = &replay_set.records;
    if graphics.is_empty() {
        return Err("no compatible resolved graphics captures; record them with DS_CAPTURE_GFX_PREBUILD=1".into());
    }

    let began = std::time::Instant::now();
    let initial_write_failures = super::pcache::WRITE_FAILS.load(Ordering::Relaxed);
    let workers = bounded_translation_workers(requested).min(graphics.len());
    crate::info!("graphics prebuild: {} live graphics captures on {workers} workers", graphics.len());
    let next = AtomicUsize::new(0);
    let succeeded = AtomicUsize::new(0);
    let quarantined = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let stopped = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                if stopped.lock().is_some() {
                    break;
                }
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(path) = graphics.get(i) else { break };
                match super::hal::gfx_replay::replay(path) {
                    Ok(true) => { succeeded.fetch_add(1, Ordering::Relaxed); }
                    Ok(false) => { quarantined.fetch_add(1, Ordering::Relaxed); }
                    Err(e) => {
                        if e.contains("DEVICE_LOST") {
                            stopped.lock().get_or_insert_with(|| e.clone());
                        }
                        if failed.fetch_add(1, Ordering::Relaxed) < 12 {
                            crate::warn!("graphics prebuild: {}: {e}", path.display());
                        }
                    }
                }
                if super::pcache::store_full() || super::pcache::store_unwritable() {
                    stopped.lock().get_or_insert_with(|| "pipeline store is full or unwritable".into());
                }
            });
        }
    });
    let succeeded = succeeded.into_inner();
    let failed = failed.into_inner();
    let quarantined = quarantined.into_inner();
    let write_failures = super::pcache::WRITE_FAILS.load(Ordering::Relaxed).saturating_sub(initial_write_failures);
    crate::info!("graphics prebuild: {succeeded} created or replayed, {failed} failed, {quarantined} quarantined, {write_failures} cache write failures in {:.1}s", began.elapsed().as_secs_f64());
    if let Some(reason) = stopped.into_inner() {
        crate::error!("graphics prebuild stopped: {reason}");
        return Ok(2);
    }
    Ok(i32::from(failed != 0 || quarantined != 0 || write_failures != 0))
}

/// The code file's records ([code hash, word count, words], appended): each taken when its words
/// match its hash. Anything else, e.g. the zeros a write cut short by a power loss leaves (the
/// file's length kept, not its data), is passed in 4-byte steps, the records' alignment, to the
/// next record: the records after it are read, and a program whose record was lost is kept again
/// when next met (until 2026-11-20 the reading stopped there, and what later sessions kept was
/// never read again). With the bytes passed and the records that did not match their hash.
fn parse_codes(b: &[u8]) -> (HashMap<u64, std::sync::Arc<Vec<u32>>>, usize, usize) {
    const MOST_WORDS: usize = 1 << 18;
    let mut codes = HashMap::new();
    let (mut at, mut passed, mut bad) = (0usize, 0usize, 0usize);
    while at + 12 <= b.len() {
        let h = u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        let n = u32::from_le_bytes(b[at + 8..at + 12].try_into().unwrap()) as usize;
        let end = at + 12 + 4 * n;
        if h == 0 || n == 0 || n > MOST_WORDS || end > b.len() {
            at += 4;
            passed += 4;
            continue;
        }
        let words: Vec<u32> = b[at + 12..end].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        if !super::shaders::names_code(&words, h) {
            at += 4;
            passed += 4;
            bad += 1;
            continue;
        }
        codes.insert(h, std::sync::Arc::new(words));
        at = end;
    }
    (codes, passed, bad)
}

/// The code file beside the store.
fn code_path() -> Option<std::path::PathBuf> {
    STORE.get().map(|p| p.with_extension("code"))
}

/// Whether the code of `h` is still to be written to the code file; the caller that gets `true`
/// writes it. (Not by `CODES`: a list's programs are there from the moment the game hands them over,
/// and until 2026-12-29 none of them was ever written: 1,693 programs of a first GTA VI
/// session with a list, so the next session had their versions and not their code.)
fn claim_code(h: u64) -> bool {
    STORED_CODES.lock().get_or_insert_with(Default::default).insert(h)
}

/// Keeps the code of the program at `addr` (code hash `h`) unless kept.
fn keep_code(addr: u64, h: u64) {
    load();
    if STORED_CODES.lock().as_ref().is_some_and(|m| m.contains(&h)) {
        return;
    }
    // (A program linked with the functions it calls has another name than its own words.)
    let words = match super::shaders::farkept::kept(h) {
        Some(words) => words,
        None => match super::shaders::program_code(addr) {
            Ok((words, hash)) if hash == h => words,
            _ => return,
        },
    };
    let mut rec = Vec::with_capacity(12 + 4 * words.len());
    rec.extend_from_slice(&h.to_le_bytes());
    rec.extend_from_slice(&(words.len() as u32).to_le_bytes());
    for w in &words {
        rec.extend_from_slice(&w.to_le_bytes());
    }
    if !claim_code(h) {
        return;
    }
    CODES.lock().get_or_insert_with(HashMap::new).entry(h).or_insert_with(|| std::sync::Arc::new(words));
    STATS[CODES_KEPT].fetch_add(1, Ordering::Relaxed);
    if let Some(p) = code_path() {
        super::aside::later(move || {
            let _ = std::fs::OpenOptions::new().create(true).append(true).open(p).and_then(|mut f| f.write_all(&rec));
        });
    }
}

/// The learned compute programs whose code is kept, with their specs
/// (`--compile-bench`).
pub(crate) fn learned_compute() -> Vec<(u64, std::sync::Arc<Vec<u32>>, Vec<Spec>)> {
    load();
    let codes = CODES.lock().clone().unwrap_or_default();
    learned(|m| {
        m.iter()
            .filter_map(|(h, (_, seen))| {
                let code = codes.get(h)?.clone();
                let specs = seen.iter().map(|s| s.spec(0, *h)).collect();
                Some((*h, code, specs))
            })
            .collect()
    })
}

/// Whether program `code_hash` has learned specs, none of them batched, and
/// its code kept: the session's start makes those pipelines ahead (`early`),
/// so a run of its dispatches keeps it unbatched while its batched pipeline
/// is made (`shaders::mark_batchable`).
pub(crate) fn learned_unbatched_only(code_hash: u64) -> bool {
    learned(|m| m.get(&code_hash).is_some_and(|(_, v)| !v.is_empty() && v.iter().all(|s| !s.batched))) && code_of(code_hash).is_some()
}

fn code_of(h: u64) -> Option<std::sync::Arc<Vec<u32>>> {
    load();
    CODES.lock().as_ref().and_then(|m| m.get(&h).cloned())
}

/// Most pipelines queued at the start of a session (`early`).
const EARLY_MAX: usize = 2500;

/// Queues the learned pipelines whose programs' code is kept, by rank, up
/// to EARLY_MAX (once, when the workers start).
fn early() {
    load();
    if LIVE_ONLY.load(Ordering::Relaxed) {
        let t = std::time::Instant::now();
        let jobs = live_jobs();
        LIVE[10].store(jobs.len() as u64, Ordering::Relaxed);
        let _ = LIVE_BEGAN.set(std::time::Instant::now());
        crate::info!(
            "gpu: pipelines ahead: {} programs' and recipes' pipelines of the last sessions queued for {} workers at the lowest priority, from the stores ({} ms to list; DS_PIPE_AHEAD=0: not)",
            jobs.len(),
            WORKERS.load(Ordering::Relaxed),
            t.elapsed().as_millis()
        );
        let mut q = QUEUE.lock();
        for (r, j) in jobs {
            q.ready.push(std::cmp::Reverse((r | STARTUP, j)));
        }
        CV.notify_all();
        return;
    }
    let codes: std::collections::HashSet<u64> = CODES.lock().as_ref().map(|m| m.keys().copied().collect()).unwrap_or_default();
    let mut jobs: Vec<(u32, Job)> = Vec::new();
    learned(|m| {
        for (h, (rank, _)) in m.iter() {
            if codes.contains(h) && (!shared::loading::has_list() || used_compute(*h)) {
                jobs.push((*rank, Job::Code(*h)));
            }
        }
    });
    let already:std::collections::HashSet<_>=jobs.iter().filter_map(|(_,j)|match j {Job::Code(h)=>Some(*h),_=>None}).collect();
    let observed:Vec<_>=USED_SPECS.lock().as_ref().into_iter().flat_map(|m|m.keys().copied()).collect();
    for h in observed {
        if codes.contains(&h) && !already.contains(&h) {jobs.push((rank(h).unwrap_or(u32::MAX),Job::Code(h)));}
    }
    let graphics:Vec<_>=gfx_learned(|g|g.recipes.iter().enumerate()
        .filter(|(_,(_,r))|codes.contains(&r.vs)&&(r.ps==0||codes.contains(&r.ps)))
        .map(|(i,(rank,_))|(*rank,i)).collect());
    jobs.extend(graphics.into_iter().filter(|&(_,i)|ahead_graphics(i)).map(|(rank,i)|(rank,Job::Gfx(i))));
    // The earliest used first; the rest (later areas, a growing store) when
    // their objects are created, so a session holds at most EARLY_MAX
    // pipelines it may not need.
    jobs.sort_unstable();
    jobs.truncate(EARLY_MAX);
    {
        let mut q = QUEUED_HASHES.lock();
        let q = q.get_or_insert_with(Default::default);
        jobs.retain(|(_, j)| match j {
            Job::Code(h) => q.insert(*h),
            _ => true,
        });
    }
    gfx_learned(|g| {
        jobs.retain(|(_, j)| match j {
            Job::Gfx(i) => g.queued.insert(*i),
            _ => true,
        })
    });
    STATS[EARLY].fetch_add(jobs.len() as u64, Ordering::Relaxed);
    // (After every job of an object the title created, which a level being
    // loaded is about to use: FINDINGS.md 2026-11-06 late morning.)
    let mut q = QUEUE.lock();
    for (r, j) in jobs {
        q.ready.push(std::cmp::Reverse((r | STARTUP, j)));
    }
    CV.notify_all();
}

/// The rank bit of jobs queued at the session's start (`early`): the jobs
/// of objects the title creates go first.
const STARTUP: u32 = 1 << 31;
/// Programs and graphics pipelines queued again for an object the title
/// created after their start-up job.
static URGENT_HASHES: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
static URGENT_GFX: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
/// Jobs queued again that way: [compute, graphics].
static URGENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn add_recipe(g: &mut GfxLearned, rank: u32, r: GfxRecipe) {
    let i = g.recipes.len();
    let mut hashes = vec![r.vs, r.ps];
    for stage in [&r.vs_seen, r.ps_seen.as_ref().unwrap_or(&r.vs_seen)] {
        if let Some(source) = stage.fused { hashes.extend([source.front, source.back]); }
    }
    hashes.sort_unstable(); hashes.dedup();
    for h in hashes.into_iter().filter(|h| *h != 0) { g.by_hash.entry(h).or_default().push(i); }
    g.recipes.push((rank, r));
}

/// The learned compute specs.
fn learned<R>(f: impl FnOnce(&mut HashMap<u64, (u32, Vec<Seen>)>) -> R) -> R {
    load();
    let mut g = LEARNED.lock();
    f(g.get_or_insert_with(HashMap::new))
}

/// The number classes the images of a compute plan's program were built for by the learned specs, by
/// resource: bit 0 Float, bit 1 integers (`shaders::uses`).
pub(crate) fn built_classes(plan_key: u64) -> Vec<u8> {
    learned(|m| {
        let mut out = Vec::new();
        for (code, sgprs) in super::shaders::plan_key_codes(plan_key) {
            for s in m.get(&code).into_iter().flat_map(|e| &e.1).filter(|s| ((s.rsrc2 >> 1) & 0x1F).min(16) as u16 == sgprs) {
                out.resize(out.len().max(s.resources.len()), 0u8);
                for (o, r) in out.iter_mut().zip(&s.resources) {
                    if let ResSpec::Image { class, .. } = r {
                        *o |= if *class == rdna::translate::NumClass::Float { 1 } else { 2 };
                    }
                }
            }
        }
        out
    })
}

/// The learned graphics pipelines.
fn gfx_learned<R>(f: impl FnOnce(&mut GfxLearned) -> R) -> R {
    load();
    let mut g = GFX.lock();
    f(g.get_or_insert_with(GfxLearned::default))
}

/// Appends a line to the store, aside (`super::aside`).
fn store_line(line: &str) {
    // (Lines written together count each: the next learned spec's rank.)
    LINES.fetch_add(line.matches('\n').count().max(1) as u64, Ordering::Relaxed);
    let line = line.to_string();
    super::aside::later(move || append_line(&line));
}

fn append_line(line: &str) {
    if let Some(p) = STORE.get() {
        // (A store whose last line was cut short, by a power loss: this session's first line on a
        // line of its own, not glued to it. Until the first line is written the appends go one
        // at a time, so the first written is the one that gets the newline, spent only once
        // written; then they go as they come. The reviews of 2026-11-21.)
        static APPEND: Mutex<Option<bool>> = Mutex::new(None);
        static SETTLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let append = |text: &str| std::fs::OpenOptions::new().create(true).append(true).open(p).and_then(|mut f| f.write_all(text.as_bytes()));
        let r = if SETTLED.load(Ordering::Acquire) {
            append(line)
        } else {
            let mut cut = APPEND.lock();
            if cut.is_none() {
                use std::io::{Read, Seek};
                *cut = Some(
                    std::fs::File::open(p)
                        .ok()
                        .and_then(|mut f| {
                            let len = f.metadata().ok()?.len();
                            if len == 0 {
                                return Some(false);
                            }
                            f.seek(std::io::SeekFrom::Start(len - 1)).ok()?;
                            let mut b = [0u8; 1];
                            f.read_exact(&mut b).ok()?;
                            Some(b[0] != b'\n')
                        })
                        .unwrap_or(false),
                );
            }
            let first = *cut == Some(true);
            let r = if first { append(&format!("\n{line}")) } else { append(line) };
            if !first || r.is_ok() {
                *cut = Some(false);
                SETTLED.store(true, Ordering::Release);
            }
            r
        };
        if let Err(e) = r {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                crate::warn!("gpu: learned specs not stored in {} ({e})", p.display());
            }
        }
    }
}

/// The title created a compute shader object for the program at `addr`.
pub fn created(addr: u64, rsrc2: u32, local: [u32; 3], modifier: u32) {
    STATS[OBJECTS].fetch_add(1, Ordering::Relaxed);
    // (`DS_COMPILE_TRACE=1`: when, against the program's first dispatch,
    // the lead a pipeline made from the object would have.)
    if super::exec::compile_trace_on() {
        crate::info!("compile trace: compute object created for cs {addr:#x} at flip {}", super::FRAMES.load(Ordering::Relaxed));
    }
    remember_created(addr,Some(Created {rsrc2,local,modifier,registration:guest_gpu::shader_metadata::shader_registration(addr)}));
    note_object(addr);
    if super::tune::precompile() >= 2 {
        // (A program in a loaded module's image first: its guess is made at once, `run`; the
        // title creates ~6,600 objects at its start, looked at in ~4 s.)
        if in_module(addr) {
            QUEUE.lock().fresh.push_front(addr);
        } else {
            QUEUE.lock().fresh.push_back(addr);
        }
        CV.notify_one();
        ensure_workers();
    }
}

/// The title created a vertex (NGG) or pixel shader object for the program
/// at `addr`: learned graphics pipelines of its program are made once the
/// other stage's program has an object too.
pub fn created_graphics(addr: u64, pixel: bool) {
    // The title may reuse a former compute program's address for graphics code.
    remember_created(addr,None);
    GFX_OBJECTS[pixel as usize].fetch_add(1, Ordering::Relaxed);
    note_object(addr);
    if super::exec::compile_trace_on() {
        crate::info!("compile trace: {} object created for {addr:#x} at flip {}", if pixel { "pixel" } else { "vertex" }, super::FRAMES.load(Ordering::Relaxed));
    }
    if super::tune::precompile() >= 2 {
        QUEUE.lock().fresh.push_back(addr);
        CV.notify_one();
        ensure_workers();
    }
}

/// Objects created and not looked at yet (in creation order), and programs
/// with specs to make, the earliest first dispatched first (by rank; the
/// guesses of `precompile` 3 after all learned ones).
struct Queues {
    fresh: std::collections::VecDeque<u64>,
    ready: std::collections::BinaryHeap<std::cmp::Reverse<(u32, Job)>>,
}

/// A pipeline job: a compute program by its object's address or by its
/// kept code (code hash), a learned graphics pipeline (index).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Job {
    Addr(u64),
    Code(u64),
    Gfx(usize),
}

/// Jobs taken from `QUEUE` by the workers, and of them finished (`work`).
static TAKEN: AtomicU64 = AtomicU64::new(0);
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// The precompile's work for the shader progress (`crate::shaderprog`): (jobs queued or being
/// done, jobs finished). In jobs, not pipelines: an object looked at, a program's or a graphics
/// pipeline's job, each one.
pub fn work() -> (usize, u64) {
    let q = QUEUE.lock();
    let queued = q.fresh.len() + q.ready.len();
    drop(q);
    let done = FINISHED.load(Ordering::Relaxed);
    (queued + TAKEN.load(Ordering::Relaxed).saturating_sub(done) as usize, done)
}

static QUEUE: Mutex<Queues> = Mutex::new(Queues { fresh: std::collections::VecDeque::new(), ready: std::collections::BinaryHeap::new() });
static CV: Condvar = Condvar::new();
static WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// [pipelines created, their ns (translation included), present already,
/// objects with no spec to make, failed, objects done].
static DONE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

thread_local! {
    /// This precompile thread's own handle (`boostable_thread`).
    static HANDLE: std::cell::Cell<Option<isize>> = const { std::cell::Cell::new(None) };
}

/// Raised priorities (`boost`), for the status line.
static BOOSTS: AtomicU64 = AtomicU64::new(0);

/// The calling thread's handle if it is a precompile thread (`exec`'s
/// pipeline flights record it).
pub(crate) fn boostable_thread() -> Option<isize> {
    HANDLE.with(|h| h.get())
}

/// A command processor waits for a pipeline a precompile thread is making:
/// that thread runs above normal until its job ends (`worker`).
pub(crate) fn boost(h: isize) {
    use crate::platform::os::Win32::System::Threading::{SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
    unsafe { SetThreadPriority(h as _, THREAD_PRIORITY_ABOVE_NORMAL) };
    BOOSTS.fetch_add(1, Ordering::Relaxed);
}

/// The lowest priority again (after each job).
fn lower() {
    use crate::platform::os::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
}

/// These workers make no guess (`guesses_in_pauses`).
static GUESSES_ELSEWHERE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Programs nothing was recorded of are built from `before_play`'s list only, while the title's time
/// stands still: these workers leave out the guesses they make for loaded modules' programs, which
/// would run beside builds the title waits for. Set before the title creates its first object.
pub(crate) fn guesses_in_pauses(on: bool) {
    GUESSES_ELSEWHERE.store(on, Ordering::Relaxed);
}

/// The workers take no job (`build_pause`).
static HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// While a set of programs is built with the title's time standing still (`before_play`), these
/// workers take no new job: they would make the same graphics pairs, and in the same memory. The
/// jobs in hand end as ever; those queued stay queued until `false`.
pub(crate) fn build_pause(on: bool) {
    // (Under the queue's lock: a worker between its look at the flag and its wait would sleep on.)
    let _q = QUEUE.lock();
    HELD.store(on, Ordering::Release);
    if !on {
        CV.notify_all();
    }
}

fn ensure_workers() {
    let want = super::tune::precompile_workers().min(16) as usize;
    while WORKERS.load(Ordering::Acquire) < want {
        let n = WORKERS.fetch_add(1, Ordering::AcqRel);
        if n >= want {
            WORKERS.fetch_sub(1, Ordering::AcqRel);
            break;
        }
        let name = format!("gpu-precompile{n}");
        let r = crate::thread::spawn_host(
            &name.clone(),
            8 << 20,
            Box::new(move || {
                crate::log::set_thread_name(&name);
                crate::exception::arm_watch_current_thread(false);
                // Idle time only: the command processors and the title first.
                // A real handle (the pseudo-handle names the caller) lets a
                // waiting thread raise this one (`boost`).
                unsafe {
                    use crate::platform::os::Win32::System::Threading::{GetCurrentThreadId, OpenThread, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION};
                    let h = OpenThread(THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, 0, GetCurrentThreadId());
                    if !h.is_null() {
                        HANDLE.with(|c| c.set(Some(h as isize)));
                    }
                }
                lower();
                worker();
            }),
        );
        if let Err(e) = r {
            crate::warn!("gpu: no precompile worker ({e})");
            WORKERS.fetch_sub(1, Ordering::AcqRel);
            break;
        }
    }
}

fn worker() {
    // The title creates its first shader objects before the device exists.
    while !crate::gpu::hal::ready() {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    // (And until the translator's addresses are set, where a session fixes them: they are part
    // of every key made from here on. A session without GPU execution never sets them.)
    let t = std::time::Instant::now();
    while !super::fixedva::settled() && t.elapsed().as_secs() < 30 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    static EARLY_ONCE: std::sync::Once = std::sync::Once::new();
    EARLY_ONCE.call_once(early);
    loop {
        // Looking at a created object is cheap (its code hash), making a
        // pipeline is not: every object is looked at first.
        let (fresh, job) = {
            let mut q = QUEUE.lock();
            loop {
                if HELD.load(Ordering::Acquire) {
                    CV.wait(&mut q);
                    continue;
                }
                // (A job of rank 0 first: a module's guess, `classify`.)
                if matches!(q.ready.peek(), Some(std::cmp::Reverse((0, _)))) {
                    if let Some(std::cmp::Reverse((r, j))) = q.ready.pop() {
                        break (None, Some((r, j)));
                    }
                }
                if let Some(a) = q.fresh.pop_front() {
                    break (Some(a), None);
                } else if let Some(std::cmp::Reverse((r, j))) = q.ready.pop() {
                    break (None, Some((r, j)));
                }
                CV.wait(&mut q);
            }
        };
        TAKEN.fetch_add(1, Ordering::Relaxed);
        if let Some(a) = fresh {
            classify(a);
            FINISHED.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        // (Jobs queued at the session's start make the store's binaries
        // only: what an area needs alive comes with its objects, `pipeuse`.)
        match job {
            None => {}
            Some((_, Job::Addr(a))) => {
                run(a);
                DONE[5].fetch_add(1, Ordering::Relaxed);
            }
            Some((_, Job::Code(h))) if LIVE_ONLY.load(Ordering::Relaxed) => {
                live_code(h);
                live_done();
            }
            Some((r, Job::Gfx(i))) if LIVE_ONLY.load(Ordering::Relaxed) => {
                run_gfx(i, r & STARTUP == 0);
                live_done();
            }
            Some((_, Job::Code(h))) => run_code(h),
            Some((r, Job::Gfx(i))) => run_gfx(i, r & STARTUP == 0),
        }
        FINISHED.fetch_add(1, Ordering::Relaxed);
        lower();
    }
}

/// Looks at a created object: its program's code hash, a compute program
/// with learned specs queued by its rank, graphics pipelines it completes
/// queued by theirs.
fn classify(addr: u64) {
    let Ok((code,insts,code_hash)) = super::shaders::program_copy(addr) else {
        DONE[4].fetch_add(1, Ordering::Relaxed);
        return;
    };
    graphics_program(addr,&insts);
    HASH_ADDR.lock().get_or_insert_with(HashMap::new).insert(code_hash, addr);
    if shared::loading::active() {shared::loading::supplied(code_hash,std::sync::Arc::new(code));}
    let compute = current_created(addr).is_some();
    if compute {
        // Only a witnessed program or a primary shared-list program has work.
        let learned_rank = rank(code_hash);
        match learned_rank.or_else(|| (!shared::loading::has_list() && in_module(addr) && !GUESSES_ELSEWHERE.load(Ordering::Relaxed)).then_some(0)) {
            Some(r) => {
                // Learned: its code kept for the next session's start.
                if learned_rank.is_some() {
                    keep_code(addr, code_hash);
                }
                if QUEUED_HASHES.lock().get_or_insert_with(Default::default).insert(code_hash) || super::tune::precompile() >= 3 {
                    QUEUE.lock().ready.push(std::cmp::Reverse((r, Job::Addr(addr))));
                    CV.notify_one();
                } else if URGENT_HASHES.lock().get_or_insert_with(Default::default).insert(code_hash) {
                    // Queued at the start behind the earlier-learned areas:
                    // queued again ahead of them (the later job finds its
                    // pipelines made).
                    URGENT[0].fetch_add(1, Ordering::Relaxed);
                    QUEUE.lock().ready.push(std::cmp::Reverse((r, Job::Addr(addr))));
                    CV.notify_one();
                } else {
                    DONE[5].fetch_add(1, Ordering::Relaxed);
                }
            }
            None => {
                DONE[3].fetch_add(1, Ordering::Relaxed);
                DONE[5].fetch_add(1, Ordering::Relaxed);
            }
        }
        return;
    }
    if gfx_learned(|g| g.by_hash.contains_key(&code_hash)) {
        keep_code(addr, code_hash);
    }
    let jobs: Vec<(u32, usize)> = gfx_learned(|g| {
        let mut v = Vec::new();
        let Some(ids) = g.by_hash.get(&code_hash) else { return v };
        // (Lock order: the learned pipelines, then the addresses.)
        let present = HASH_ADDR.lock();
        let has = |h: u64| present.as_ref().is_some_and(|m| m.contains_key(&h));
        for &i in ids {
            let (rank, r) = &g.recipes[i];
            if (has(r.vs) || r.vs_seen.exact.is_some()) && (r.ps == 0 || has(r.ps) || r.ps_seen.as_ref().is_some_and(|s| s.exact.is_some())) {
                if !g.queued.contains(&i) {
                    v.push((*rank, i));
                } else if URGENT_GFX.lock().get_or_insert_with(Default::default).insert(i) {
                    URGENT[1].fetch_add(1, Ordering::Relaxed);
                    v.push((*rank, i));
                }
            }
        }
        drop(present);
        for &(_, i) in &v {
            g.queued.insert(i);
        }
        v
    });
    if !jobs.is_empty() {
        let mut q = QUEUE.lock();
        for (r, i) in jobs {
            q.ready.push(std::cmp::Reverse((r, Job::Gfx(i))));
        }
        CV.notify_all();
    }
}

/// Whether a learned graphics recipe may have been a mesh stage's (`Spec::ngg_mesh`), and is left
/// out: only a point list drawn without indices takes a mesh stage (`draw_inner`'s `mesh_draw`);
/// lines (class 1) and triangles (class 2) always take the vertex stage, whatever the program
/// could do. Recipes keep no index flag, so a point list (or an unknown class) stays left out
/// when its vertex program makes primitives. (Without the class, every recipe of a primitive
/// shader that makes primitives was left out: none made ahead in Madden, NBA, Ratchet, Demon's
/// Souls, Astro from 2026-12-23 on, on main from 2026-12-20; a0c832d71 had it on its branches.)
fn ambiguous_mesh_recipe(class: u8, makes_primitives: impl FnOnce() -> bool) -> bool {
    !matches!(class, 1 | 2) && makes_primitives()
}

/// The warning that most learned graphics pipelines fail was given (`run_gfx`).
static GFX_FAIL_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Makes the learned graphics pipeline `i` from the programs of the
/// objects created for its stages.
fn run_gfx(i: usize, keep_ok: bool) {
    if !ahead_graphics(i) {return;}
    let Some(id)=recipe_entry_id(i) else {return};
    let _=shared::guard::run_runtime(id,||{
        let (outcome,key)=super::exec::with_ahead_key(||run_gfx_result(i,keep_ok,false));
        if outcome.ready(){if let Some(key)=key{super::before_play::note_prepared(id,('g',key));}}
        outcome
    },shared::guard::completed);
}

fn run_gfx_result(i: usize, keep_ok: bool, full: bool) -> super::compbench::PreparationOutcome {
    use super::compbench::PreparationOutcome as Outcome;
    let Some(r) = gfx_learned(|g| g.recipes.get(i).map(|e| e.1.clone())) else { return Outcome::Skipped };
    let (vs_addr, ps_addr) = {
        let m = HASH_ADDR.lock();
        let m = m.as_ref();
        (m.and_then(|m| m.get(&r.vs).copied()).unwrap_or(0), m.and_then(|m| m.get(&r.ps).copied()).unwrap_or(0))
    };
    // A stage's translation: from the kept code, else the object's program.
    let t = std::time::Instant::now();
    let live = !full && LIVE_ONLY.load(Ordering::Relaxed);
    let translations_only = !full && TR_ONLY.load(Ordering::Relaxed);
    // (A primitive shader making its own primitives is a mesh stage, `Spec::ngg_mesh`, where it
    // draws a point list, made at its first draw: its key needs the draw's GS registers. Drawn
    // otherwise it is the vertex stage the recipe gives (`shaders::without_mesh`), and every
    // vertex program of GTA VI is such a shader (449 of 449 learned ones, 2026-12-20): the
    // recipe is left out only where its pipeline would be compiled without knowing that one
    // was used, not where the record of uses names the pipeline (`pipelines_ahead`) nor where
    // only its translations are made (`translate_ahead`). Recipes learned from a mesh stage's
    // pipeline, before `learn_gfx` left them out, give a key no draw used.)
    let mesh = r.vs_seen.exact.is_none() && !live
        && !translations_only
        && crate::gpu::hal::caps().mesh_shader
        && ambiguous_mesh_recipe(r.state.topology_class, || code_of(r.vs).is_some_and(|c| rdna::decode_program(&c).is_ok_and(|i| rdna::translate::mesh::makes_primitives(&i))));
    let skipped = std::cell::Cell::new(false);
    let proven = graphics_witnessed(USED_GFX.lock().as_ref(), &r);
    // The same provenance rule as compute preparation: a recorded draw's exact stages AND
    // fixed state are required. This changes the guess classification, never the memory budget.
    let made = super::admission::preparing(!proven, || -> Result<Option<bool>, String> {
        if mesh {
            skipped.set(true);
            return Err("a point list's vertex program that makes primitives (maybe a mesh stage)".into());
        }
        let Some((vs_spec, ps_spec)) = gfx_specs(&r, vs_addr, ps_addr) else { skipped.set(true); return Err(format!("no stage spec (object of vs {vs_addr:#x}, ps {ps_addr:#x})")) };
        // (With a new translation store each is a translation and a write: paced by the writer.)
        if translations_only || live {
            super::trcache::wait_backlog(32);
        }
        let vs_tr = stored_stage(r.vs, &r.vs_seen, vs_addr, vs_spec)?;
        let ps_tr = match ps_spec {
            Some(s) => Some((stored_stage(r.ps, r.ps_seen.as_ref().ok_or("pixel spec without recorded stage")?, ps_addr, s)?, ps_addr)),
            None => None,
        };
        if super::compile::is_preparing_only() {
            super::shaders::keep_prepared_translation(&vs_tr);
            if let Some((tr, _)) = &ps_tr { super::shaders::keep_prepared_translation(tr); }
        }
        if translations_only {
            super::shaders::release_unused(vs_tr);
            if let Some((t, _)) = ps_tr {
                super::shaders::release_unused(t);
            }
            TR_AHEAD[1].fetch_add(1, Ordering::Relaxed);
            TR_AHEAD[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            return Ok(Some(false));
        }
        let alive = std::cell::Cell::new(false);
        let made = if live {
            // (Not wanted once its translations give its key, a rectangle list's: no failure.)
            let made = super::exec::gfx_live_ahead((&vs_tr, vs_addr), ps_tr.as_ref().map(|(t, a)| (&**t, *a)), &r.state, &alive);
            let k = match made {
                Some(true) => 4,
                Some(false) => 6,
                None if alive.get() => 8,
                None => 7,
            };
            LIVE[k].fetch_add(1, Ordering::Relaxed);
            if k == 4 {
                LIVE[5].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            if made.is_none() {
                alive.set(false);
            }
            skipped.set(made.is_none());
            made.or(Some(false))
        } else {
            super::exec::precompile_gfx_translations((&vs_tr, vs_addr), ps_tr.as_ref().map(|(t, a)| (&**t, *a)), &r.state, keep_ok, &alive)
        };
        if !alive.get() {
            super::shaders::release_unused(vs_tr);
            if let Some((t, _)) = ps_tr {
                super::shaders::release_unused(t);
            }
        } else {
            super::shaders::keep_live(&vs_tr);
            if let Some((t, _)) = &ps_tr {
                super::shaders::keep_live(t);
            }
        }
        if made == Some(true) && r.ps_seen.as_ref().is_some_and(|p| p.lod_measure) {
            GFX_DONE[4].fetch_add(1, Ordering::Relaxed);
        }
        Ok(made)
    });
    #[cfg(gpu_vulkan)]
    if super::pcache::checking_binaries() {
        return if matches!(made,Ok(Some(_)))&&!skipped.get(){Outcome::Hit}else{Outcome::Skipped};
    }
    let outcome = match &made {
        Ok(Some(true)) => Outcome::Built,
        Ok(Some(false)) if !translations_only && !skipped.get() => Outcome::Hit,
        Ok(_) => Outcome::Skipped,
        Err(_) if skipped.get() => Outcome::Skipped,
        Err(_) => Outcome::Failed,
    };
    if outcome == Outcome::Skipped { return outcome; }
    match made {
        Ok(Some(true)) => {
            GFX_DONE[0].fetch_add(1, Ordering::Relaxed);
            GFX_DONE[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Ok(Some(false)) => {
            GFX_DONE[2].fetch_add(1, Ordering::Relaxed);
        }
        Ok(None) | Err(_) => {
            if made.is_err() {
                mark_if_unfit(&r, vs_addr, ps_addr);
            }
            let n = GFX_DONE[3].fetch_add(1, Ordering::Relaxed);
            if n < 8 {
                crate::info!("gpu: precompile of graphics pipeline vs {:#x} ps {:#x} failed: {}", r.vs, r.ps, made.err().unwrap_or_else(|| "not made (skipped after a crash, or its creation failed)".into()));
            }
            // (Loudly, once, when more than half of at least 64 fail: none made ahead went
            // unnoticed for days, 2026-12-25.)
            let ok = GFX_DONE[0].load(Ordering::Relaxed) + GFX_DONE[2].load(Ordering::Relaxed);
            if n + 1 >= 64 && n + 1 > ok && !GFX_FAIL_WARNED.swap(true, Ordering::Relaxed) {
                crate::warn!("gpu: MOST LEARNED GRAPHICS PIPELINES FAIL TO BE MADE AHEAD: {} failed, {ok} made or present; their draws wait for them (reasons: the 'precompile of graphics pipeline' lines)", n + 1);
            }
        }
    }
    outcome
}

/// The player's learned work for the launcher's preparation (`compbench::precompile_all`):
/// every learned compute program whose code the store keeps, with its specs keyed as a session
/// makes them (`keyed_learned_specs`), and the learned graphics recipes whose stages' code it
/// keeps (indices for `prepare_gfx`, with their code words). After an update whose translations
/// differ the store's pipelines no longer serve, but its specs and recipes still name what the
/// player's sessions used: prepared again, a first session after the update finds them made.
/// Of each spec, whether it is proven (`keyed_specs`).
pub(crate) fn learned_work() -> (Vec<(u64, std::sync::Arc<Vec<u32>>, Vec<(Spec, bool)>)>, Vec<(usize, usize)>) {
    load();
    let codes = CODES.lock().clone().unwrap_or_default();
    let mut hashes:std::collections::HashSet<u64>=learned(|m|m.keys().copied().collect());
    hashes.extend(USED_SPECS.lock().as_ref().into_iter().flat_map(|m|m.keys().copied()));
    let compute = hashes
        .into_iter()
        .filter_map(|h| {
            let code = codes.get(&h)?.clone();
            let specs = keyed_specs(h, &code, 0);
            (!specs.is_empty()).then_some((h, code, specs))
        })
        .collect();
    let gfx = gfx_learned(|g| {
        g.recipes
            .iter()
            .enumerate()
            .filter_map(|(i, (_, r))| {
                let vs = stage_code_words(r.vs, &r.vs_seen, &codes)?;
                let ps = if r.ps == 0 { 0 } else { stage_code_words(r.ps, r.ps_seen.as_ref()?, &codes)? };
                Some((i, vs + ps))
            })
            .collect()
    });
    (compute, gfx)
}

/// A dispatch object like those the store's compute versions of program `h` ran with; None: it has none.
#[cfg(test)]
pub(super) fn object_like(h: u64) -> Option<(u32, [u32; 3], u32)> {
    recipes(h).first().map(|s| (s.rsrc2, s.local, 0))
}

#[cfg(test)]
pub(super) fn recipe_count() -> usize {
    gfx_learned(|g| g.recipes.len())
}

/// Learned graphics recipe `i`'s vertex and pixel code hashes (pixel 0: none).
pub(crate) fn recipe_codes(i: usize) -> (u64, u64) {
    gfx_learned(|g| g.recipes.get(i).map_or((0, 0), |(_, r)| (r.vs, r.ps)))
}

/// Makes learned graphics recipe `i`'s pipeline into the store (the preparation's; as a
/// session's start does, `run_gfx`): whether it was made or found.
pub(crate) fn prepare_gfx(i: usize) -> bool {
    prepare_gfx_outcome(i).ready()
}

/// Full work-list preparation builds missing pipelines even when startup enabled live-only loads.
pub(crate) fn prepare_gfx_outcome(i: usize) -> super::compbench::PreparationOutcome {
    run_gfx_result(i, false, true)
}

/// Graphics pipelines made from objects: [created, their ns, present
/// already, failed, of the created those of draws measuring LOD statistics
/// in rotation].
static GFX_DONE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Vertex (NGG) and pixel shader objects the title created.
static GFX_OBJECTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Recipes learned now, and rejected captures: missing fused source, Spec round-trip,
/// unknown plan mode. Count failures even with DS_PRECOMPILE=0 and in store-only starts.
static GFX_RECORDED: AtomicU64 = AtomicU64::new(0);
static GFX_NOT_RECORDED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn gfx_record_line() -> String {
    let [source, spec, mode] = GFX_NOT_RECORDED.each_ref().map(|n| n.load(Ordering::Relaxed));
    let [vertex, pixel] = GFX_OBJECTS.each_ref().map(|n| n.load(Ordering::Relaxed));
    format!("    graphics recipes: {vertex} vertex and {pixel} pixel objects created; {} recorded; not recorded: {source} missing fused source, {spec} stage Specs not round-tripping, {mode} unknown plan modes; recording {}; store-loaded draw pipelines are recorded while learning (already-live pipelines are not revisited)\n",
        GFX_RECORDED.load(Ordering::Relaxed), if learning() { "on" } else { "off" })
}

/// The recipe of the pipeline of these stages, with its vertex stage's fused source; else why
/// the lists cannot say it.
fn gfx_recipe(vs: (&super::shaders::Translated, u64), ps: Option<&super::shaders::Translated>, state: &super::exec::GfxState) -> Result<(GfxRecipe, Option<(super::shaders::FusedCode, u64)>), &'static str> {
    // (The hash of the code the stage was translated from, not of what its address holds by now: a
    // title may load another program there while the pipeline is made. The list then named a
    // vertex program as a pixel stage, which every later start made ahead.)
    let code = |t: &super::shaders::Translated| super::shaders::unsalted(t.program_hash);
    let (vs_hash, ps_hash) = (code(vs.0), ps.map_or(0, code));
    let source = super::shaders::fused_code(vs.1, vs_hash);
    if vs.0.spec.fused_back > rdna::translate::MERGED && source.is_none() { GFX_NOT_RECORDED[0].fetch_add(1, Ordering::Relaxed); return Err("its joined vertex program's parts are not known"); }
    let vs_seen = StageSeen::recorded(vs.0, vs_hash, source.map(|s| s.0)).ok_or("its vertex stage's settings do not come back from text")?;
    let ps_seen = match ps {
        Some(p) => Some(StageSeen::recorded(p, ps_hash, None).ok_or("its pixel stage's settings do not come back from text")?),
        None => None,
    };
    let r = GfxRecipe { vs: vs_hash, vs_seen, ps: ps_hash, ps_seen, state: *state };
    Ok((r, source))
}

/// A graphics pipeline was created on a draw's path (`exec::draw`): its
/// stages' specs and state are learned (once).
pub(crate) fn learn_gfx(vs: (&super::shaders::Translated, u64), ps: Option<(&super::shaders::Translated, u64)>, state: &super::exec::GfxState) {
    let Ok((r, source)) = gfx_recipe(vs, ps.map(|p| p.0), state) else { return };
    let (vs_hash, ps_hash) = (r.vs, r.ps);
    let new = gfx_learned(|g| {
        if g.set.contains(&r) {
            return false;
        }
        g.set.insert(r.clone());
        let rank = LINES.load(Ordering::Relaxed) as u32;
        add_recipe(g, rank, r.clone());
        // Made (or being made) now: not queued again this session.
        let i = g.recipes.len() - 1;
        g.queued.insert(i);
        true
    });
    if new {
        STATS[LEARNT].fetch_add(1, Ordering::Relaxed);
        store_line(&format_gfx(&r));
        GFX_RECORDED.fetch_add(1, Ordering::Relaxed);
    }
    // (A recipe learned before its programs' code was kept, GTA VI's 2,396 of them, keeps it
    // now: `translate_ahead` and `early` make only recipes whose code is there.)
    if let Some((source, back)) = source {
        keep_code(vs.1, source.front);
        keep_code(back, source.back);
    } else {
        keep_code(vs.1, vs_hash);
    }
    if let Some(p) = ps {
        keep_code(p.1, ps_hash);
    }
}

/// Queue observed programs and shared-list programs; unknown ones stay at first use.
fn rank_without_list(code_hash: u64) -> Option<u32> {
    match shared::loading::rank(code_hash).or_else(||learned(|m| m.get(&code_hash).map(|e| e.0))) {
        Some(r) => Some(r),
        None if super::tune::precompile() >= 3 => Some(u32::MAX),
        None => None,
    }
}

fn rank(code_hash: u64) -> Option<u32> {
    if !shared::loading::has_list(){return rank_without_list(code_hash);}
    shared::loading::rank(code_hash).or_else(|| used_compute(code_hash).then(||
        learned(|m|m.get(&code_hash).map_or(u32::MAX,|e|e.0))))
}
fn in_module(addr:u64)->bool {crate::loader::module_at(addr).is_some()}

/// Makes only the full versions witnessed by a use or by the shared recipe list.
fn run_without_list(addr: u64) {
    let Some(c) = current_created(addr) else { return };
    let Ok((_,insts,code_hash)) = super::shaders::program_copy(addr) else {
        DONE[4].fetch_add(1, Ordering::Relaxed);
        return;
    };
    if c.registration!=guest_gpu::shader_metadata::shader_registration(addr){return;}
    if graphics_program(addr,&insts){classify(addr);return;}
    let seen = recipes(code_hash);
    // (The list's first: the first seeding of a program counts, and there it holds the formats of
    // both; and a program the list knows to wait for data loses its own older versions.)
    let shared: Vec<Spec> = if shared::loading::active() {
        let own: Vec<&[ResSpec]> = seen.iter().map(|s| s.resources.as_slice()).collect();
        super::shaders::program_code(addr)
            .map_or_else(|_| Vec::new(), |(words, _)| shared::loading::compute(code_hash, &words, addr, c.modifier, &own))
    } else {
        Vec::new()
    };
    let seen = if recorded(code_hash) { used_first_without_list(code_hash, seen) } else { Vec::new() };
    super::shaders::seed_formats(code_hash, &seen.iter().map(|(s, _)| s.resources.as_slice()).collect::<Vec<_>>());
    let module_guess = seen.is_empty() && in_module(addr);
    // (A module guess's first variant, the one its dispatches use: kept alive, so that a
    // dispatch or a scan's compile meeting it in flight waits for it instead of compiling it
    // again; 2026-11-19: made through the store and let go, the face encoder was compiled
    // twice at once and its dispatch still waited 2.3 s.)
    let mut keep_alive: Option<Spec> = None;
    // Each with whether it is proven, as in `keyed_specs`.
    let mut specs: Vec<(Spec, bool)> = Vec::new();
    let shared_known = !shared.is_empty();
    for (mut s, proven) in seen {
        // (Keyed as a preparation keys them now.)
        let user_sgprs = ((s.rsrc2 >> 1) & 0x1F).min(16) as u16;
        if let Ok((insts, plan, _)) = super::shaders::stage_plan(addr, user_sgprs, 0) {
            super::shaders::traces(code_hash, &insts);
            s.key_resources(code_hash, &insts, &plan);
            if !fits(code_hash, &insts, &plan, &s) {
                continue;
            }
        }
        let spec = s.spec(addr, code_hash);
        for spec in super::shaders::variants_ahead(spec) {
            if !specs.iter().any(|(s, _)| *s == spec) {
                specs.push((spec, proven));
            }
        }
    }
    // (The list's added to the player's own, as in `keyed_specs`.)
    for spec in shared {
        match specs.iter_mut().find(|(s, _)| *s == spec) {
            Some(s) => s.1 = true,
            None => specs.push((spec, true)),
        }
    }
    // The guess's dispatch variants, the LOD-rotated one first, as for learned specs (the guess
    // alone was the measuring variant: the face encoder cs 0x8026f4100 waited 2.8 s at a new
    // player's first load for its plain one, compiled by a scan 280 ms before its dispatch,
    // its object made 6.9 s before; 2026-11-19).
    if !shared_known && !GUESSES_ELSEWHERE.load(Ordering::Relaxed) && (super::tune::precompile() >= 3 || module_guess) {
        let user_sgprs = ((c.rsrc2 >> 1) & 0x1F).min(16) as u16;
        if let Ok((insts, plan, _)) = super::shaders::stage_plan(addr, user_sgprs, 0) {
            let builds = super::shaders::object_builds(addr, &insts, &plan, code_hash, c.rsrc2, c.local, c.modifier);
            // (A module's guess with a multisampled image is left out: its translation declares
            // multisampled storage images, which spirv-val refuses without the
            // StorageImageMultisample capability (8 such modules under the validation layer,
            // 2026-11-19); no dispatch of such a program was seen.)
            let ms = builds.iter().flat_map(|g| &g.resources).any(|r| matches!(r, ResSpec::Image { dim: rdna::translate::ImageDim::D2Msaa | rdna::translate::ImageDim::D2MsaaArray, .. }));
            // (A module's guess: its first variant only, the one its first dispatches use; both
            // cost 15 compiles and 44 s of these threads at a first session's start, 2026-11-19.)
            let variants = if module_guess && super::tune::precompile() < 3 {
                if ms {
                    Vec::new()
                } else {
                    builds.into_iter().flat_map(super::shaders::variants_ahead).take(1).collect()
                }
            } else {
                builds.into_iter().flat_map(super::shaders::variants_ahead).take(1).collect()
            };
            if module_guess && !variants.is_empty() {
                MODULE_GUESSES.fetch_add(1, Ordering::Relaxed);
                keep_alive = variants.first().cloned();
            }
            for g in variants {
                if !specs.iter().any(|(s, _)| *s == g) {
                    specs.push((g, false));
                }
            }
        }
    }
    if specs.is_empty() {
        DONE[3].fetch_add(1, Ordering::Relaxed);
        return;
    }
    for (spec, proven) in specs {
        let t = std::time::Instant::now();
        // (Alive only while the store lacks it: later sessions find it there, and most of these
        // programs never run.)
        let alive = keep_alive.as_ref() == Some(&spec);
        let translation_key=super::shaders::key_for_spec(code_hash,&spec);
        let id=shared::reconcile::compute_id(translation_key);
        let compile=||super::shaders::translate_for_spec(addr,spec).and_then(|tr|{
            let key=tr.key;
            let result=if alive && !super::exec::compute_pipe_stored(&tr) {super::exec::precompile_translation(&tr,addr)}else{super::exec::precompile_or_warm_release(tr,addr,true)}.ok_or_else(||"pipeline creation failed".to_string());
            if result.is_ok(){super::before_play::note_prepared(id,('c',key));}
            result
        });
        let r=super::admission::preparing(!proven,||shared::guard::build(translation_key,compile));
        match r {
            Ok(true) => {
                DONE[0].fetch_add(1, Ordering::Relaxed);
                DONE[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            Ok(false) => {
                DONE[2].fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => {
                if DONE[4].fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::info!("gpu: precompile of cs {addr:#x} failed: {e}");
                }
            }
        }
    }
}

fn run(addr: u64) {
    if !shared::loading::has_list(){return run_without_list(addr);}
    let Some(c) = current_created(addr) else { return };
    let Ok((code,insts,code_hash)) = super::shaders::program_copy(addr) else {
        DONE[4].fetch_add(1, Ordering::Relaxed);
        return;
    };
    if c.registration!=guest_gpu::shader_metadata::shader_registration(addr){return;}
    if graphics_program(addr,&insts){classify(addr);return;}
    let specs=keyed_specs(code_hash,&code,c.modifier);
    if specs.is_empty() {
        DONE[3].fetch_add(1, Ordering::Relaxed);
        return;
    }
    for (spec, proven) in specs {
        let t = std::time::Instant::now();
        let translation_key=super::shaders::key_for_spec(code_hash,&spec);
        let id=shared::reconcile::compute_id(translation_key);
        let compile=||super::shaders::translate_for_spec(addr,spec).and_then(|tr|{
            let key=tr.key;
            let result=super::exec::precompile_or_warm_release(tr,addr,true).ok_or_else(||"pipeline creation failed".to_string());
            if result.is_ok(){super::before_play::note_prepared(id,('c',key));}
            result
        });
        let r=super::admission::preparing(!proven,||shared::guard::build(translation_key,compile));
        match r {
            Ok(true) => {
                DONE[0].fetch_add(1, Ordering::Relaxed);
                DONE[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            Ok(false) => {
                DONE[2].fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => {
                if DONE[4].fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::info!("gpu: precompile of cs {addr:#x} failed: {e}");
                }
            }
        }
    }
}

/// The recipes of program `h` that everything building ahead starts from, the pause before play and
/// the background preparation alike: those recorded, without lines another one says more than, then
/// the simpler forms they imply (`Seen::simpler`).
fn recipes(h: u64) -> Vec<Seen> {
    with_simpler(learned(|m| m.get(&h).map(|e| e.1.clone())).unwrap_or_default())
}

fn with_simpler(seen: Vec<Seen>) -> Vec<Seen> {
    let mut out: Vec<Seen> = seen.iter().filter(|s| !seen.iter().any(|t| s.told_by(t))).cloned().collect();
    for s in out.clone().iter().flat_map(Seen::simpler) {
        if !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

/// The versions dispatches ran by code hash, where a session recorded any, and whether in the form
/// that waits for data (`used::told`).
static USED: Mutex<Option<HashMap<u64, (bool, Vec<Seen>)>>> = Mutex::new(None);

/// Whether only versions with a record of use hold the title (`DS_BEFORE_PLAY_USED=0`: every recorded one).
fn by_use() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_BEFORE_PLAY_USED").ok().as_deref() != Some("0"))
}

/// What to make ahead of the versions `seen` of the program `h`, and whether they are proven: of a
/// program whose uses were recorded those alone. The store holds every version made, also those a scan
/// ahead read from descriptors no dispatch had any more: 1,693 of 7,011 in GTA VI's (2026-12-30), for
/// which the next start waited 247 s. A program without a record of use is left to first use.
fn worth_a_pause(h: u64, seen: Vec<Seen>) -> (Vec<Seen>, bool) {
    if !by_use() {
        return (seen, true);
    }
    used_or(USED.lock().as_ref().and_then(|m| m.get(&h)), super::shaders::gpu_loads(h) == rdna::analysis::GpuLoads::Data, seen)
}

/// The versions of program `h` witnessed by a use. Stored but unused siblings are left to first use.
fn used_first_without_list(h: u64, seen: Vec<Seen>) -> Vec<(Seen, bool)> {
    let (used, proven) = worth_without_list(h, seen.clone());
    if !proven {
        return seen.into_iter().map(|s| (s, false)).collect();
    }
    let rest: Vec<Seen> = seen.into_iter().filter(|s| !used.contains(s)).collect();
    used.into_iter().map(|s| (s, true)).chain(rest.into_iter().map(|s| (s, false))).collect()
}

fn worth_without_list(h: u64, seen: Vec<Seen>) -> (Vec<Seen>, bool) {
    if !by_use() {
        return (seen, true);
    }
    used_or_without_list(USED.lock().as_ref().and_then(|m| m.get(&h)), super::shaders::gpu_loads(h) == rdna::analysis::GpuLoads::Data, seen)
}

fn used_or_without_list(used: Option<&(bool, Vec<Seen>)>, waits: bool, seen: Vec<Seen>) -> (Vec<Seen>, bool) {
    match used {
        Some((form, used)) if *form == waits => (used.clone(), true),
        _ => (seen, false),
    }
}

fn used_first(h: u64, seen: Vec<Seen>) -> Vec<(Seen, bool)> {
    let (used, proven) = worth_a_pause(h, seen);
    if !proven {return Vec::new();}
    used.into_iter().map(|s| (s, true)).collect()
}

/// The versions `used`, as they ran and no others (a batched one says nothing of an unbatched one:
/// that has a line of its own if it ran), if they are of the form the program runs in now: proven;
/// else none: a made-once version is not evidence that a dispatch uses it.
fn used_or(used: Option<&(bool, Vec<Seen>)>, waits: bool, _seen: Vec<Seen>) -> (Vec<Seen>, bool) {
    match used {
        Some((form, used)) if *form == waits => (used.clone(), true),
        _ => (Vec::new(), false),
    }
}

/// Observed full compute versions and shared-list versions, keyed for this device.
/// `modifier` is used only to adapt a portable list row whose group form is unknown.
pub(crate) fn keyed_learned_specs(h: u64, code: &[u32], modifier: u32) -> Vec<Spec> {
    keyed_specs(h, code, modifier).into_iter().map(|(s, _)| s).collect()
}

/// `keyed_learned_specs`, each with whether it is proven: the title's list names it, or a dispatch is
/// on record as having run it.
pub(crate) fn keyed_specs(h: u64, code: &[u32], modifier: u32) -> Vec<(Spec, bool)> {
    load();
    if !shared::loading::has_list() && !used_compute(h){return keyed_without_list(h,code,modifier);}
    load();
    let Ok(insts)=super::shaders::decode_named(code,h) else {return Vec::new()};
    super::shaders::note_program(code,&insts,h);
    let observed=USED_SPECS.lock().as_ref().and_then(|m|m.get(&h).cloned());
    let own_resources=observed.as_ref().into_iter().flat_map(|(_,specs)|specs.iter().map(|s|s.resources.as_slice())).collect::<Vec<_>>();
    let shared=shared::loading::compute(h,code,0,modifier,&own_resources);
    // Supplying the shared row can discover a waiting program and retire its
    // plain records. Select the player's form after that transition, as at use.
    let waits=super::shaders::gpu_loads(h)==rdna::analysis::GpuLoads::Data;
    let own=observed.filter(|(mode,_)|*mode==waits).map_or_else(Vec::new,|(_,s)|s);
    super::shaders::seed_formats(h,&own.iter().map(|s|s.resources.as_slice()).collect::<Vec<_>>());
    let mut done=Vec::new();
    for mut spec in own {
        super::shaders::apply_modes(&mut spec,h);
        if !done.iter().any(|(s,_)|*s==spec) {done.push((spec,true));}
    }
    for spec in shared {
        if !done.iter().any(|(s,_)|*s==spec) {done.push((spec,true));}
    }
    done
}

fn keyed_without_list(h: u64, code: &[u32], modifier: u32) -> Vec<(Spec, bool)> {
    let seen = recipes(h);
    let Ok(insts) = super::shaders::decode_named(code, h) else { return Vec::new() };
    super::shaders::note_program(code, &insts, h);
    let mut plans: Vec<(u16, std::sync::Arc<rdna::analysis::Plan>)> = Vec::new();
    // (The list's versions are added to the player's own, which come first: a program met once has
    // most of its versions still to come. Taken here, so that all formats are seeded before any key.)
    let shared = shared::loading::compute(h, code, 0, modifier, &seen.iter().map(|s| s.resources.as_slice()).collect::<Vec<_>>());
    // (Forgotten there: the list knows that the program waits for data, `forget_plain`.)
    let (seen, proven) = if recorded(h) { worth_without_list(h, seen) } else { (Vec::new(), false) };
    // (The first seeding of a program counts: with the list's, there, where it has any.)
    super::shaders::seed_formats(h, &seen.iter().map(|s| s.resources.as_slice()).collect::<Vec<_>>());
    let mut done: Vec<(Spec, bool)> = Vec::new();
    for mut s in seen {
        let user_sgprs = ((s.rsrc2 >> 1) & 0x1F).min(16) as u16;
        let k = match plans.iter().position(|(u, _)| *u == user_sgprs) {
            Some(k) => k,
            None => {
                plans.push((user_sgprs, crate::gpu::shaders::kept_plan(&insts, h, user_sgprs, 0)));
                plans.len() - 1
            }
        };
        s.key_resources(h, &insts, &plans[k].1);
        let specs = vec![s.spec(0, h)];
        // (A line that says how its groups were dispatched stands for that build alone.)
        let specs = if s.partial.is_none() { super::shaders::with_partial(specs, modifier) } else { specs };
        for spec in specs.into_iter().flat_map(super::shaders::variants_ahead) {
            if !done.iter().any(|(s, _)| *s == spec) {
                done.push((spec, proven));
            }
        }
    }
    for spec in shared {
        match done.iter_mut().find(|(s, _)| *s == spec) {
            Some(d) => d.1 = true,
            None => done.push((spec, true)),
        }
    }
    done
}

/// `shaders::learned_fits`, said in the log when it does not.
fn fits(code_hash: u64, insts: &[rdna::Inst], plan: &rdna::analysis::Plan, s: &Seen) -> bool {
    let ok = super::shaders::learned_fits(insts, plan, &s.resources);
    if !ok {
        crate::info!("gpu: a learned spec of program {code_hash:#018x} names images its instructions cannot address: left out ({:?})", s.resources);
    }
    ok
}

/// Makes the learned compute pipelines of a program from its kept code.
fn run_code_without_list(h: u64) {
    let Some(code) = code_of(h) else { return };
    let seen = recipes(h);
    let insts = super::shaders::decode_named(&code, h).ok();
    if let Some(i) = &insts {
        super::shaders::note_program(&code, i, h);
    }
    let mut plans: Vec<(u16, rdna::analysis::Plan)> = Vec::new();
    super::shaders::seed_formats(h, &seen.iter().map(|s| s.resources.as_slice()).collect::<Vec<_>>());
    let mut done: Vec<Spec> = Vec::new();
    for (n, mut s) in seen.into_iter().enumerate() {
        let t = std::time::Instant::now();
        // (Keyed as a preparation keys them now, a plan per user SGPR count;
        // equal ones made once.)
        if let Some(insts) = &insts {
            let user_sgprs = ((s.rsrc2 >> 1) & 0x1F).min(16) as u16;
            let k = match plans.iter().position(|(u, _)| *u == user_sgprs) {
                Some(k) => k,
                None => {
                    plans.push((user_sgprs, rdna::analysis::analyze_opts(insts, user_sgprs, 0, crate::gpu::shaders::gpu_loads(h), crate::gpu::shaders::gpu_lengths())));
                    plans.len() - 1
                }
            };
            s.key_resources(h, insts, &plans[k].1);
            if !fits(h, insts, &plans[k].1, &s) {
                continue;
            }
        }
        let spec = s.spec(0, h);
        for spec in super::shaders::variants_ahead(spec) {
            if done.contains(&spec) {
                continue;
            }
            done.push(spec.clone());
            // (Under the validation layer its messages name the program and
            // its learned spec: `DS_CB_HASHES` / `DS_CB_SPEC` of the compile
            // bench.)
            #[cfg(gpu_vulkan)]
            let _g = super::vk::creating(|| format!("cs {h:#018x} learned spec {n}"));
            #[cfg(gpu_metal)]
            let _ = n;
            if TR_ONLY.load(Ordering::Relaxed) {
                super::trcache::wait_backlog(32);
                let key=super::shaders::key_for_spec(h,&spec);
                if let Ok(tr) = shared::guard::build(key,||super::shaders::translate_code_for_spec(&code, h, spec)) {
                    super::shaders::release_unused(tr);
                    TR_AHEAD[0].fetch_add(1, Ordering::Relaxed);
                    TR_AHEAD[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                continue;
            }
            let key=super::shaders::key_for_spec(h,&spec);
            let r = shared::guard::build(key,||super::shaders::translate_code_for_spec(&code, h, spec).and_then(|tr| super::exec::precompile_or_warm_release(tr, 0, super::shaders::farkept::alone(&code)).ok_or_else(|| "pipeline creation failed".to_string())));
            match r {
                Ok(true) => {
                    DONE[0].fetch_add(1, Ordering::Relaxed);
                    DONE[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                Ok(false) => {
                    DONE[2].fetch_add(1, Ordering::Relaxed);
                }
                Err(e) => {
                    if DONE[4].fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::info!("gpu: precompile of cs {h:#018x} from its kept code failed: {e}");
                    }
                }
            }
        }
    }
}

fn run_code(h: u64) {
    if !shared::loading::has_list(){return run_code_without_list(h);}
    let Some(code) = code_of(h) else { return };
    for (n,(spec,proven)) in keyed_specs(h,&code,0).into_iter().enumerate() {
        if !proven {continue;}
        let t=std::time::Instant::now();
        // (Under the validation layer its messages name the program and
        // its learned spec: `DS_CB_HASHES` / `DS_CB_SPEC` of the compile
        // bench.)
        #[cfg(gpu_vulkan)]
        let _g = super::vk::creating(|| format!("cs {h:#018x} learned spec {n}"));
        #[cfg(gpu_metal)]
        let _ = n;
        if TR_ONLY.load(Ordering::Relaxed) {
            super::trcache::wait_backlog(32);
            let key=super::shaders::key_for_spec(h,&spec);
            if let Ok(tr) = shared::guard::build(key,||super::shaders::translate_code_for_spec(&code, h, spec)) {
                super::shaders::release_unused(tr);
                TR_AHEAD[0].fetch_add(1, Ordering::Relaxed);
                TR_AHEAD[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            continue;
        }
        let key=super::shaders::key_for_spec(h,&spec);
        let r = shared::guard::build(key,||super::shaders::translate_code_for_spec(&code, h, spec).and_then(|tr| super::exec::precompile_or_warm_release(tr, 0, super::shaders::farkept::alone(&code)).ok_or_else(|| "pipeline creation failed".to_string())));
        match r {
            Ok(true) => {
                DONE[0].fetch_add(1, Ordering::Relaxed);
                DONE[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            Ok(false) => {
                DONE[2].fetch_add(1, Ordering::Relaxed);
            }
            Err(e) => {
                if DONE[4].fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::info!("gpu: precompile of cs {h:#018x} from its kept code failed: {e}");
                }
            }
        }
    }
}

/// Compute objects in a loaded module's image whose guess was made (`run`, `in_module`).
static MODULE_GUESSES: AtomicU64 = AtomicU64::new(0);

/// Format-accessed buffers of first translations by (V# format, dst_sel).
static FORMATS: Mutex<Option<HashMap<(u8, u16), u64>>> = Mutex::new(None);

/// A compute program's translation is missing (`shaders::prepare`, before
/// translating with `actual`, the code base left out): its spec is learned,
/// and the first time per program it is compared with the guess from its
/// shader object.
pub fn first_translation(addr: u64, insts: &[rdna::Inst], plan: &rdna::analysis::Plan, code_hash: u64, actual: &Spec) {
    // (Its plan is another one at a session's start.)
    if super::shaders::data_waiter(code_hash) {
        return;
    }
    // A program whose specs were learned: why its translation was not made
    // ahead (the same key spec from a learned one, or none).
    if let Some(seen) = learned(|m| m.get(&code_hash).map(|e| e.1.clone())) {
        MISSES[0].fetch_add(1, Ordering::Relaxed);
        let mut key = actual.clone();
        key.code_base = 0;
        let made: Vec<Spec> = seen.into_iter().flat_map(|s| super::shaders::dispatch_variants(s.spec(0, code_hash))).collect();
        if made.iter().any(|m| *m == key) {
            MISSES[1].fetch_add(1, Ordering::Relaxed);
        } else {
            let n = MISSES[2].fetch_add(1, Ordering::Relaxed);
            if n < 12 {
                let best = made.iter().map(|m| spec_diff(m, &key)).min_by_key(|d| d.len()).unwrap_or_default();
                crate::info!("gpu: cs {addr:#x} (code hash {code_hash:#018x}) translated at its dispatch: none of its {} learned specs gives its key spec (closest differs in: {best})", made.len());
            }
        }
    }
    LEARN_ADDR.with(|c| c.set(Some(addr)));
    learn(code_hash, actual);
    LEARN_ADDR.with(|c| c.set(None));
    if !COMPARED.lock().get_or_insert_with(Default::default).insert(addr) {
        STATS[LATER].fetch_add(1, Ordering::Relaxed);
        return;
    }
    STATS[FIRSTS].fetch_add(1, Ordering::Relaxed);
    let Some(c) = current_created(addr) else { return };
    STATS[WITH_OBJECT].fetch_add(1, Ordering::Relaxed);
    let k = if c.modifier & (1 << 15) != 0 { 0 } else { 2 } + if actual.wave64 { 0 } else { 1 };
    MODIFIER[k].fetch_add(1, Ordering::Relaxed);
    BY_THREADS[if c.modifier & (1 << 5) != 0 { 0 } else { 2 } + if actual.partial { 0 } else { 1 }].fetch_add(1, Ordering::Relaxed);
    let builds = super::shaders::object_builds(addr, insts, plan, code_hash, c.rsrc2, c.local, c.modifier);
    // (As its dispatch would find it: the variant with or without LOD statistics, and formatted
    // buffers read by their V#s, `shaders::fmt_run_time`. Compared as they are, 27 of 1,058 of GTA
    // VI's guesses counted as equal, for differences the dispatch does not make; 2026-12-29.)
    let actual = &super::shaders::run_time_key(actual, insts, plan);
    // (The build that is equal, else the one with the fewest differences.)
    let Some(guess) = builds
        .into_iter()
        .map(|g| super::shaders::dispatch_variants(g.clone()).into_iter().find(|v| v.lod_stats == actual.lod_stats).unwrap_or(g))
        .min_by_key(|g| if g == actual { 0 } else { 1 + g.resources.iter().zip(&actual.resources).filter(|(a, b)| a != b).count() })
    else {
        return;
    };
    super::shaders::note_cubes(insts, plan, actual);
    if super::exec::compile_trace_on() {
        crate::info!("compile trace: cs {addr:#x} first translated, code {code_hash:#018x}, {} instructions, guess {}", insts.len(), if guess == *actual { "equal" } else { "different" });
    }
    if guess == *actual {
        STATS[EQUAL].fetch_add(1, Ordering::Relaxed);
        return;
    }
    for (g, a) in guess.resources.iter().zip(actual.resources.iter()) {
        if let (ResSpec::Buffer { format: 0, dst_sel: 0xFAC }, ResSpec::Buffer { format, dst_sel }) = (g, a) {
            *FORMATS.lock().get_or_insert_with(HashMap::new).entry((*format, *dst_sel)).or_insert(0) += 1;
        }
    }
    let why = differs(&guess, actual);
    if why == usize::MAX {
        STATS[UNKNOWN_FORMAT].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let n = STATS[DIFF + why].fetch_add(1, Ordering::Relaxed);
    // (`DS_GUESS_TRACE=1`, diagnosis: every program's first translation against the guess its
    // preparation made, field by field, with its code hash.)
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *TRACE.get_or_init(|| std::env::var("DS_GUESS_TRACE").ok().as_deref() == Some("1")) {
        crate::info!("guess trace: cs {addr:#x} code {code_hash:#018x} first differs in {}; fields: {}", DIFF_NAMES[why], super::exec::spec_diff(&guess, actual));
    } else if n < 2 {
        crate::info!("gpu: precompile guess for cs {addr:#x} differs in {}: guess resources {:?}; actual {:?}", DIFF_NAMES[why], guess.resources, actual.resources);
    }
}

/// Whether a thread-group size can be a dispatch's (1 to 1,024 threads, the hardware's and
/// Vulkan's common limit). The store never takes another: it is made again at every start
/// (2026-11-15: specs with 512x8 and 0x1x1 threads, learned from the scouts' recording with
/// stale registers, were precompiled at each start; the validation layer reported one, and the
/// driver crashed with a division by zero once).
fn local_ok(l: [u32; 3]) -> bool {
    let n = l[0] as u64 * l[1] as u64 * l[2] as u64;
    n > 0 && n <= 1024
}

/// Records the spec a dispatch of the program `code_hash` used (once per
/// distinct spec; appended to the store).
fn learn(code_hash: u64, spec: &Spec) {
    if !local_ok(spec.cs_local_size) {
        return;
    }
    let s = Seen { rsrc2: spec.cs_rsrc2, local: spec.cs_local_size, wave64: spec.wave64, resources: spec.resources.clone(), batched: spec.batched, learn: spec.learn, partial: Some(spec.partial) };
    let new = learned(|m| {
        let rank = LINES.load(Ordering::Relaxed) as u32;
        let v = &mut m.entry(code_hash).or_insert_with(|| (rank, Vec::new())).1;
        if v.contains(&s) {
            false
        } else {
            v.push(s.clone());
            true
        }
    });
    if new {
        STATS[LEARNT].fetch_add(1, Ordering::Relaxed);
        store_line(&format_line(code_hash, &s));
    }
    // (Also where the spec was known: 20 of 1,195 compute programs of a GTA VI store of 2027-01-01
    // had their specs without their code, which then no start could prepare. Those with far
    // functions, learned before their code could be kept, `shaders::farkept`.)
    if let Some(a) = LEARN_ADDR.with(|c| c.get()) {
        keep_code(a, code_hash);
    }
}

/// As in a store that knows a program's specs but not its code.
#[cfg(test)]
pub(crate) fn forget_code(h: u64) -> bool {
    if let Some(m) = STORED_CODES.lock().as_mut() {
        m.remove(&h);
    }
    CODES.lock().as_mut().is_some_and(|m| m.remove(&h).is_some())
}

#[cfg(test)]
pub(crate) fn has_code(h: u64) -> bool {
    CODES.lock().as_ref().is_some_and(|m| m.contains_key(&h))
}

thread_local! {
    /// The program being learned (`first_translation`): its code is kept.
    static LEARN_ADDR: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

const DIMS: [ImageDim; 10] = [ImageDim::D1, ImageDim::D2, ImageDim::D3, ImageDim::Cube, ImageDim::D1Array, ImageDim::D2Array, ImageDim::D2Msaa, ImageDim::D2MsaaArray, ImageDim::CubeArray, ImageDim::D3OrD2];
const CLASSES: [NumClass; 3] = [NumClass::Float, NumClass::Sint, NumClass::Uint];

/// The shapes empty texture slots keep (`shaders::null_shape`), kept across runs next to the
/// learned specs: which texture a slot meets first differs from run to run, and another choice is
/// another key for every program with that slot empty, whose stored pipelines then do not fit.
fn shapes_path() -> Option<std::path::PathBuf> {
    STORE.get().map(|p| p.with_extension("shapes"))
}

/// One such choice: `<plan key> <resource> <dimension> <class>`.
fn shape_line(key: u64, r: usize, (dim, class): (ImageDim, NumClass)) -> String {
    let d = DIMS.iter().position(|d| *d == dim).unwrap_or(1);
    let c = CLASSES.iter().position(|c| *c == class).unwrap_or(0);
    format!("{key:016x} {r} {d} {c}\n")
}

fn parse_shape(line: &str) -> Option<((u64, usize), (ImageDim, NumClass))> {
    let w: Vec<&str> = line.split(' ').collect();
    let [key, r, d, c] = w[..] else { return None };
    // (A line cut short by a power loss names another program.)
    if key.len() != 16 {
        return None;
    }
    Some(((u64::from_str_radix(key, 16).ok()?, r.parse().ok()?), (*DIMS.get(d.parse::<usize>().ok()?)?, *CLASSES.get(c.parse::<usize>().ok()?)?)))
}

/// The kept choices, the first of each slot.
pub(crate) fn stored_shapes() -> HashMap<(u64, usize), (ImageDim, NumClass)> {
    let mut m = HashMap::new();
    let Some(text) = shapes_path().and_then(|p| std::fs::read(p).ok()) else { return m };
    for (k, s) in String::from_utf8_lossy(&text).lines().filter_map(parse_shape) {
        m.entry(k).or_insert(s);
    }
    m
}

pub(crate) fn keep_shape(key: u64, r: usize, shape: (ImageDim, NumClass)) {
    let Some(p) = shapes_path() else { return };
    let line = shape_line(key, r, shape);
    super::aside::later(move || {
        let _ = std::fs::OpenOptions::new().create(true).append(true).open(p).and_then(|mut f| f.write_all(line.as_bytes()));
    });
}

/// The background rebuild of the pairs a plan with grown hole bits is a stage of (`tune
/// hole_rebuild`, workers 0-2). A start notes a buffer's hole when a draw first meets it, so a
/// program's bits grow while the session runs, and the pairs it was a stage of before that keep
/// the masks they were made with. The next start prepares every plan with all the bits from its
/// first draw on (`holes::stored`), so those pairs were translations no start had made: NBA's
/// second Windows start with the hole store (2026-12-26, start B) stood still for 28 and 73 s at
/// the menu, 528 binaries not there, a vertex program's dozen pixel programs compiled one after
/// another on the drawing thread. So when `holes::keep` adds a bit, every learned graphics recipe
/// and exact compute spec of that program is made again here with the masks the next start will
/// take (`holes::with_kept`), the longest compiles first (`ctimes`), and stored, so that the next
/// start finds them stored. Background only: at most two threads at the lowest priority, paused
/// while a drawn frame waits for a compile or the free memory is under 4 GiB, holding no lock a
/// drawing thread takes during a translation or a compile; their compiles count apart from the
/// shader progress box's (`pcache::quiet_thread`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Rebuild {
    Gfx(usize),
    Cs(u64),
}

/// Waiting rebuilds, the longest compiles first: (known ms, -sequence, job); those queued.
#[derive(Default)]
struct RebuildQueue {
    heap: std::collections::BinaryHeap<(u32, std::cmp::Reverse<u64>, RebuildOrd)>,
    queued: std::collections::HashSet<Rebuild>,
    seq: u64,
}

/// `Rebuild` in the heap (its order only breaks no ties: the sequence before it does).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct RebuildOrd(Rebuild);
impl Ord for RebuildOrd {
    fn cmp(&self, _: &Self) -> std::cmp::Ordering {
        std::cmp::Ordering::Equal
    }
}
impl PartialOrd for RebuildOrd {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl RebuildQueue {
    /// Queues `jobs` (with their known compile ms) not waiting already.
    fn push(&mut self, jobs: impl IntoIterator<Item = (Rebuild, u32)>) -> usize {
        let mut n = 0;
        for (j, ms) in jobs {
            if self.queued.insert(j) {
                self.seq += 1;
                self.heap.push((ms, std::cmp::Reverse(self.seq), RebuildOrd(j)));
                n += 1;
            }
        }
        n
    }

    /// The next job: no longer waiting, so a growth meanwhile queues it again.
    fn pop(&mut self) -> Option<Rebuild> {
        let (_, _, RebuildOrd(j)) = self.heap.pop()?;
        self.queued.remove(&j);
        Some(j)
    }
}

static REBUILD: Mutex<Option<RebuildQueue>> = Mutex::new(None);
static REBUILD_CV: Condvar = Condvar::new();
/// [jobs queued, pipelines made from source, there already (stored or made), failed or left
/// out, ns of the made ones, pauses].
static REBUILT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The rebuilds a grown program's code hashes ask for: its learned recipes (`by_hash`) and
/// exact compute specs (`cs`: the codes with one), each with its known compile ms.
fn rebuild_jobs(codes: &[u64], by_hash: &HashMap<u64, Vec<usize>>, recipe_ms: impl Fn(usize) -> u32, cs: &std::collections::HashSet<u64>, cs_ms: impl Fn(u64) -> u32) -> Vec<(Rebuild, u32)> {
    let mut v = Vec::new();
    for &c in codes {
        for &i in by_hash.get(&c).into_iter().flatten() {
            v.push((Rebuild::Gfx(i), recipe_ms(i)));
        }
        if cs.contains(&c) {
            v.push((Rebuild::Cs(c), cs_ms(c)));
        }
    }
    v
}

/// Starts the rebuild's threads once (`holes::open_store`): one taking the grown programs each
/// second, two workers.
pub fn hole_rebuild_start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("hole-rebuild".into()).spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let codes = super::holes::take_grown();
            if codes.is_empty() {
                continue;
            }
            // (Each lock alone, none held while the other is taken.)
            let (by_hash, vs_ps) = gfx_learned(|g| (g.by_hash.clone(), g.recipes.iter().map(|(_, r)| (r.vs, r.ps)).collect::<Vec<_>>()));
            let cs: std::collections::HashSet<u64> = EXACT.lock().as_ref().map(|m| m.keys().map(|k| k.0).collect()).unwrap_or_default();
            let jobs = rebuild_jobs(&codes, &by_hash, |i| vs_ps.get(i).map_or(0, |&(v, p)| super::ctimes::gfx_ms(v, p)), &cs, super::ctimes::compute_ms);
            let n = REBUILD.lock().get_or_insert_with(Default::default).push(jobs);
            if n > 0 {
                REBUILT[0].fetch_add(n as u64, Ordering::Relaxed);
                REBUILD_CV.notify_all();
            }
        });
        for k in 0..2 {
            let _ = crate::thread::spawn_host(
                &format!("gpu-hole-rebuild{k}"),
                8 << 20,
                Box::new(move || {
                    crate::log::set_thread_name(&format!("gpu-hole-rebuild{k}"));
                    super::pcache::quiet_thread();
                    lower();
                    rebuild_worker(k);
                }),
            );
        }
    });
}

/// Free memory in bytes (None: unknown).
fn free_memory() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then(|| m.ullAvailPhys.min(m.ullAvailPageFile))
    }
    #[cfg(not(windows))]
    {
        let t = std::fs::read_to_string("/proc/meminfo").ok()?;
        t.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse::<u64>().ok().map(|kb| kb << 10)
    }
}

/// Whether the rebuild waits: worker `k` beyond `tune hole_rebuild`, a frame waiting for a
/// compile (`shaderprog::frame_waits_for_compile`, which leaves the rebuild's own out), or
/// under 4 GiB free.
fn rebuild_paused(k: u64) -> bool {
    k >= super::tune::hole_rebuild() || crate::shaderprog::frame_waits_for_compile() || free_memory().is_some_and(|b| b < 4 << 30)
}

fn rebuild_worker(k: u64) {
    loop {
        let job = {
            let mut q = REBUILD.lock();
            loop {
                if let Some(j) = q.get_or_insert_with(Default::default).pop() {
                    break j;
                }
                REBUILD_CV.wait(&mut q);
            }
        };
        let mut paused = false;
        while !crate::gpu::hal::ready() || rebuild_paused(k) {
            if !paused {
                paused = true;
                REBUILT[5].fetch_add(1, Ordering::Relaxed);
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let t = std::time::Instant::now();
        let r = super::holes::with_kept(|| match job {
            Rebuild::Gfx(i) => rebuild_gfx(i),
            Rebuild::Cs(h) => rebuild_cs(h),
        });
        let slot = match r {
            Some(true) => 1,
            Some(false) => 2,
            None => 3,
        };
        REBUILT[slot].fetch_add(1, Ordering::Relaxed);
        if slot == 1 {
            REBUILT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        lower();
    }
}

/// Learned recipe `i` made again with this start's masks (as `run_gfx` makes it for the store
/// alone): Some(true) compiled, Some(false) there already, None not made.
fn rebuild_gfx(i: usize) -> Option<bool> {
    let id=recipe_entry_id(i)?;
    shared::guard::run_runtime(id,||rebuild_gfx_inner(i),Option::is_some).ok().flatten()
}

fn rebuild_gfx_inner(i: usize) -> Option<bool> {
    let r = gfx_learned(|g| g.recipes.get(i).map(|e| e.1.clone()))?;
    let (vs_addr, ps_addr) = {
        let m = HASH_ADDR.lock();
        let m = m.as_ref();
        (m.and_then(|m| m.get(&r.vs).copied()).unwrap_or(0), m.and_then(|m| m.get(&r.ps).copied()).unwrap_or(0))
    };
    if r.vs_seen.exact.is_none() && crate::gpu::hal::caps().mesh_shader && ambiguous_mesh_recipe(r.state.topology_class, || code_of(r.vs).is_some_and(|c| rdna::decode_program(&c).is_ok_and(|i| rdna::translate::mesh::makes_primitives(&i)))) {
        return None;
    }
    let (vs_spec, ps_spec) = gfx_specs(&r, vs_addr, ps_addr)?;
    super::trcache::wait_backlog(32);
    let vs_tr = stored_stage(r.vs, &r.vs_seen, vs_addr, vs_spec).ok()?;
    let ps_tr = match ps_spec {
        Some(s) => Some((stored_stage(r.ps, r.ps_seen.as_ref()?, ps_addr, s).ok()?, ps_addr)),
        None => None,
    };
    let alive = std::cell::Cell::new(false);
    let made = super::exec::precompile_gfx_translations((&vs_tr, vs_addr), ps_tr.as_ref().map(|(t, a)| (&**t, *a)), &r.state, false, &alive);
    if !alive.get() {
        super::shaders::release_unused(vs_tr);
        if let Some((t, _)) = ps_tr {
            super::shaders::release_unused(t);
        }
    }
    made
}

/// The exact compute specs of the program `h` made again with this start's masks: Some(true)
/// one compiled at least, Some(false) all there already, None none made.
fn rebuild_cs(h: u64) -> Option<bool> {
    let code = code_of(h)?;
    let specs: Vec<Spec> = EXACT.lock().as_ref().map(|m| m.iter().filter(|((eh, _), _)| *eh == h).map(|(_, s)| s.clone()).collect()).unwrap_or_default();
    let mut made = None;
    for spec in specs {
        super::trcache::wait_backlog(32);
        let key=super::shaders::key_for_spec(h,&spec);
        if let Ok(m) = shared::guard::build(key,||super::shaders::translate_code_for_spec(&code, h, spec).and_then(|tr| super::exec::precompile_or_warm_release(tr, 0, super::shaders::farkept::alone(&code)).ok_or_else(||"pipeline creation failed".to_string()))) {
            made = Some(made.unwrap_or(false) | m);
        }
    }
    made
}

/// Status line part ("" while nothing grew).
pub fn hole_rebuild_line() -> String {
    let [q, made, there, failed, ns, pauses] = std::array::from_fn(|k| REBUILT[k].load(Ordering::Relaxed));
    let grown = super::holes::GROWTHS.load(Ordering::Relaxed);
    if grown == 0 && q == 0 {
        return String::new();
    }
    let open = REBUILD.lock().as_ref().map_or(0, |r| r.heap.len());
    format!(
        "    pairs rebuilt for hole bits grown this start (`tune hole_rebuild` {}): {grown} growths, {q} jobs queued; rebuilt {} ({made} compiled from source in {:.1} s, {there} there already), {failed} not made, {open} still open; {pauses} pauses for other compiles or memory\n",
        super::tune::hole_rebuild(),
        made + there,
        ns as f64 / 1e9
    )
}

#[cfg(test)]
#[test]
fn a_grown_program_rebuilds_its_pairs_and_compute_specs_the_longest_first() {
    let by_hash = HashMap::from([(0xa, vec![0, 2]), (0xb, vec![1, 2]), (0xc, vec![3])]);
    let cs = std::collections::HashSet::from([0xa, 0xd]);
    let ms = [300u32, 0, 9000, 50];
    // (Only the grown code's recipes and specs: 0xc and 0xd grew nothing.)
    let jobs = rebuild_jobs(&[0xa, 0xb], &by_hash, |i| ms[i], &cs, |_| 1200);
    assert_eq!(jobs, vec![(Rebuild::Gfx(0), 300), (Rebuild::Gfx(2), 9000), (Rebuild::Cs(0xa), 1200), (Rebuild::Gfx(1), 0), (Rebuild::Gfx(2), 9000)]);
    let mut q = RebuildQueue::default();
    assert_eq!(q.push(jobs), 4, "a pair of two grown programs once");
    let order: Vec<Rebuild> = std::iter::from_fn(|| q.pop()).collect();
    assert_eq!(order, vec![Rebuild::Gfx(2), Rebuild::Cs(0xa), Rebuild::Gfx(0), Rebuild::Gfx(1)], "the longest known first, unknown ones in the order they came");
    // A job taken is queued again by a later growth (made with the bits of then); one waiting is not.
    assert_eq!(q.push([(Rebuild::Gfx(2), 9000), (Rebuild::Gfx(2), 9000)]), 1);
}

#[cfg(test)]
#[test]
fn kept_shapes_are_read_back() {
    for d in [ImageDim::D1, ImageDim::D2, ImageDim::D3, ImageDim::D1Array, ImageDim::D2Array] {
        for c in CLASSES {
            assert_eq!(parse_shape(shape_line(0x12_3456_789a, 71, (d, c)).trim_end()), Some(((0x12_3456_789a, 71), (d, c))));
        }
    }
    assert_eq!(parse_shape("00000012 3 1 0"), None);
    assert_eq!(parse_shape("000000123456789a 3 1"), None);
    assert_eq!(parse_shape("000000123456789a 3 99 0"), None);
}

/// One store line: code hash, RSRC2, thread-group size, wave64, then the
/// resources (`b<format>/<dst_sel>`, `g`, `s`, `i<dim>/<class>/<depth>`).
fn format_line(code_hash: u64, s: &Seen) -> String {
    let res = res_tokens(&s.resources);
    // (A final `B`: batched; `L<n>`: `learn_token`; `P<n>`: `Seen::partial`.)
    format!("{code_hash:016x} {:x} {} {} {} {} {}{}{}{}\n", s.rsrc2, s.local[0], s.local[1], s.local[2], s.wave64 as u8, res.join(" "), if s.batched { " B" } else { "" }, learn_token(s.learn).map_or(String::new(), |t| format!(" {t}")), s.partial.map_or("", |p| if p { " P1" } else { " P0" }))
}

fn parse(line: &str) -> Option<(u64, Seen)> {
    let mut it = line.split_ascii_whitespace();
    let h = u64::from_str_radix(it.next()?, 16).ok()?;
    let rsrc2 = u32::from_str_radix(it.next()?, 16).ok()?;
    let local = [it.next()?.parse().ok()?, it.next()?.parse().ok()?, it.next()?.parse().ok()?];
    let wave64 = match it.next()? {
        "1" => true,
        "0" => false,
        _ => return None,
    };
    let mut resources = Vec::new();
    let (mut batched, mut learn, mut partial) = (false, Learn::No, None);
    for t in it {
        if t == "P0" || t == "P1" {
            partial = Some(t == "P1");
            continue;
        }
        if t == "B" {
            batched = true;
            continue;
        }
        if let Some(l) = t.strip_prefix('L') {
            learn = learn_of(l)?;
            continue;
        }
        resources.push(res_token(t)?);
    }
    Some((h, Seen { rsrc2, local, wave64, resources, batched, learn, partial }))
}

/// An image's token: dimension, class and depth, then the channel order when it has one (tokens
/// written before it existed read the same).
fn image_token(dim: &ImageDim, class: &NumClass, depth: bool, order: u16) -> String {
    let mut t = format!("i{}/{}/{}", DIMS.iter().position(|d| d == dim).unwrap_or(1), CLASSES.iter().position(|c| c == class).unwrap_or(0), depth as u8);
    if order != 0 {
        t.push_str(&format!("/{order}"));
    }
    t
}

/// `Spec::learn`'s token; none for `Learn::No`.
fn learn_token(l: Learn) -> Option<String> {
    match l {
        Learn::No => None,
        Learn::Tables(0) => Some("L1".into()),
        Learn::Pools(0) => Some("L2".into()),
        // (Grown: `Learn::growth` after it.)
        Learn::Tables(g) => Some(format!("L1.{g}")),
        Learn::Pools(g) => Some(format!("L2.{g}")),
    }
}

/// What follows the `L` of a token.
fn learn_of(t: &str) -> Option<Learn> {
    let (kind, growth) = t.split_once('.').unwrap_or((t, "0"));
    let growth = growth.parse().ok().filter(|&g| g <= Learn::MOST)?;
    match kind {
        "1" => Some(Learn::Tables(growth)),
        "2" => Some(Learn::Pools(growth)),
        _ => None,
    }
}

fn res_tokens(res: &[ResSpec]) -> Vec<String> {
    res.iter()
        .map(|r| match r {
            ResSpec::Buffer { format, dst_sel } => format!("b{format}/{dst_sel}"),
            ResSpec::Global => "g".into(),
            ResSpec::ResidentImage { dim, class } => format!("h{}/{}", DIMS.iter().position(|d| d == dim).unwrap_or(1), CLASSES.iter().position(|c| c == class).unwrap_or(0)),
            ResSpec::Sampler => "s".into(),
            ResSpec::TexelSampler => "t".into(),
            ResSpec::Image { dim, class, depth, order } => image_token(dim, class, *depth, *order),
        })
        .collect()
}

fn res_token(t: &str) -> Option<ResSpec> {
    let (k, rest) = t.split_at(1);
    let nums = rest.split('/').filter(|x| !x.is_empty()).map(|x| x.parse::<u32>().ok()).collect::<Option<Vec<u32>>>()?;
    Some(match (k, nums.as_slice()) {
        ("b", [f, d]) => ResSpec::Buffer { format: u8::try_from(*f).ok()?, dst_sel: u16::try_from(*d).ok()? },
        ("g", []) => ResSpec::Global,
        ("h", [d, c]) => ResSpec::ResidentImage { dim: *DIMS.get(*d as usize)?, class: *CLASSES.get(*c as usize)? },
        ("s", []) => ResSpec::Sampler,
        ("t", []) => ResSpec::TexelSampler,
        ("i", [d, c, z]) => ResSpec::Image { dim: *DIMS.get(*d as usize)?, class: *CLASSES.get(*c as usize)?, depth: *z != 0, order: 0 },
        ("i", [d, c, z, o]) => ResSpec::Image { dim: *DIMS.get(*d as usize)?, class: *CLASSES.get(*c as usize)?, depth: *z != 0, order: u16::try_from(*o).ok()? },
        _ => return None,
    })
}

/// A stage: user data, wave64, base-instance SGPR (- none), PS_INPUT_ADDR,
/// early tests (bit 0 asked for, bit 1 allowed: `Spec::early_ok`; bit 2 a
/// draw measuring LOD statistics in rotation; bits 3-4 `Spec::depth_side`), `m` the targets' (export format, class) pairs, then `p`
/// pixel inputs (param/flat/default, 9 none) and the resources.
fn format_stage(s: &StageSeen) -> String {
    // (Each target's channel order after the pairs, only when one is reordered: stores written
    // before it existed read the same.)
    let mut mrt: Vec<String> = s.mrt.iter().flat_map(|m| [m.export_format.to_string(), m.class.to_string()]).collect();
    if s.mrt.iter().any(|m| m.swizzle != 0) {
        mrt.extend(s.mrt.iter().map(|m| m.swizzle.to_string()));
    }
    let inputs = s.ps_inputs.iter().map(|i| if i.custom { format!("p{}/{}/{}/1", i.param, i.flat as u8, i.default.unwrap_or(9)) } else { format!("p{}/{}/{}", i.param, i.flat as u8, i.default.unwrap_or(9)) });
    let mut t = vec![s.user_sgprs.to_string(), (s.wave64 as u8).to_string(), s.base_instance.map_or("-".to_string(), |b| b.to_string()), format!("{:x}", s.ps_input_addr), (s.early_tests as u8 | (s.early_ok as u8) << 1 | (s.lod_measure as u8) << 2 | (s.depth_side as u8) << 3).to_string(), format!("m{}", mrt.join("/"))];
    t.extend(inputs);
    t.extend(res_tokens(&s.resources));
    if s.pos_xform != 0 {
        t.push(format!("x{}", s.pos_xform));
    }
    t.extend(learn_token(s.learn).map(String::from));
    if let Some(words) = &s.exact {
        let hex: String = words.as_bytes().iter().map(|b| format!("{b:02x}")).collect();
        t.push(format!("q{:016x}:{hex}", fnv64(words.as_bytes())));
    }
    if let Some(mode) = s.mode { t.push(format!("z{mode}")); }
    if let Some(source) = s.fused { t.push(format!("j{:016x}/{:016x}/{:x}", source.front, source.back, source.offset)); }
    t.join(" ")
}

fn parse_stage(text: &str) -> Option<StageSeen> {
    let mut it = text.split_ascii_whitespace();
    let user_sgprs = it.next()?.parse().ok()?;
    let wave64 = it.next()? == "1";
    let base_instance = match it.next()? {
        "-" => None,
        b => Some(b.parse().ok()?),
    };
    let ps_input_addr = u32::from_str_radix(it.next()?, 16).ok()?;
    let early: u8 = it.next()?.parse().ok()?;
    let (early_tests, early_ok, lod_measure) = (early & 1 != 0, early & 2 != 0, early & 4 != 0);
    let depth_side = rdna::translate::DepthSide::of((early >> 3 & 3) as u32);
    let m: Vec<u8> = it.next()?.strip_prefix('m')?.split('/').map(|x| x.parse().ok()).collect::<Option<Vec<u8>>>()?;
    if m.len() != 16 && m.len() != 24 {
        return None;
    }
    let mrt: [MrtSpec; 8] = std::array::from_fn(|k| MrtSpec { export_format: m[2 * k], class: m[2 * k + 1], swizzle: m.get(16 + k).copied().unwrap_or(0) });
    let (mut ps_inputs, mut resources) = (Vec::new(), Vec::new());
    let (mut pos_xform, mut learn) = (0, Learn::No);
    let (mut exact, mut mode, mut fused) = (None, None, None);
    for t in it {
        if let Some(p) = t.strip_prefix('p') {
            let v: Vec<u8> = p.split('/').map(|x| x.parse().ok()).collect::<Option<Vec<u8>>>()?;
            let (param, flat, default, custom) = match v.as_slice() {
                [p, f, d] => (*p, *f, *d, false),
                [p, f, d, c] => (*p, *f, *d, *c != 0),
                _ => return None,
            };
            ps_inputs.push(PsInput { param, flat: flat != 0, default: (default != 9).then_some(default), custom });
        } else if let Some(x) = t.strip_prefix('x') {
            pos_xform = x.parse().ok()?;
        } else if let Some(l) = t.strip_prefix('L') {
            learn = learn_of(l)?;
        } else if let Some(q) = t.strip_prefix('q') {
            if exact.is_some() { return None; }
            let (sum, hex) = q.split_once(':')?;
            if hex.len() % 2 != 0 || hex.len() > 2 << 20 { return None; }
            let bytes = hex.as_bytes().chunks_exact(2).map(|p| std::str::from_utf8(p).ok().and_then(|s| u8::from_str_radix(s, 16).ok())).collect::<Option<Vec<_>>>()?;
            if fnv64(&bytes) != u64::from_str_radix(sum, 16).ok()? { return None; }
            let words = String::from_utf8(bytes).ok()?;
            Spec::from_words(&words)?;
            exact = Some(words);
        } else if let Some(z) = t.strip_prefix('z') {
            if mode.is_some() { return None; }
            let n: u8 = z.parse().ok()?;
            if n > 2 { return None; }
            mode = Some(n);
        } else if let Some(j) = t.strip_prefix('j') {
            if fused.is_some() { return None; }
            let parts: Vec<_> = j.split('/').map(|x| u64::from_str_radix(x, 16).ok()).collect::<Option<Vec<_>>>()?;
            let [front, back, offset] = parts.as_slice() else { return None; };
            fused = Some(super::shaders::FusedCode { front: *front, back: *back, offset: *offset });
        } else {
            resources.push(res_token(t)?);
        }
    }
    if exact.is_some() != mode.is_some() || fused.is_some() && exact.is_none() { return None; }
    if let (Some(source), Some(words)) = (fused, &exact) {
        if Spec::from_words(words)?.fused_back != source.offset as u32 { return None; }
    }
    Some(StageSeen { user_sgprs, wave64, base_instance, ps_input_addr, ps_inputs, mrt, early_tests, early_ok, depth_side, lod_measure, resources, pos_xform, learn, exact, mode, fused })
}

/// A recipe's name for its dead mark: its line as this version writes it without the rules number,
/// hashed.
fn recipe_digest(r: &GfxRecipe) -> u64 {
    fnv64(gfx_body(r).as_bytes())
}

/// The preparation rules a `G` line was written under (its last word, `r<n>`); None for lines
/// written before recipes carried them (2026-12-25), which are tried and marked dead when they
/// fail on a plan mismatch (`mark_if_unfit`).
fn gfx_rules(line: &str) -> Option<u32> {
    line.trim_end().rsplit(' ').next()?.strip_prefix('r')?.parse().ok()
}

/// [recipes marked dead this session, loaded recipes passed as dead, recipes of other preparation
/// rules passed, recipes of today's rules that failed and fit no plan]: recipes an older analysis
/// wrote, whose resources no plan of their programs takes (`shaders::spec_fits_code`). The last
/// are never marked: written by today's analysis, their plan differs by its mode (a data waiter's,
/// `DS_GPU_DATA_LOADS`, `gpu_lengths`), not by its age; their number says whether recording the
/// plan mode in recipes is worth it.
pub(crate) static GFX_DEAD: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Loaded recipes passed over because a stage names a format that does not exist
/// (`tune::odd_formats`).
static GFX_ODD: AtomicU64 = AtomicU64::new(0);

/// The digests of loaded recipes written without a rules number (before 2026-12-25), the only
/// ones `mark_if_unfit` marks dead.
static UNNUMBERED: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);

/// The recipes a store holds only in lines without a rules number: one also written with a number
/// counts as numbered.
fn unnumbered_recipes(text: &str) -> std::collections::HashSet<u64> {
    let (mut old, mut numbered) = (std::collections::HashSet::new(), std::collections::HashSet::new());
    for line in text.lines().filter(|l| l.starts_with("G ")) {
        if let Some(r) = parse_gfx(&line[2..]) {
            if gfx_rules(line).is_some() { &mut numbered } else { &mut old }.insert(recipe_digest(&r));
        }
    }
    old.retain(|d| !numbered.contains(d));
    old
}

/// What a failed recipe's fit gives: nothing, a dead mark (an older version's recipe that fits no
/// plan), or a count (today's rules, `GFX_DEAD[3]`).
#[derive(Debug, PartialEq)]
enum Unfit {
    Fits,
    MarkDead,
    TodaysRules,
}

fn unfit_verdict(fits: bool, unnumbered: bool) -> Unfit {
    match (fits, unnumbered) {
        (true, _) => Unfit::Fits,
        (false, true) => Unfit::MarkDead,
        (false, false) => Unfit::TodaysRules,
    }
}

/// The recipes a store marks dead (`g- <digest>` lines), unless the same recipe was written again
/// after its mark (a session made it after all).
fn dead_recipes(text: &str) -> std::collections::HashSet<u64> {
    let mut last: HashMap<u64, (usize, usize)> = HashMap::new();
    for (k, line) in text.lines().enumerate() {
        if let Some(d) = line.strip_prefix("g- ").and_then(|d| u64::from_str_radix(d.trim(), 16).ok()) {
            last.entry(d).or_default().1 = k + 1;
        } else if let Some(r) = line.strip_prefix("G ").and_then(parse_gfx) {
            last.entry(recipe_digest(&r)).or_default().0 = k + 1;
        }
    }
    last.into_iter().filter(|(_, (g, d))| d > g).map(|(d, _)| d).collect()
}

/// A recipe that failed: marked dead in the store, once, only when a stage's kept code is a program
/// of another stage, or when it was written without a rules
/// number and a stage's recorded resources fit no plan of its kept code (an older analysis wrote
/// it; it would fail at every start). The
/// plan is made again here, so a failure of another kind (the store unreadable, the work
/// cancelled, memory short) never marks a recipe whose resources fit; nor one whose code is not
/// kept or does not decode.
fn mark_if_unfit(r: &GfxRecipe, vs_addr: u64, ps_addr: u64) {
    static MARKED: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
    let Some((vs, ps)) = gfx_specs(r, vs_addr, ps_addr) else { return };
    let unfit = |h: u64, s: &Spec| code_of(h).is_some_and(|c| !super::shaders::spec_fits_code(&c, h, s));
    let d = recipe_digest(r);
    let unnumbered = UNNUMBERED.lock().as_ref().is_some_and(|u| u.contains(&d));
    // (A program of another stage fits under no rules: `learn_gfx`.)
    let other = |h: u64, s: &Spec| code_of(h).is_some_and(|c| !super::shaders::exports_fit_code(&c, s.stage));
    let wrong = other(r.vs, &vs) || ps.as_ref().is_some_and(|p| other(r.ps, p));
    match unfit_verdict(!(wrong || unfit(r.vs, &vs) || ps.as_ref().is_some_and(|p| unfit(r.ps, p))), unnumbered || wrong) {
        Unfit::Fits => return,
        Unfit::TodaysRules => {
            GFX_DEAD[3].fetch_add(1, Ordering::Relaxed);
            return;
        }
        Unfit::MarkDead => {}
    }
    if MARKED.lock().get_or_insert_with(Default::default).insert(d) {
        GFX_DEAD[0].fetch_add(1, Ordering::Relaxed);
        store_line(&format!("g- {d:016x}\n"));
    }
}

/// `G <vs hash> <ps hash> ; <vertex stage> ; <pixel stage | -> ; <state> r<rules>`;
/// the state: rect, colors, blend (hex), write masks, depth format,
/// primitive class, depth clamp, fill mode; then the preparation rules it was written under
/// (`gfx_rules`; a word older versions' readers pass).
fn format_gfx(r: &GfxRecipe) -> String {
    format!("{} r{}\n", gfx_body(r), super::compbench::PREPARATION_RULES)
}

fn gfx_body(r: &GfxRecipe) -> String {
    let st = &r.state;
    let join = |v: Vec<String>| v.join("/");
    let mut body = format!(
        "G {:016x} {:016x} ; {} ; {} ; {} {} {} {} {} {} {} {}",
        r.vs,
        r.ps,
        format_stage(&r.vs_seen),
        r.ps_seen.as_ref().map_or("-".to_string(), format_stage),
        st.rect as u8,
        join(st.colors.iter().map(|c| c.to_string()).collect()),
        join(st.blend.iter().map(|b| format!("{b:x}")).collect()),
        join(st.masks.iter().map(|m| m.to_string()).collect()),
        st.depth,
        st.topology_class,
        st.depth_clamp,
        st.fill
    );
    #[cfg(gpu_vulkan)]
    if let Some(locations) = st.sample_locs { body.push(' '); body.push_str(&locations.token()); }
    body
}

fn parse_gfx(text: &str) -> Option<GfxRecipe> {
    let parts: Vec<&str> = text.split(" ; ").collect();
    let [head, vs, ps, state] = parts.as_slice() else { return None };
    let mut h = head.split_ascii_whitespace();
    let vs_hash = u64::from_str_radix(h.next()?, 16).ok()?;
    let ps_hash = u64::from_str_radix(h.next()?, 16).ok()?;
    let vs_seen = parse_stage(vs)?;
    let ps_seen = if ps.trim() == "-" { None } else { Some(parse_stage(ps)?) };
    for (hash, seen) in [(vs_hash, Some(&vs_seen)), (ps_hash, ps_seen.as_ref())] {
        if seen.and_then(|s| s.fused).is_some_and(|source| source.hash() != hash) { return None; }
    }
    let mut it = state.split_ascii_whitespace();
    let rect = it.next()? == "1";
    let colors: Vec<i32> = it.next()?.split('/').map(|x| x.parse().ok()).collect::<Option<Vec<i32>>>()?;
    let blend: Vec<u32> = it.next()?.split('/').map(|x| u32::from_str_radix(x, 16).ok()).collect::<Option<Vec<u32>>>()?;
    let masks: Vec<u8> = it.next()?.split('/').map(|x| x.parse().ok()).collect::<Option<Vec<u8>>>()?;
    let depth = it.next()?.parse().ok()?;
    let topology_class = it.next()?.parse().ok()?;
    // (`exec::draw::depth_mode_of` bits; recipes written before the viewport clamp hold 0 or 1.)
    let depth_clamp = it.next()?.parse().ok()?;
    // (Recipes written before the fill mode was kept: filled.)
    let fill = it.next().and_then(|f| f.parse().ok()).unwrap_or(0);
    #[cfg(gpu_vulkan)]
    let sample_locs = match it.find(|p| p.starts_with("loc=")) { Some(p) => Some(crate::gpu::sample_locs::Locations::parse(p)?), None => None };
    let state = super::exec::GfxState { #[cfg(gpu_vulkan)] sample_locs, rect, colors: colors.try_into().ok()?, blend: blend.try_into().ok()?, masks: masks.try_into().ok()?, depth, topology_class, depth_clamp, fill };
    // (A recipe recorded before dual-source blending was translated, `MrtSpec::apply_dual_source`:
    // its pixel stage writes source 1 to location 1 and its state binds a second target, a
    // pipeline the host refuses. Left out; the draw records the recipe anew.)
    // (Where `dual_source_on` is: off, the draw records the same recipe again,
    // and its pipeline would never be made ahead.)
    if (cfg!(gpu_metal) || super::shaders::dual_source_on())
        && ps_seen.as_ref().is_some_and(|p| !p.mrt[1].source1())
        && MrtSpec::blend_reads_source1(state.blend[0])
    {
        return None;
    }
    Some(GfxRecipe { vs: vs_hash, vs_seen, ps: ps_hash, ps_seen, state })
}

/// The first field (`DIFF_NAMES` index) in which `g` and `a` differ;
/// usize::MAX when only buffers the guess left unknown differ.
fn differs(g: &Spec, a: &Spec) -> usize {
    if g.wave64 != a.wave64 {
        return 0;
    }
    if g.cs_local_size != a.cs_local_size {
        return 1;
    }
    if g.cs_rsrc2 != a.cs_rsrc2 {
        return 2;
    }
    if g.user_sgprs != a.user_sgprs {
        return 3;
    }
    if g.resources.len() != a.resources.len() {
        return 4;
    }
    let mut unknown_only = false;
    for (x, y) in g.resources.iter().zip(a.resources.iter()) {
        if x == y {
            continue;
        }
        match (x, y) {
            // The guess's marker for a format-accessed buffer.
            (ResSpec::Buffer { format: 0, dst_sel: 0xFAC }, ResSpec::Buffer { .. }) => unknown_only = true,
            (ResSpec::Buffer { .. }, _) => return 5,
            (ResSpec::Image { dim: d1, class: c1, .. }, ResSpec::Image { dim: d2, class: c2, .. }) => {
                return if d1 != d2 {
                    6
                } else if c1 != c2 {
                    7
                } else {
                    8
                };
            }
            _ => return 9,
        }
    }
    let mut g2 = g.clone();
    let mut a2 = a.clone();
    g2.resources.clear();
    a2.resources.clear();
    if g2 != a2 {
        return 9;
    }
    if unknown_only {
        usize::MAX
    } else {
        9
    }
}

/// Preparation status, including graphics capture failures when preparation is off.
pub fn status() -> String {
    let s: Vec<u64> = STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if TR_ONLY.load(Ordering::Relaxed) {
        let a: Vec<u64> = TR_AHEAD.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        return format!("    translated ahead (a new translation store, `DS_TR_AHEAD`): {} compute programs and {} graphics pipelines' stages ({:.1} s of the workers)\n", a[0], a[1], a[2] as f64 / 1e9) + &gfx_record_line();
    }
    if LIVE_ONLY.load(Ordering::Relaxed) {
        let a: Vec<u64> = LIVE.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        let waiting = QUEUE.lock().ready.len();
        return format!(
            "    pipelines ahead (the last sessions', from the stores, `DS_PIPE_AHEAD`): {} jobs queued at the start, {waiting} waiting; compute {} made ({:.1} ms each), {} there already, {} failed; graphics {} made ({:.1} ms each), {} there already, {} not wanted once translated, {} failed; all done after {:.1} s; {} pipelines kept from the start; this session learned {} compute specs and kept the code of {} programs\n",
            a[10],
            a[0],
            a[1] as f64 / a[0].max(1) as f64 / 1e6,
            a[2],
            a[3],
            a[4],
            a[5] as f64 / a[4].max(1) as f64 / 1e6,
            a[6],
            a[7],
            a[8],
            a[9] as f64 / 1e3,
            a[0] + a[4],
            s[LEARNT],
            s[CODES_KEPT]
        ) + &gfx_record_line();
    }
    if s[OBJECTS] == 0 || super::tune::precompile() == 0 {
        return gfx_record_line();
    }
    let diffs: Vec<String> = DIFF_NAMES.iter().enumerate().filter(|(k, _)| s[DIFF + k] > 0).map(|(k, n)| format!("{n} {}", s[DIFF + k])).collect();
    let m: Vec<u64> = MODIFIER.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let t = BY_THREADS.each_ref().map(|c| c.load(Ordering::Relaxed));
    let d: Vec<u64> = DONE.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let made = if super::tune::precompile() >= 2 {
        format!(
            "; made from objects ({} of them done, {} waiting, {} guessed in a module's image): {} pipelines ({:.1} s), {} present already, {} objects with no spec to make, {} failed, {} raised for a waiting thread",
            d[5],
            {
                let q = QUEUE.lock();
                q.fresh.len() + q.ready.len()
            },
            MODULE_GUESSES.load(Ordering::Relaxed),
            d[0],
            d[1] as f64 / 1e9,
            d[2],
            d[3],
            d[4],
            BOOSTS.load(Ordering::Relaxed)
        )
    } else {
        String::new()
    };
    let made = if super::tune::precompile() >= 2 {
        let g: Vec<u64> = GFX_DONE.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        format!(
            "{made}; graphics pipelines made from objects: {} ({:.1} s), {} present already, {} failed ({} created for draws measuring LOD statistics in rotation); recipes whose resources no plan of their programs takes: {} marked dead now, {} passed as marked, {} of other preparation rules passed, {} of today's rules failed fitting no plan (not marked), {} passed naming formats that do not exist; objects' jobs queued again ahead of the start-up ones: {} compute, {} graphics",
            g[0],
            g[1] as f64 / 1e9,
            g[2],
            g[3],
            g[4],
            GFX_DEAD[0].load(Ordering::Relaxed),
            GFX_DEAD[1].load(Ordering::Relaxed),
            GFX_DEAD[2].load(Ordering::Relaxed),
            GFX_DEAD[3].load(Ordering::Relaxed),
            GFX_ODD.load(Ordering::Relaxed),
            URGENT[0].load(Ordering::Relaxed),
            URGENT[1].load(Ordering::Relaxed)
        )
    } else {
        made
    };
    let made = if super::tune::precompile() >= 2 {
        let l = super::exec::precompile_live();
        format!(
            "{made}; kept alive (used in a recent session) {} compute, {} graphics; made for the store only {} compute, {} graphics; left to their first use (stored) {} compute, {} graphics; {}; {}",
            l[0],
            l[3],
            l[1],
            l[4],
            l[2],
            l[5],
            format!("{}\n    {}", super::pipeuse::line(), used::line()),
            super::exec::pipe_evict_line()
        )
    } else {
        made
    };
    let mut f: Vec<((u8, u16), u64)> = FORMATS.lock().as_ref().map(|m| m.iter().map(|(k, v)| (*k, *v)).collect()).unwrap_or_default();
    f.sort_by(|a, b| b.1.cmp(&a.1));
    let f: Vec<String> = f.iter().take(12).map(|((fm, ds), n)| format!("{fm}/{ds:#x} {n}")).collect();
    format!(
        "    compute shader objects (`precompile`): {} created; specs {} loaded, {} learned; translated at their dispatch with specs learned {} ({} of them with a learned spec giving the same key spec, {} with none); programs' code {} loaded, {} kept; exact key specs {} loaded ({} under another hash, {} of other preparation rules, {} lines not read), {} kept; {} jobs queued at the start; {} programs translated first ({} later translations with another spec), {} of them from an object: guess equal {}, equal but for format-accessed buffers {} ({}), different {} ({}); dispatch modifier bit 15 set: wave64 {}, wave32 {}; clear: wave64 {}, wave32 {}; bit 5 set: partial {}, whole {}; clear: partial {}, whole {}{made}\n",
        s[OBJECTS],
        s[LOADED],
        s[LEARNT],
        MISSES[0].load(Ordering::Relaxed),
        MISSES[1].load(Ordering::Relaxed),
        MISSES[2].load(Ordering::Relaxed),
        s[CODES_LOADED],
        s[CODES_KEPT],
        EXACT_STATS[0].load(Ordering::Relaxed),
        EXACT_STATS[2].load(Ordering::Relaxed),
        EXACT_STATS[4].load(Ordering::Relaxed),
        EXACT_STATS[3].load(Ordering::Relaxed),
        EXACT_STATS[1].load(Ordering::Relaxed),
        s[EARLY],
        s[FIRSTS],
        s[LATER],
        s[WITH_OBJECT],
        s[EQUAL],
        s[UNKNOWN_FORMAT],
        f.join(", "),
        (DIFF..DIFF + 10).map(|k| s[k]).sum::<u64>(),
        diffs.join(", "),
        m[0],
        m[1],
        m[2],
        m[3],
        t[0],
        t[1],
        t[2],
        t[3]
    ) + &gfx_record_line()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_provenance_requires_a_complete_checked_draw_record() {
        use crate::gpu::admission::{deferred, preparing, preparing_guard, SAFE_WORDS};
        let stage = "4 1 - 0 0 m0/0/0/0/0/0/0/0/0/0/0/0/0/0/0/0 b0/0";
        let recipe = parse_gfx(&format!("1 2 ; {stage} ; {stage} ; 0 0/0/0/0/0/0/0/0 0/0/0/0/0/0/0/0 0/0/0/0/0/0/0/0 0 2 0 0")).unwrap();
        let line = format_gfx(&recipe);
        let body = line.trim_end();
        let row = format!("U {:016x} {body}\n", fnv64(body.as_bytes()));
        let used = used::told_graphics(&row);
        assert!(graphics_witnessed(Some(&used), &recipe));
        assert!(!graphics_witnessed(None, &recipe));
        assert!(!graphics_witnessed(Some(&used::told_graphics(&line)), &recipe), "an inventory row is not a use");
        assert!(!graphics_witnessed(Some(&used::told_graphics(&format!("U 0000000000000000 {body}\n"))), &recipe), "a bad checksum is no proof");
        for field in 0..6 {
            let mut other = recipe.clone();
            match field {
                0 => other.ps ^= 1,
                1 => other.vs_seen.resources.push(ResSpec::Sampler),
                2 => other.ps_seen.as_mut().unwrap().ps_input_addr ^= 1,
                3 => other.state.fill ^= 160,
                4 => other.state.colors[0] ^= 1,
                _ => other.state.masks[0] ^= 1,
            }
            assert!(!graphics_witnessed(Some(&used), &other), "field {field}");
            assert!(preparing(!graphics_witnessed(Some(&used), &other), || preparing_guard(|| deferred(SAFE_WORDS + 1))));
        }
        if !crate::gpu::admission::pressure() {
            assert!(!preparing(!graphics_witnessed(Some(&used), &recipe), || preparing_guard(|| deferred(SAFE_WORDS + 1))));
        }
        // The provenance scope must not leak to the next guessed build.
        assert!(preparing_guard(|| deferred(SAFE_WORDS + 1)));
    }

    /// Uses the real store's records without running a shader or touching the card.
    #[test]
    #[ignore]
    fn graphics_provenance_of_the_two_deferred_mw4_recipes() {
        let dir = std::path::PathBuf::from(std::env::var("DS_RECIPE_STORE").expect("store path"));
        let used = used::told_graphics(&std::fs::read_to_string(dir.join("shader-used.txt")).unwrap());
        let text = std::fs::read_to_string(dir.join("shader-specs.txt")).unwrap();
        let recipes: std::collections::HashSet<_> = text.lines().filter_map(|l| l.strip_prefix("G ")).filter_map(parse_gfx)
            .filter(|r| r.vs == 0x38b741f363439ceb && r.ps == 0xe49aec4031aa1be2).collect();
        assert_eq!(recipes.len(), 2);
        for r in &recipes {
            assert!(graphics_witnessed(Some(&used), r));
            println!("MW4_GRAPHICS_PROVEN: full recipe {:016x}, fill {}", recipe_digest(r), r.state.fill);
        }
    }

    /// Lines and triangles take the vertex stage whatever the program could do: their recipes are
    /// made ahead; a point list's of a program that makes primitives stays left out.
    #[test]
    fn graphics_recipe_mesh_guard_follows_draw_topology() {
        for class in [1, 2] {
            assert!(!ambiguous_mesh_recipe(class, || panic!("lines and triangles always take the vertex stage")));
        }
        assert!(ambiguous_mesh_recipe(0, || true));
        assert!(!ambiguous_mesh_recipe(0, || false));
        assert!(ambiguous_mesh_recipe(u8::MAX, || true));
    }

    /// On a stored recipe file (`DS_RECIPE_STORE`: a store's shaders directory; no card): how many
    /// graphics recipes the mesh guard leaves out without and with the draw's class. Run by hand:
    /// `DS_RECIPE_STORE=<dir> prism5 --ignored stored_recipes_through_the_mesh_guard --nocapture`.
    #[test]
    #[ignore]
    fn stored_recipes_through_the_mesh_guard() {
        let Ok(dir) = std::env::var("DS_RECIPE_STORE") else { return };
        let dir = std::path::Path::new(&dir);
        let text = std::fs::read_to_string(dir.join("shader-specs.txt")).expect("shader-specs.txt");
        let (codes, _, _) = parse_codes(&std::fs::read(dir.join("shader-specs.code")).expect("shader-specs.code"));
        let (mut n, mut no_code, mut before, mut after) = (0, 0, 0, 0);
        for r in text.lines().filter_map(|l| l.strip_prefix("G ")).filter_map(parse_gfx) {
            n += 1;
            let Some(code) = codes.get(&r.vs) else {
                no_code += 1;
                continue;
            };
            let prims = rdna::decode_program(code).is_ok_and(|i| rdna::translate::mesh::makes_primitives(&i));
            before += prims as usize;
            after += ambiguous_mesh_recipe(r.state.topology_class, || prims) as usize;
        }
        println!("{n} graphics recipes, {no_code} without their vertex program's code; left out as maybe a mesh stage: {before} by the program alone, {after} with the draw's class");
        assert!(n > 0 && after <= before);
    }

    /// A code record as `keep_code` appends it.
    fn code_record(words: &[u32]) -> Vec<u8> {
        let mut r = super::super::shaders::hash_words(words).to_le_bytes().to_vec();
        r.extend_from_slice(&(words.len() as u32).to_le_bytes());
        for w in words {
            r.extend_from_slice(&w.to_le_bytes());
        }
        r
    }

    #[test]
    fn code_file_read_through_damage() {
        let (a, b, c) = (vec![0xBF80_0000u32, 7, 9], vec![0x1234_5678u32; 5], vec![0xBF81_0000u32]);
        // Whole: all three.
        let mut f = [code_record(&a), code_record(&b), code_record(&c)].concat();
        let (codes, passed, bad) = parse_codes(&f);
        assert_eq!((codes.len(), passed, bad), (3, 0, 0));
        // Zeros after the first (a write cut by a power loss, 4 KB), then the others appended later.
        f = [code_record(&a), vec![0u8; 4096], code_record(&b), code_record(&c)].concat();
        let (codes, passed, bad) = parse_codes(&f);
        assert_eq!((codes.len(), passed, bad), (3, 4096, 0));
        // A record whose words were lost (zeros after its header), then the next.
        let mut cut = code_record(&b);
        for x in &mut cut[12..] {
            *x = 0;
        }
        f = [code_record(&a), cut.clone(), code_record(&c)].concat();
        let (codes, _, bad) = parse_codes(&f);
        assert!(codes.contains_key(&super::super::shaders::hash_words(&a)) && codes.contains_key(&super::super::shaders::hash_words(&c)));
        assert!(!codes.contains_key(&super::super::shaders::hash_words(&b)) && bad >= 1);
        // A record cut short at the file's end: the ones before it.
        f = [code_record(&a), code_record(&b)[..10].to_vec()].concat();
        let (codes, _, _) = parse_codes(&f);
        assert_eq!(codes.len(), 1);
    }

    #[test]
    fn store_lines_round_trip() {
        let s = Seen {
            rsrc2: 0x8984,
            local: [8, 8, 1],
            wave64: true,
            resources: vec![
                ResSpec::Image { dim: ImageDim::D2Array, class: NumClass::Uint, depth: false, order: 0 },
                ResSpec::Buffer { format: 20, dst_sel: 4 },
                ResSpec::Global,
                ResSpec::Sampler,
                ResSpec::Image { dim: ImageDim::CubeArray, class: NumClass::Float, depth: true, order: 0 },
                ResSpec::ResidentImage { dim: ImageDim::Cube, class: NumClass::Uint },
            ],
            batched: true,
            learn: Learn::No,
            partial: None,
        };
        let line = format_line(0x1234_5678_9abc_def0, &s);
        let (h, t) = parse(line.trim_end()).unwrap();
        assert_eq!(h, 0x1234_5678_9abc_def0);
        assert!(t == s);
        for learn in [Learn::Tables(0), Learn::Pools(0), Learn::Tables(2), Learn::Pools(1)] {
            let s = Seen { learn, ..s.clone() };
            let (_, t) = parse(format_line(1, &s).trim_end()).unwrap();
            assert!(t == s && t.learn == learn);
        }
        assert!(!line.contains('L') && !line.contains('P'), "a line as before: {line}");
        for partial in [Some(false), Some(true)] {
            let t = Seen { partial, batched: false, ..s.clone() };
            assert!(parse(format_line(1, &t).trim_end()).unwrap().1 == t);
            assert_eq!(t.spec(0, 1).partial, partial == Some(true));
        }
        assert!(parse("zz 1 2 3 4 1").is_none());
        assert!(parse("12 84 64 1 1 1 q7").is_none());
    }

    #[test]
    fn a_line_that_says_whole_or_partial_replaces_one_that_does_not() {
        let old = Seen { rsrc2: 0x84, local: [8, 8, 1], wave64: false, resources: vec![ResSpec::Global], batched: false, learn: Learn::No, partial: None };
        let (whole, partial) = (Seen { partial: Some(false), ..old.clone() }, Seen { partial: Some(true), ..old.clone() });
        assert!(old.told_by(&whole) && old.told_by(&partial));
        assert!(!whole.told_by(&partial) && !partial.told_by(&whole) && !old.told_by(&old), "both were used, or nothing is known");
        assert!(!old.told_by(&Seen { wave64: true, ..whole }), "another build's line");
    }

    #[test]
    fn preparation_rehydrates_the_used_native_key_without_legacy_siblings() {
        const NAME:&str="gpu::precompile::tests::preparation_rehydrates_the_used_native_key_without_legacy_siblings";
        const CHILD:&str="PRISM_USED_BUILDER_CHILD";
        let Some(path)=std::env::var_os(CHILD) else {
            let base=std::env::var_os("CARGO_TARGET_DIR").map(std::path::PathBuf::from).unwrap_or_else(std::env::temp_dir);
            let root=base.join(format!("used-builder-{}",std::process::id()));
            std::fs::create_dir_all(&root).unwrap();
            let status=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact",NAME,"--nocapture","--test-threads=1"]).env(CHILD,&root).status().unwrap();
            std::fs::remove_dir_all(&root).unwrap();
            assert!(status.success(),"full used-native-key reconstruction failed");return;
        };
        let root=std::path::PathBuf::from(path);
        let code=[0xBF80_0042,0xBF81_0000];
        let h=super::super::shaders::hash_words(&code);
        let mut actual=super::super::shaders::compute_spec(0,h,16,[32,1,1],true,Vec::new(),false);
        actual.lod_stats=true;actual.lod_lean=true;
        super::super::shaders::apply_modes(&mut actual,h);
        let legacy=Seen::told(&actual);
        let sibling=Seen {partial:Some(true),..legacy.clone()};
        std::fs::write(root.join("shader-specs.txt"),format_line(h,&legacy)+&format_line(h,&sibling)).unwrap();
        std::fs::write(root.join("shader-specs.code"),code_record(&code)).unwrap();
        let line=exact_line(h,spec_hash_of(&actual),false,&actual);
        let line=line.trim_end();
        std::fs::write(root.join("shader-used.txt"),format!("U {:016x} {line}\n",fnv64(line.as_bytes()))).unwrap();
        set_store(root.join("shader-specs.txt"));
        let prepared=keyed_specs(h,&code,0);
        assert_eq!(prepared,[(actual.clone(),true)],"keep every actual native-key field, not a Seen projection or an unused sibling");
        let prepared_key=super::super::shaders::key_for_spec(h,&prepared[0].0);
        assert_eq!(prepared_key,super::super::shaders::key_for_spec(h,&actual));
        let direct=super::super::shaders::translate_code_unkept(&code,h,actual).unwrap();
        let restored=super::super::shaders::translate_code_unkept(&code,h,prepared[0].0.clone()).unwrap();
        assert_eq!(direct.spirv().as_ref(),restored.spirv().as_ref());
    }
    #[test]
    fn no_use_record_means_no_background_versions() {
        let seen=Seen {rsrc2:0x84,local:[8,8,1],wave64:false,resources:vec![ResSpec::Global],batched:false,learn:Learn::No,partial:Some(false)};
        assert!(used_or(None,false,vec![seen.clone()]).0.is_empty(),"made once is not proof of use");
        assert!(used_or(Some(&(true,vec![seen.clone()])),false,vec![seen]).0.is_empty(),"a record in the other data mode is not this version");
    }
    #[test]
    fn used_versions_do_not_drag_unused_siblings_into_background_work() {
        load();
        let h=0x5eed_0b5e_7e57_0001;
        let used=Seen {rsrc2:0x84,local:[8,8,1],wave64:false,resources:vec![ResSpec::Global],batched:false,learn:Learn::No,partial:Some(false)};
        let unused=Seen {partial:Some(true),..used.clone()};
        USED.lock().get_or_insert_with(HashMap::new).insert(h,(false,vec![used.clone()]));
        let actual=used_first(h,vec![used.clone(),unused]);
        USED.lock().as_mut().unwrap().remove(&h);
        assert!(actual==[(used,true)],"the unused sibling must never be built in spare time");
    }
    #[test]
    fn a_recipe_implies_the_forms_that_run_before_it() {
        let plain = Seen { rsrc2: 0x84, local: [8, 8, 1], wave64: false, resources: vec![ResSpec::Global], batched: false, learn: Learn::No, partial: Some(false) };
        let form = |batched, partial| Seen { batched, partial, ..plain.clone() };
        let all = |s: Seen| with_simpler(vec![s]);
        assert!(all(plain.clone()) == [plain.clone()], "whole and unbatched implies nothing");
        assert!(all(form(false, None)) == [form(false, None)], "an old line stays as it is");
        assert!(all(form(true, Some(false))) == [form(true, Some(false)), plain.clone()]);
        assert!(all(form(false, Some(true))) == [form(false, Some(true)), plain.clone()]);
        let both = all(form(true, Some(true)));
        assert!(both.len() == 4 && both[0] == form(true, Some(true)) && both.contains(&plain), "each form once, the recorded one first");
        assert!(with_simpler(vec![plain.clone(), form(true, Some(false))]).len() == 2, "a recorded form is not made twice");
        assert!(with_simpler(vec![form(false, None), plain.clone()]) == [plain.clone()], "the line that says more stands alone");
    }

    #[test]
    fn exact_lines_round_trip() {
        // (Words as a session of 2026-11-21 recorded them.)
        let words = "s1 c 12 0 0 0 614c01e1 64,1,1 152 0 - - - - 1 0 0 - 0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0 - b0.0,b20.4,b20.4";
        let spec = Spec::from_words(words).expect("words read");
        let (h, sh) = (0x6825_ea61_efbc_0222u64, 0x475a_b4e0_6b9f_07cfu64);
        let line = exact_line(h, sh, false, &spec);
        assert!(line.ends_with('\n'));
        let rest = line.trim_end().strip_prefix("K ").unwrap();
        let (h2, sh2, back) = parse_exact(rest).unwrap().unwrap();
        assert_eq!((h2, sh2), (h, sh));
        assert_eq!(back.to_words(), spec.to_words());
        // (Cut short, or a word changed: not read.)
        assert!(parse_exact(&rest[..rest.len() - 20]).is_none());
        assert!(parse_exact(&rest.replace("b20.4,b20.4", "b20.4,b20.1")).is_none());
        // (Whole, but of other preparation rules.)
        let body = format!("{:016x} {:016x} r{} {words}", 1u64, 2u64, crate::gpu::compbench::PREPARATION_RULES + 1);
        assert!(matches!(parse_exact(&format!("{body} {:016x}", fnv64(body.as_bytes()))), Some(Err(()))));
        // The form that reads its data on the GPU: another line, which older versions pass by, and
        // another place.
        let w = exact_line(h, sh, true, &spec);
        assert!(w.starts_with("W ") && parse(&w).is_none());
        assert_eq!(parse_exact(w.trim_end().strip_prefix("W ").unwrap()), Some(Ok((h, sh, spec.clone()))));
        assert_ne!(exact_id(sh, true), exact_id(sh, false));
    }

    #[test]
    fn the_code_of_a_lists_program_is_still_written_once() {
        let h = 0x5EED_C0DE_0000_0001;
        CODES.lock().get_or_insert_with(HashMap::new).insert(h, std::sync::Arc::new(vec![1]));
        assert!(claim_code(h), "in memory from the list, in no file");
        assert!(!claim_code(h));
    }

    #[test]
    fn a_recipe_marked_dead_is_passed_until_it_is_written_again() {
        let r = |h: u64| GfxRecipe {
            vs: h,
            vs_seen: StageSeen {
                user_sgprs: 4,
                wave64: true,
                base_instance: None,
                ps_input_addr: 0,
                ps_inputs: Vec::new(),
                mrt: std::array::from_fn(|_| MrtSpec { export_format: 0, class: 0, swizzle: 0 }),
                early_tests: false,
                early_ok: false,
                depth_side: rdna::translate::DepthSide::of(0),
                lod_measure: false,
                resources: vec![ResSpec::Sampler],
                pos_xform: 0,
                learn: Learn::No,
                exact: None,
                mode: None,
                fused: None,
            },
            ps: 0,
            ps_seen: None,
            state: super::super::exec::GfxState { #[cfg(gpu_vulkan)] sample_locs: None, rect: false, colors: [0; 8], blend: [0; 8], masks: [0; 8], depth: 0, topology_class: 0, depth_clamp: 0, fill: 0 },
        };
        let (good, old) = (r(0x1111), r(0x2222));
        // (An older version's line: no rules number.)
        let old_line = gfx_body(&old) + "\n";
        let mark = format!("g- {:016x}\n", recipe_digest(&old));
        assert_eq!(gfx_rules(&old_line), None);
        assert_eq!(gfx_rules(&format_gfx(&good)), Some(crate::gpu::compbench::PREPARATION_RULES));
        // (The digest is the same with and without the rules number: a mark holds for both.)
        assert_eq!(recipe_digest(&parse_gfx(old_line.trim_end().strip_prefix("G ").unwrap()).unwrap()), recipe_digest(&old));
        let store = format_gfx(&good) + &old_line;
        assert!(dead_recipes(&store).is_empty());
        let marked = store.clone() + &mark;
        assert_eq!(dead_recipes(&marked), [recipe_digest(&old)].into_iter().collect());
        // (Learned again after its mark, by a session whose analysis takes it: alive.)
        assert!(dead_recipes(&(marked + &format_gfx(&old))).is_empty());
        // Only a recipe without a rules number is marked; one held with and without counts as numbered.
        assert_eq!(unnumbered_recipes(&store), [recipe_digest(&old)].into_iter().collect());
        assert!(unnumbered_recipes(&(store.clone() + &format_gfx(&old))).is_empty());
        assert_eq!(unfit_verdict(false, true), Unfit::MarkDead);
        assert_eq!(unfit_verdict(false, false), Unfit::TodaysRules, "numbered and unfitting: counted, never marked");
        assert_eq!(unfit_verdict(true, true), Unfit::Fits);
        // (Older versions' readers take a numbered line: the word after the fill mode is passed,
        // as the parser here, unchanged in that part since 2026-12-11, shows.)
        assert!(parse_gfx(format_gfx(&good).trim_end().strip_prefix("G ").unwrap()) == parse_gfx(&gfx_body(&good)[2..]));
    }

    #[test]
    fn graphics_recording_reports_rejected_stages() {
        const NAME: &str = "gpu::precompile::tests::graphics_recording_reports_rejected_stages";
        const CHILD: &str = "PRISM_RECORD_FAILURE_TEST";
        if std::env::var_os(CHILD).is_none() {
            assert!(std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", NAME, "--nocapture"]).env(CHILD, "1").status().unwrap().success());
            return;
        }
        let code = [0xBF81_0000];
        let h = super::super::shaders::hash_words(&code);
        let mut tr = super::super::shaders::translate_code_unkept(&code, h, Spec { stage: rdna::translate::Stage::Vertex, ..Spec::compute([1, 1, 1]) }).unwrap();
        tr.spec.fused_back = 0x100;
        let state = super::super::exec::GfxState { #[cfg(gpu_vulkan)] sample_locs: None, rect: false, colors: [0; 8], blend: [0; 8], masks: [0; 8], depth: 0, topology_class: 0, depth_clamp: 0, fill: 0 };
        learn_gfx((&tr, 0), None, &state);
        tr.spec.fused_back = 0;
        tr.spec.learn = Learn::Tables(Learn::MOST + 1);
        assert!(StageSeen::recorded(&tr, h, None).is_none());
        tr.spec.learn = Learn::No;
        tr.program_hash ^= 1;
        assert!(StageSeen::recorded(&tr, h, None).is_none());
        assert_eq!(GFX_NOT_RECORDED.each_ref().map(|n| n.load(Ordering::Relaxed)), [1, 1, 1]);
        let report = gfx_record_line();
        assert!(report.contains("1 missing fused source") && report.contains("1 stage Specs not round-tripping") && report.contains("1 unknown plan modes"), "{report}");
    }

    #[test]
    fn exact_mesh_recipe_keeps_specs_state_and_link_parts() {
        let mut spec = Spec::compute([128, 1, 1]);
        spec.stage = rdna::translate::Stage::Vertex;
        spec.ngg_mesh = true;
        spec.user_sgprs = 8;
        spec.user_base = 8;
        spec.fused_back = 0x100;
        spec.pos_xform = 5;
        spec.tess = 7;
        let source = super::super::shaders::FusedCode { front: 0x1234, back: 0x5678, offset: 0x100 };
        let mut seen = StageSeen::of(&spec);
        seen.exact = Some(spec.to_words());
        seen.mode = Some(1);
        seen.fused = Some(source);
        let r = GfxRecipe {
            vs: source.hash(), vs_seen: seen, ps: 0, ps_seen: None,
            state: super::super::exec::GfxState { #[cfg(gpu_vulkan)] sample_locs: None, rect: false, colors: [44, 37, 0, 0, 0, 0, 0, 0], blend: [0x4000_0123; 8], masks: [7; 8], depth: 130, topology_class: 0, depth_clamp: 1, fill: 1 },
        };
        let line = format_gfx(&r);
        let parse = |line: &str| parse_gfx(line.trim_end().strip_prefix("G ").unwrap());
        assert!(parse(&line).as_ref() == Some(&r));
        #[cfg(gpu_vulkan)]
        {
            let mut custom = r.clone();
            let mut words = [0;16]; for p in 0..4 { words[p*4] = 0x444cc4cc; }
            custom.state.sample_locs = crate::gpu::sample_locs::Locations::from_words(4,words);
            assert!(parse(&format_gfx(&custom)).as_ref() == Some(&custom), "helper preparation retains the raster pattern");
            assert!(!line.contains("loc="), "legacy standard recipes stay unchanged");
        }

        let mut current = spec.clone();
        super::super::shaders::table_policy_spec(&mut current);
        assert_eq!(gfx_specs(&parse(&line).unwrap(), 0, 0).unwrap().0, current);
        let pixel = Spec { stage: rdna::translate::Stage::Fragment, user_sgprs: 12,
            user_base: 8, barycentric: true, bary_gs: true, pops_interlock: true,
            ..Spec::compute([1, 1, 1]) };
        let mut pixel_seen = StageSeen::of(&pixel);
        pixel_seen.exact = Some(pixel.to_words());
        pixel_seen.mode = Some(0);
        let with_pixel = GfxRecipe { ps: 0x123456, ps_seen: Some(pixel_seen), ..r.clone() };
        let back = parse(&format_gfx(&with_pixel)).unwrap();
        assert!(back == with_pixel);
        let mut current_pixel = pixel;
        super::super::shaders::table_policy_spec(&mut current_pixel);
        assert_eq!(gfx_specs(&back, 0, 0).unwrap().1, Some(current_pixel));
        assert!(parse(&line.replace("z1", "z3")).is_none());
        assert!(parse(&line.replace("/100", "/104")).is_none());
        assert!(parse(&line.replace(&format!("{:016x}", r.vs), "0000000000000001")).is_none());
        let token = format_stage(&r.vs_seen).split_whitespace().find(|t| t.starts_with('q')).unwrap().to_owned();
        let mut damaged = token.clone().into_bytes();
        *damaged.last_mut().unwrap() = if *damaged.last().unwrap() == b'0' { b'1' } else { b'0' };
        assert!(parse(&line.replace(&token, std::str::from_utf8(&damaged).unwrap())).is_none());
        assert!(parse(&line.replace(&token, &token[..token.len() - 1])).is_none());
    }

    /// Each phase is a new process: no decoded programs, translations, or pipeline objects
    /// survive from recording to preparation to the game's first lookup.
    #[cfg(all(gpu_vulkan, unix))]
    #[test]
    #[ignore = "requires Vulkan mesh shaders and pipeline binaries; run under the GPU lock"]
    fn mesh_recipe_prepares_and_hits_after_process_restart() {
        const NAME: &str = "gpu::precompile::tests::mesh_recipe_prepares_and_hits_after_process_restart";
        const PHASE: &str = "PRISM_MESH_RECIPE_PHASE";
        let Ok(phase) = std::env::var(PHASE) else {
            let root = std::env::temp_dir().join(format!("prism-mesh-recipe-{}", std::process::id()));
            std::fs::create_dir_all(&root).unwrap();
            for phase in ["record", "prepare", "lookup"] {
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--ignored", "--exact", NAME, "--nocapture", "--test-threads=1"])
                    .env(PHASE, phase).env("PRISM_MESH_RECIPE_ROOT", &root)
                    .env("DS_PIPELINE_BINARIES", "1").env("DS_PB_WARM_MIB", "0")
                    .status().unwrap();
                assert!(status.success(), "mesh recipe phase {phase} failed; store {}", root.display());
            }
            std::fs::remove_dir_all(root).unwrap();
            return;
        };
        let root = std::path::PathBuf::from(std::env::var_os("PRISM_MESH_RECIPE_ROOT").unwrap());
        crate::hle::kernel::time::init();
        set_store(root.join("shader-specs.txt"));
        super::super::pcache::set_dir(root.join("pipelines"));
        super::super::trcache::set_dir(root.join("translations"));
        super::super::vk::init().unwrap();
        assert!(super::super::hal::caps().mesh_shader, "mesh shader support is required");
        if phase == "record" {
            let front = [0xBE80_2006, 0xBF81_0000];
            let back = [0xBEFC03FF, 0x00001003, 0xBF900009, 0xF8000941, 0, 0xF80008CF, 0x03020100, 0xBF810000];
            let source = super::super::shaders::FusedCode { front: super::super::shaders::hash_words(&front), back: super::super::shaders::hash_words(&back), offset: 0x100 };
            let mut spec = Spec::compute([rdna::translate::mesh::NGG_THREADS, 1, 1]);
            spec.stage = rdna::translate::Stage::Vertex;
            spec.user_sgprs = 8;
            spec.user_base = 8;
            spec.ngg_mesh = true;
            spec.fused_back = 0x100;
            spec.wave_sg64 = super::super::hal::translation().wave64_compute;
            let tr = super::super::shaders::translate_fused_for_spec(&front, &back, source, spec.clone(), Some(0)).unwrap();
            // Compare with the unchanged link/analyze/translate path on this very shader.
            let f = rdna::decode_program(&front).unwrap();
            let b = rdna::decode_program(&back).unwrap();
            let mut linked = rdna::pcflow::link_decoded(rdna::pcflow::front_half(&f), &[(0x100, &b[..])]).unwrap();
            rdna::pcflow::branch_to_back_half(&mut linked, 0x100);
            let plan = rdna::analysis::analyze_opts(&linked, 8, 8, rdna::analysis::GpuLoads::Cpu, super::super::shaders::gpu_lengths());
            let reference = rdna::translate::translate(&linked, &plan, &tr.spec).unwrap();
            assert_eq!(&*tr.spirv(), &reference.spirv);
            let recipe = GfxRecipe {
                vs: source.hash(), vs_seen: StageSeen::recorded(&tr, source.hash(), Some(source)).unwrap(), ps: 0, ps_seen: None,
                state: super::super::exec::GfxState { #[cfg(gpu_vulkan)] sample_locs: None, rect: false, colors: [0; 8], blend: [0; 8], masks: [0; 8], depth: 0, topology_class: 0, depth_clamp: 0, fill: 0 },
            };
            append_line(&format_gfx(&recipe));
            // A whole recorded row whose stage cannot serve a vertex pipeline.
            let mut unpreparable = recipe.clone();
            let mut invalid_stage = spec.clone();
            invalid_stage.stage = rdna::translate::Stage::Compute;
            unpreparable.vs_seen.exact = Some(invalid_stage.to_words());
            append_line(&format_gfx(&unpreparable));
            std::fs::write(root.join("shader-specs.code"), [code_record(&front), code_record(&back)].concat()).unwrap();
            std::fs::write(root.join("expected-key"), tr.key.to_string()).unwrap();
            assert_eq!(super::super::pcache::reuse_report()["source_create_calls"], 0);
        } else {
            load();
            assert_eq!(gfx_learned(|g| g.recipes.len()), 2);
            let (compute, graphics) = learned_work();
            assert!(compute.is_empty());
            assert_eq!(graphics.len(), 2, "fused code parts must be eligible for --precompile-all");
            if phase == "prepare" {
                LIVE_ONLY.store(true, Ordering::Relaxed);
                super::super::compile::preparing_only();
                let outcome = if std::env::var_os("PRISM_PREPARATION_REFERENCE_LIVE_ONLY").is_some() {
                    run_gfx_result(graphics[0].0, false, false)
                } else {
                    prepare_gfx_outcome(graphics[0].0)
                };
                assert_eq!(outcome, super::super::compbench::PreparationOutcome::Built);
                let counts = super::super::compbench::PreparationCounts::default();
                counts.record(outcome);
                assert_eq!(counts.snapshot(), [1, 0, 0, 0]);
                assert!(counts.has_ready());
                assert_eq!(GFX_DONE[3].load(Ordering::Relaxed), 0);
                let report = super::super::pcache::reuse_report();
                println!("mesh recipe prepare: {report}");
                assert_eq!(report["source_create_calls"], 1);
                assert_eq!(report["captured"], 1);
                let marker = root.join("prepared.txt");
                let source = dsconfig::zar::Source::Dir(root.clone());
                assert_eq!(super::super::compbench::precompile_all(&source, 1, None, Some(&marker)), 0);
                let text = std::fs::read_to_string(&marker).unwrap();
                assert!(text.contains("programs = 1 of 2\n"), "{text}");
                assert!(text.contains("graphics_skipped = 1\n"), "{text}");
                assert!(text.contains("graphics_failed = 0\n"), "{text}");
                // Retain only the unpreparable row: strict test mode reports an empty class,
                // yet still publishes an honest marker. Normal players keep a zero status.
                gfx_learned(|g| { g.recipes.retain(|(_, r)| gfx_specs(r, 0, 0).is_none()); });
                unsafe { std::env::set_var("DS_PREPARE_STRICT", "1"); }
                assert_eq!(super::super::compbench::precompile_all(&source, 1, None, Some(&marker)), 2);
                let text = std::fs::read_to_string(&marker).unwrap();
                assert!(text.contains("programs = 0 of 1\n"), "{text}");
                assert!(text.contains("warning = A listed shader class"), "{text}");
            } else {
                assert_eq!(phase, "lookup");
                let r = gfx_learned(|g| g.recipes[0].1.clone());
                let (spec, _) = gfx_specs(&r, 0, 0).unwrap();
                let tr = stored_stage(r.vs, &r.vs_seen, 0, spec).unwrap();
                assert_eq!(tr.key.to_string(), std::fs::read_to_string(root.join("expected-key")).unwrap());
                // Remove the recipe while keeping its binary: a draw loading that binary
                // must learn the missing recipe too, without a source compile.
                *GFX.lock() = Some(GfxLearned::default());
                std::fs::write(root.join("shader-specs.txt"), "").unwrap();
                super::super::shaders::remember_fused(0, r.vs, 0, r.vs_seen.fused.unwrap());
                super::super::exec::draw::replay_gfx_for_test((&tr, 0), None, &r.state).unwrap();
                assert!(super::super::aside::flush(std::time::Duration::from_secs(5)));
                assert_eq!(GFX_RECORDED.load(Ordering::Relaxed), 1, "a stored binary without its recipe must be recorded");
                let line = std::fs::read_to_string(root.join("shader-specs.txt")).unwrap();
                assert!(line.lines().filter_map(|l| l.strip_prefix("G ")).filter_map(parse_gfx).any(|back| back == r));
                let report = super::super::pcache::reuse_report();
                println!("mesh recipe lookup: {report}");
                assert_eq!(report["binary_hits"], 1);
                assert_eq!(report["source_create_calls"], 0);
            }
        }
        super::super::trcache::flush();
    }

    #[test]
    fn graphics_lines_round_trip() {
        let stage = |ps: bool| StageSeen {
            user_sgprs: 12,
            wave64: !ps,
            base_instance: (!ps).then_some(11),
            ps_input_addr: if ps { 0x2 } else { 0 },
            ps_inputs: if ps { vec![PsInput { param: 0, flat: false, default: None, custom: false }, PsInput { param: 3, flat: true, default: Some(2), custom: false }] } else { Vec::new() },
            mrt: std::array::from_fn(|k| MrtSpec { export_format: if ps && k < 2 { 9 } else { 0 }, class: if k == 1 { 2 } else { 0 }, swizzle: 0 }),
            early_tests: ps,
            early_ok: ps,
            depth_side: rdna::translate::DepthSide::of(2 * ps as u32),
            lod_measure: ps,
            resources: vec![ResSpec::Buffer { format: 0, dst_sel: 0 }, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false, order: if ps { 0x2E4 } else { 0 } }, ResSpec::Sampler],
            pos_xform: if ps { 0 } else { 5 },
            learn: if ps { Learn::Pools(0) } else { Learn::No },
            exact: None,
            mode: None,
            fused: None,
        };
        let r = GfxRecipe {
            vs: 0x1111,
            vs_seen: stage(false),
            ps: 0x2222,
            ps_seen: Some(stage(true)),
            state: super::super::exec::GfxState { #[cfg(gpu_vulkan)] sample_locs: None, rect: true, colors: [44, 37, 0, 0, 0, 0, 0, 0], blend: [0x4000_0123, 0, 0, 0, 0, 0, 0, 0], masks: [15, 7, 0, 0, 0, 0, 0, 0], depth: 130, topology_class: 2, depth_clamp: 1, fill: 1 },
        };
        let line = format_gfx(&r);
        let back = parse_gfx(line.trim_end().strip_prefix("G ").unwrap()).unwrap();
        assert!(back == r);
        let mut nops = r.clone();
        nops.ps = 0;
        nops.ps_seen = None;
        let line = format_gfx(&nops);
        assert!(parse_gfx(line.trim_end().strip_prefix("G ").unwrap()).unwrap() == nops);
    }
}

/// `--translation-corpus <file>`: the golden translation check of the reorganisation (ARCH-SPEC
/// M0, tier A4). Every learned compute spec and graphics recipe whose code the store keeps is
/// translated afresh (`shaders::translate_code_unkept`: no translation store, no pipeline), one
/// line each, sorted:
/// `c <code hash> <spec digest> <SPIR-V hash>` and
/// `g <vs hash> <ps hash> <specs digest> <vs SPIR-V hash> <ps SPIR-V hash or ->`;
/// a translation that fails gives `ERR:<reason>` in place of its hash. Two builds' files differ
/// exactly where their translations do (same device: specs depend on its features). Returns the
/// process's exit code.
pub(crate) fn translation_corpus(out: &std::path::Path) -> i32 {
    load();
    // (A stable digest: the spec's fields as written, FNV-1a.)
    let fnv = |s: &str| s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |a, b| (a ^ b as u64).wrapping_mul(0x100_0000_01b3));
    let t0 = std::time::Instant::now();
    let workers = corpus_workers();
    crate::info!("translation corpus: {workers} translation workers (DS_CORPUS_WORKERS)");
    let mut batch = CorpusBatch::new(workers);
    let hashes: Vec<u64> = learned(|m| m.keys().copied().collect());
    for h in hashes {
        let Some(code) = code_of(h) else {
            batch.push(CorpusJob::Ready(format!("c {h:016x} - ERR:no_code")));
            continue;
        };
        let specs = keyed_learned_specs(h, &code, 0);
        if specs.is_empty() {
            batch.push(CorpusJob::Ready(format!("c {h:016x} - ERR:no_spec")));
        }
        for spec in specs {
            batch.push(CorpusJob::Compute { h, digest: fnv(&format!("{spec:?}")), code: code.clone(), spec });
        }
    }
    let mut lines = batch.finish();
    let n_compute = lines.len();
    let mut batch = CorpusBatch::new(workers);
    let recipes: Vec<GfxRecipe> = gfx_learned(|g| g.recipes.iter().map(|e| e.1.clone()).collect());
    for r in &recipes {
        let recipe_digest = fnv(&(gfx_body(r) + "\n"));
        let Some(vs_code) = code_of(r.vs) else {
            batch.push(CorpusJob::Ready(format!("g {:016x} {:016x} {recipe_digest:016x} ERR:no_vs_code -", r.vs, r.ps)));
            continue;
        };
        let ps_code = if r.ps == 0 { None } else { code_of(r.ps) };
        if r.ps != 0 && ps_code.is_none() {
            batch.push(CorpusJob::Ready(format!("g {:016x} {:016x} {recipe_digest:016x} - ERR:no_ps_code", r.vs, r.ps)));
            continue;
        }
        let Some((vs_spec, ps_spec)) = gfx_specs(r, 0, 0) else {
            batch.push(CorpusJob::Ready(format!("g {:016x} {:016x} {recipe_digest:016x} ERR:no_spec -", r.vs, r.ps)));
            continue;
        };
        let digest = fnv(&format!("{vs_spec:?}|{ps_spec:?}|{:?}", r.state));
        batch.push(CorpusJob::Graphics {
            vs: r.vs, ps: r.ps, digest, vs_code, vs_spec,
            pixel: ps_spec.zip(ps_code),
        });
    }
    lines.extend(batch.finish());
    lines.sort_unstable();
    lines.dedup();
    let errors = lines.iter().filter(|l| l.contains("ERR:")).count();
    if lines.is_empty() || errors == lines.len() {
        crate::error!("translation corpus: no successful translations");
        return 1;
    }
    let mut text = lines.join("\n");
    text.push('\n');
    if let Err(e) = std::fs::write(out, text) {
        crate::error!("translation corpus: {}: {e}", out.display());
        return 1;
    }
    crate::info!(
        "translation corpus: {} lines ({n_compute} compute specs, {} graphics recipes; {errors} failed translations) in {:.1} s -> {}",
        lines.len(),
        lines.len() - n_compute.min(lines.len()),
        t0.elapsed().as_secs_f64(),
        out.display()
    );
    0
}
/// The diagnostic defaults to serial until a caller opts into parallel translation. Bound the
/// number of simultaneous translators by available CPUs, free memory and an eight-worker cap.
fn corpus_workers() -> usize {
    let requested = std::env::var("DS_CORPUS_WORKERS").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(1).max(1);
    bounded_translation_workers(requested)
}

fn bounded_translation_workers(requested: usize) -> usize {
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let memory = std::fs::read_to_string("/proc/meminfo").ok().and_then(|text| {
        text.lines().find_map(|line| line.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse::<usize>().ok()
    });
    // Leave four GiB available and budget one GiB per translator. Unknown memory means serial.
    let memory_workers = memory.map_or(1, |kb| (kb.saturating_sub(4 << 20) >> 20).max(1));
    requested.min(cpus).min(memory_workers).min(8)
}

enum CorpusJob {
    Ready(String),
    Compute { h: u64, digest: u64, code: std::sync::Arc<Vec<u32>>, spec: Spec },
    Graphics {
        vs: u64, ps: u64, digest: u64, vs_code: std::sync::Arc<Vec<u32>>, vs_spec: Spec,
        pixel: Option<(Spec, std::sync::Arc<Vec<u32>>)>,
    },
}

impl CorpusJob {
    fn execute(self) -> String {
        let tr = |code: &[u32], h: u64, spec: Spec| match super::shaders::translate_code_unkept(code, h, spec) {
            Ok(t) => format!("{:016x}", super::shaders::hash_words(&t.spirv())),
            Err(e) => format!("ERR:{}", e.split_whitespace().collect::<Vec<_>>().join("_")),
        };
        match self {
            Self::Ready(line) => line,
            Self::Compute { h, digest, code, spec } => format!("c {h:016x} {digest:016x} {}", tr(&code, h, spec)),
            Self::Graphics { vs, ps, digest, vs_code, vs_spec, pixel } => {
                let v = tr(&vs_code, vs, vs_spec);
                let p = pixel.map_or_else(|| "-".into(), |(s, c)| tr(&c, ps, s));
                format!("g {vs:016x} {ps:016x} {digest:016x} {v} {p}")
            }
        }
    }
}

/// Serial mode translates as each spec is enumerated, preserving the original ordering of
/// diagnostics and translation. Parallel mode retains only immutable code handles and specs.
struct CorpusBatch {
    workers: usize,
    jobs: Vec<CorpusJob>,
    lines: Vec<String>,
}

impl CorpusBatch {
    fn new(workers: usize) -> Self { Self { workers, jobs: Vec::new(), lines: Vec::new() } }
    fn push(&mut self, job: CorpusJob) {
        if self.workers == 1 { self.lines.push(job.execute()); }
        else { self.jobs.push(job); }
    }
    fn finish(self) -> Vec<String> {
        if self.workers == 1 { self.lines }
        else { run_corpus_jobs(self.jobs, self.workers) }
    }
}

/// Use a short queue lock only to claim the next job. Translation and result collection
/// are worker-local; the caller sorts and deduplicates the final corpus exactly as before.
fn run_corpus_jobs(jobs: Vec<CorpusJob>, workers: usize) -> Vec<String> {
    let workers = workers.min(jobs.len());
    if workers <= 1 {
        return jobs.into_iter().map(CorpusJob::execute).collect();
    }
    let queue = Mutex::new(jobs.into_iter());
    let worker = || {
        let mut lines = Vec::new();
        loop {
            let next = queue.lock().next();
            let Some(job) = next else { return lines; };
            lines.push(job.execute());
        }
    };
    std::thread::scope(|scope| {
        let threads = (1..workers).map(|_| std::thread::Builder::new().stack_size(8 << 20).spawn_scoped(scope, &worker).expect("spawn corpus translation worker")).collect::<Vec<_>>();
        let mut lines = worker();
        for thread in threads {
            lines.extend(thread.join().expect("corpus translation worker panicked"));
        }
        lines
    })
}

#[cfg(test)]
mod corpus_tests {
    use super::*;

    #[test]
    fn parallel_corpus_keeps_every_result_for_final_sort_and_dedup() {
        let run = |workers| {
            let mut batch = CorpusBatch::new(workers);
            for i in (0..100).rev() { batch.push(CorpusJob::Ready(format!("c {}", i % 37))); }
            let mut lines = batch.finish();
            assert_eq!(lines.len(), 100);
            lines.sort_unstable();
            lines.dedup();
            lines
        };
        let serial = run(1);
        assert_eq!(serial.len(), 37);
        assert_eq!(run(4), serial);
    }
}

#[cfg(test)]
mod creation_stage_tests {
    use super::*;
    #[test]
    fn exported_program_reenters_graphics_preparation_instead_of_compute_guessing() {
        let addr=0x7fff_1001_0000;
        remember_created(addr,Some(Created{rsrc2:0x9c,local:[64,1,1],modifier:0x8001,registration:None}));
        let code=rdna::decode_program(&[0xf800_00cf,0x0302_0100,0xbf81_0000]).unwrap();
        assert!(graphics_program(addr,&code));
        assert!(current_created(addr).is_none());
        let null=rdna::decode_program(&[0xf800_0890,0,0xbf81_0000]).unwrap();
        assert!(!graphics_program(addr,&null));
    }
    #[test]
    fn graphics_registration_replaces_old_compute_registers() {
        let addr=0x7fff_1000_0000;
        guest_gpu::shader_metadata::register_shader(addr,0,64,Default::default);
        remember_created(addr,Some(Created{rsrc2:0x9c,local:[64,1,1],modifier:0x8001,registration:guest_gpu::shader_metadata::shader_registration(addr)}));
        assert!(created_matches(addr,0x9c,[64,1,1],0x8001));
        guest_gpu::shader_metadata::register_shader(addr,2,128,Default::default);
        assert!(current_created(addr).is_none(),"a new registration must invalidate compute metadata even before its notification");
        remember_created(addr,None);
        assert!(!CREATED.lock().as_ref().unwrap().contains_key(&addr));
        guest_gpu::shader_metadata::register_shader(addr,0,96,Default::default);
        remember_created(addr,Some(Created{rsrc2:4,local:[32,1,1],modifier:0,registration:guest_gpu::shader_metadata::shader_registration(addr)}));
        assert!(created_matches(addr,4,[32,1,1],0));
        assert!(!created_matches(addr,0x9c,[64,1,1],0x8001));
        remember_created(addr,None);
    }
}
