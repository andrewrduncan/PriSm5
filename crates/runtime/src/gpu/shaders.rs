//! Shader front end: program decoding (cached), resolution of descriptors and
//! scalar loads against guest state, specialization and translation to SPIR-V
//! (cached by program contents and specialization).

use super::cp::{Cp, Space};
use super::desc::{Tsharp, Vsharp};
use parking_lot::Mutex;
use rdna::analysis::{GpuLoads, Plan, Prov, Ptr, ResKind};
use rdna::translate::{self, ImageDim, MrtSpec, NumClass, Output, PsInput, ResSpec, Spec, Stage};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

struct Program {
    words: usize,
    /// Its words' (`hash_words`), and the code hash it is known by ([`proven_hash`]).
    raw: u64,
    hash: u64,
    insts: Arc<Vec<rdna::Inst>>,
    /// Its switch's table and what that held when the program was decoded.
    table: Option<(rdna::pcflow::JumpTable, Option<Vec<u32>>)>,
}

static PROGRAMS: Mutex<Option<HashMap<u64, Program>>> = Mutex::new(None);
static PLANS: Mutex<Option<HashMap<u64, Arc<Plan>>>> = Mutex::new(None);
static TRANSLATIONS: Mutex<Option<HashMap<(u64, u64), Arc<Translated>>>> = Mutex::new(None);

/// The plans being made now (`plan_once`), with their maker if it is a precompile thread.
static PLANNING: Mutex<Option<HashMap<u64, Option<isize>>>> = Mutex::new(None);
static PLANNED: parking_lot::Condvar = parking_lot::Condvar::new();

/// The plan `key` of `PLANS`, made by `make` when it is not there: by one thread, the others that
/// want it meanwhile wait for it. (Several preparations of a new program start together; each
/// analysed it, for up to half a second: 26 to 41 of the ~280 large programs of GTA VI's opening.)
/// `make` takes no lock. A waiter raises a precompile thread making it (`precompile::boost`), as
/// for pipelines: it runs at the lowest priority.
fn plan_once(key: u64, make: impl FnOnce() -> Plan) -> Arc<Plan> {
    struct Making(u64);
    impl Drop for Making {
        fn drop(&mut self) {
            if let Some(m) = PLANNING.lock().as_mut() {
                m.remove(&self.0);
            }
            PLANNED.notify_all();
        }
    }
    let mut g = PLANNING.lock();
    loop {
        // (With `PLANNING` held: a plan is kept before its maker leaves the set.)
        if let Some(p) = PLANS.lock().as_ref().and_then(|m| m.get(&key).cloned()) {
            return p;
        }
        match g.get_or_insert_with(HashMap::new).entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(super::precompile::boostable_thread());
                break;
            }
            std::collections::hash_map::Entry::Occupied(o) => {
                if let Some(h) = *o.get() {
                    super::precompile::boost(h);
                }
            }
        }
        PLANNED.wait(&mut g);
    }
    drop(g);
    let _making = Making(key);
    let p = Arc::new(make());
    if !p.flats.is_empty() {
        // (Before the plan itself: who finds that one finds this one.)
        FLAT_PLANS.lock().get_or_insert_with(HashMap::new).insert(key, p.clone());
        FLAT_PLANS_N.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    PLANS.lock().get_or_insert_with(HashMap::new).insert(key, p.clone());
    p
}

#[cfg(test)]
#[test]
fn a_plan_is_made_once() {
    use std::sync::atomic::{AtomicU32, Ordering};
    // (A key no program has in the tests.)
    const KEY: u64 = 0x9137_0000_0000_0001;
    let made = AtomicU32::new(0);
    let make = || {
        made.fetch_add(1, Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(30));
        Plan::default()
    };
    let plans: Vec<Arc<Plan>> = std::thread::scope(|s| (0..4).map(|_| s.spawn(|| plan_once(KEY, make))).collect::<Vec<_>>().into_iter().map(|t| t.join().unwrap()).collect());
    assert_eq!(made.load(Ordering::Relaxed), 1);
    assert!(plans.iter().all(|p| Arc::ptr_eq(p, &plans[0])));
    // One that fails leaves the next to make it.
    assert!(std::panic::catch_unwind(|| plan_once(KEY + 1, || panic!("a test's"))).is_err());
    plan_once(KEY + 1, Plan::default);
}
/// Translations at least this large are logged with their program saved
/// (`prepare`), once per program address.
const BIG_SPIRV_WORDS: usize = 40_000;
static BIG_SPIRV_SEEN: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
thread_local! {
    /// Vertex stages prepared inside `with_base_instance`: the user-data
    /// word that receives the draw's start instance on the GPU.
    static BASE_INSTANCE: std::cell::Cell<Option<u16>> = const { std::cell::Cell::new(None) };
    /// Vertex stages prepared inside `without_mesh`: never a mesh stage (`Spec::ngg_mesh` is
    /// for point-list draws).
    static NO_MESH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Stages prepared for a pass of a tessellated draw (`with_tess_pass`): `Spec::tess`.
    static TESS_PASS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Its parameters, for a pass that takes them appended to its data (`Tess::appended`).
    static TESS_PARAMS: std::cell::Cell<[u32; 8]> = const { std::cell::Cell::new([0; 8]) };
    /// Vertex stages prepared inside `with_triangles`: a mesh stage of triangle subgroups.
    static TRI_MESH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Vertex stages prepared inside `with_merged_lines`: a mesh stage of a geometry program that is
    /// one piece (`translate::MERGED`).
    static MERGED_LINES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `makes_primitives` by program, as `CULLS`.
    static MAKES: std::cell::RefCell<HashMap<u64, (u64, bool)>> = std::cell::RefCell::new(HashMap::new());
    /// `culls_primitives` by program: its code's hash and the answer.
    static CULLS: std::cell::RefCell<HashMap<u64, (u64, bool)>> = std::cell::RefCell::new(HashMap::new());
    /// Draw stages prepared while a `BatchedDraw` guard is held: translated
    /// batched (`Spec::batched`, buffers by device address).
    static BATCHED_DRAW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Batched draw stages prepared while a `GpuDrawMasks` guard is held:
    /// their GPU-resolved loads and buffers (`Spec::gpu_loads`, `gpu_res`;
    /// vertex stage, pixel stage).
    static GPU_DRAW_MASKS: std::cell::Cell<Option<[(u64, u64); 2]>> = const { std::cell::Cell::new(None) };
}

/// While held, the batched draw stages this thread prepares resolve the
/// given loads and buffers on the GPU (a GPU-resolved pair, `gpures`).
pub struct GpuDrawMasks(bool);

pub fn gpu_draw_masks(m: Option<[(u64, u64); 2]>) -> GpuDrawMasks {
    if m.is_some() {
        GPU_DRAW_MASKS.with(|c| c.set(m));
    }
    GpuDrawMasks(m.is_some())
}

impl Drop for GpuDrawMasks {
    fn drop(&mut self) {
        if self.0 {
            GPU_DRAW_MASKS.with(|c| c.set(None));
        }
    }
}

/// Resources of program `addr` with code `code_hash` read through the page table for going on
/// past a hole in the guest's mappings (`holes`): none without a page table.
fn holes_now(addr: u64, code_hash: u64) -> u64 {
    if super::pagetable::address() == 0 { 0 } else { super::holes::bits(addr, code_hash) }
}

/// The hole bits a stage's specialization is about to be made with, and the notes count read
/// before them (a note made meanwhile is seen at the record's next use, `holes_hold`).
fn holes_seen(addr: u64, code_hash: u64) -> (u64, std::cell::Cell<u64>) {
    let n = super::holes::notes();
    (holes_now(addr, code_hash), std::cell::Cell::new(n))
}

/// Whether a record made with `kept` (`holes_seen`) holds for its program still: no note since,
/// or none that changed its bits. (Only the program a note is about is prepared again.)
/// (Asked of every record kept by address: so a switch's table is looked at here too.)
pub(super) fn holes_hold(kept: &(u64, std::cell::Cell<u64>), addr: u64, code_hash: u64) -> bool {
    if !switch_holds(addr, code_hash) {
        return false;
    }
    let n = super::holes::notes();
    if kept.1.get() == n {
        return true;
    }
    let same = holes_now(addr, code_hash) == kept.0;
    if same {
        kept.1.set(n);
    }
    same
}

/// Whether a stage prepared ahead lacks bits noted for its program since (`ahead::take`).
pub(super) fn holes_lacking(p: &Prepared) -> bool {
    let fits = super::holes::fitting(p.found.tr.plan.resources.iter().map(super::holes::fits));
    holes_now(p.addr, p.code_hash) & fits & !p.found.tr.spec.gpu_res != 0
}

/// The GPU-resolved masks of a batched draw stage being prepared (0:
/// vertex, 1: pixel), when the page table exists.
fn gpu_draw_masks_now(stage: usize) -> Option<(u64, u64)> {
    let m = GPU_DRAW_MASKS.with(|c| c.get())?;
    (super::pagetable::address() != 0).then_some(m[stage])
}

/// While held, the draw stages this thread prepares are translated batched
/// (a batched draw run, `exec::draw`); cleared when dropped.
pub struct BatchedDraw(bool);

pub fn batched_draw(on: bool) -> BatchedDraw {
    if on {
        BATCHED_DRAW.with(|c| c.set(true));
    }
    BatchedDraw(on)
}

impl Drop for BatchedDraw {
    fn drop(&mut self) {
        if self.0 {
            BATCHED_DRAW.with(|c| c.set(false));
        }
    }
}

fn batched_draw_now() -> bool {
    BATCHED_DRAW.with(|c| c.get())
}

/// Runs `f` with the vertex stages it prepares never made mesh stages: a primitive shader making
/// its own primitives drawn other than as a point list (`Spec::ngg_mesh` takes the console's
/// point subgroups only) stays a vertex stage.
pub fn without_mesh<T>(f: impl FnOnce() -> T) -> T {
    NO_MESH.with(|c| c.set(true));
    let r = f();
    NO_MESH.with(|c| c.set(false));
    r
}

/// Runs `f` with the primitive shaders it prepares made mesh stages of triangle subgroups
/// (`rdna::translate::mesh::NGG_TRI_THREADS`): a triangle draw of a program that culls.
pub fn with_triangles<T>(f: impl FnOnce() -> T) -> T {
    TRI_MESH.with(|c| c.set(true));
    let r = f();
    TRI_MESH.with(|c| c.set(false));
    r
}

/// Runs `f` with the primitive shaders it prepares made mesh stages of a geometry stage in one
/// program ([`merged_lines`]).
pub fn with_merged_lines<T>(f: impl FnOnce() -> T) -> T {
    MERGED_LINES.with(|c| c.set(true));
    let r = f();
    MERGED_LINES.with(|c| c.set(false));
    r
}

/// Whether a draw of primitive type `prim` is a line list through a geometry stage whose halves
/// are one program, which makes its own primitives of the lines. (Jak and Daxter: The Lost
/// Frontier: a PSP's sprites, two corners each. As a vertex stage nothing of them was drawn.)
/// Other topologies of such programs keep their routes (`draws_fused`, `culls_primitives`).
pub fn merged_lines<R: RegRead + ?Sized>(cp: &R, prim: u32) -> bool {
    if prim & 0x3F != 2 || !geometry_stage(cp.ctx(VGT_SHADER_STAGES_EN)) || cp.ctx(0x28B90) & 1 != 0 || fused_pair(cp).is_some() {
        return false;
    }
    let addr = ngg_addr_of(cp);
    let Ok((insts, hash)) = program_local(addr) else { return false };
    MAKES.with(|c| {
        let mut c = c.borrow_mut();
        match c.get(&addr) {
            Some(&(h, v)) if h == hash => v,
            _ => {
                let v = rdna::translate::mesh::makes_primitives(&insts);
                c.insert(addr, (hash, v));
                v
            }
        }
    })
}

/// Whether triangle draws of the primitive shader at `addr` run as mesh stages: it culls its
/// draw's primitives through LDS, which a vertex stage can't (one vertex at a time, it has no
/// primitive, no other lane and no LDS). On Metal; elsewhere with `DS_NGG_TRIS=1` (`=0`: off).
pub fn culls_primitives(addr: u64) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("DS_NGG_TRIS").map_or(cfg!(gpu_metal), |v| v != "0"));
    if !on || !crate::gpu::hal::caps().mesh_shader {
        return false;
    }
    let Ok((insts, hash)) = program_local(addr) else { return false };
    CULLS.with(|c| {
        let mut c = c.borrow_mut();
        match c.get(&addr) {
            Some(&(h, v)) if h == hash => v,
            _ => {
                let v = rdna::translate::mesh::culls_primitives(&insts);
                c.insert(addr, (hash, v));
                v
            }
        }
    })
}

thread_local! {
    /// `counts_lanes`'s answers by the program's code hash and whether its waves have 64 lanes.
    static COUNTS: std::cell::RefCell<prism_util::fx::Map<(u64, bool), bool>> = std::cell::RefCell::new(Default::default());
}

/// Whether the primitive program `insts` counts its wave's lanes (`rdna::translate::mesh`). That
/// looks through the whole program for what reads its masks, and a specialization is made at every
/// draw that has no template (one whose arguments the GPU writes): so it is remembered.
fn counts_lanes(insts: &[rdna::Inst], code_hash: u64, wave64: bool) -> bool {
    COUNTS.with(|c| *c.borrow_mut().entry((code_hash, wave64)).or_insert_with(|| rdna::translate::mesh::counts_lanes(insts, wave64)))
}

thread_local! {
    /// `base_vertex_added`'s answers: program address -> (its code's hash, slot, answer).
    static BASE_ADDED: std::cell::RefCell<prism_util::fx::Map<u64, (u64, u32, bool)>> = std::cell::RefCell::new(Default::default());
}

/// Whether the vertex program at `addr` only adds its base-vertex word (user-data word `slot`) to
/// its vertex index (`rdna::basevertex::added_only`). One that can't be read counts as doing so.
pub fn base_vertex_added(addr: u64, slot: u32) -> bool {
    let Ok((insts, hash)) = program_local(addr) else { return true };
    BASE_ADDED.with(|c| {
        let mut c = c.borrow_mut();
        match c.get(&addr) {
            Some(&(h, s, v)) if (h, s) == (hash, slot) => v,
            _ => {
                // (A primitive shader's user data starts at s8.)
                let v = rdna::basevertex::added_only(&insts, 8 + slot as u16);
                c.insert(addr, (hash, slot, v));
                if !v {
                    static SEEN: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
                    if SEEN.lock().get_or_insert_with(Default::default).insert(addr) {
                        crate::info!("gpu: vertex program {addr:#x} does more with its base-vertex word (user-data slot {slot}) than add it to its index: its draws get it in the register");
                    }
                }
                v
            }
        }
    })
}

/// Runs `f` with the vertex stages it prepares taking user-data word `slot`
/// from the draw's start instance on the GPU (`Spec::base_instance_sgpr`:
/// indexed indirect draws whose arguments the GPU reads).
pub fn with_base_instance<T>(slot: u16, f: impl FnOnce() -> T) -> T {
    BASE_INSTANCE.with(|c| c.set(Some(slot)));
    let r = f();
    BASE_INSTANCE.with(|c| c.set(None));
    r
}

/// Whether anything of the stage resolved on the CPU (descriptors, scalar
/// loads and their pointers) depends on user-data word `slot`: then its
/// value must be known when the draw is recorded.
pub fn uses_user_word(p: &Prepared, slot: u16) -> bool {
    user_deps(&p.tr.plan) & (1u32 << slot.min(31)) != 0
}

/// NGG programs whose CPU-resolved inputs depend on the start-instance
/// word: their indirect draws read their arguments on the CPU.
static CPU_ARGS_PROGRAMS: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
static CPU_ARGS_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn note_cpu_args_program(addr: u64) {
    if CPU_ARGS_PROGRAMS.lock().get_or_insert_with(Default::default).insert(addr) {
        crate::info!("gpu: vertex program {addr:#x} resolves inputs from its start-instance word on the CPU: its indirect draws read their arguments there");
    }
    CPU_ARGS_ANY.store(true, std::sync::atomic::Ordering::Release);
}

pub fn cpu_args_program(addr: u64) -> bool {
    CPU_ARGS_ANY.load(std::sync::atomic::Ordering::Acquire) && CPU_ARGS_PROGRAMS.lock().as_ref().is_some_and(|s| s.contains(&addr))
}

thread_local! {
    /// Set while `without_gpu_chains` runs.
    static NO_GPU_CHAINS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with the compute preparations it makes resolving every chain on
/// the CPU, a GPU-resolved program's included (front end 2: a command whose
/// per-item chains it cannot take on the GPU, `exec::fe2_gpu_ranges`).
pub fn without_gpu_chains<T>(f: impl FnOnce() -> T) -> T {
    NO_GPU_CHAINS.with(|c| c.set(true));
    let r = f();
    NO_GPU_CHAINS.with(|c| c.set(false));
    r
}

thread_local! {
    /// Set while `with_lod_stats` runs.
    static LOD_MEASURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with the pixel stages it prepares keeping their LOD statistics
/// where the depth tests stay after the shader (a draw measuring in
/// rotation, `tune lod_late` >= 2: `lodstats::rotate`).
pub fn with_lod_stats<T>(f: impl FnOnce() -> T) -> T {
    LOD_MEASURE.with(|c| c.set(true));
    let r = f();
    LOD_MEASURE.with(|c| c.set(false));
    r
}

/// Whether the LOD statistics of pixel programs whose depth tests stay
/// after the shader are decided per draw (`tune lod_late` N >= 2, or 1 with
/// `lod_skip`): their stages are prepared without them, and a draw that
/// measures prepares its pixel stage again with them (`lodstats::rotate`).
pub fn lod_per_draw() -> bool {
    matches!(super::tune::lod_stats(), 3 | 4) && match super::tune::lod_late() {
        0 => false,
        1 => super::tune::lod_skip(),
        _ => true,
    }
}

/// Whether a pixel program whose depth tests stay after the shader keeps
/// its LOD statistics (`tune lod_late`; `measure`: batched, or a draw
/// measuring, `lod_per_draw`).
fn late_stats(measure: bool) -> bool {
    match super::tune::lod_late() {
        0 => false,
        _ if lod_per_draw() => measure,
        _ => true,
    }
}

/// Whether `p` is a pixel stage prepared without the LOD statistics its
/// draws measure when they bind counted textures (`lod_per_draw`): a
/// program whose depth tests stay after the shader, not batched (a batched
/// run's draws' textures are not all known to the CPU: its stages keep
/// them).
pub fn lod_rotated(p: &Prepared) -> bool {
    let s = &p.tr.spec;
    s.stage == Stage::Fragment && !s.lod_stats && !s.batched && !s.early_tests && !s.early_ok && lod_per_draw()
}

/// Whether compute programs' LOD statistics are decided per dispatch
/// (`tune lod_cs` >= 2 with the measured statistics on): their stages are
/// prepared without them, and a dispatch that measures prepares its stage
/// again with them (`lodstats::rotate`).
pub fn cs_lod_rotation() -> bool {
    matches!(super::tune::lod_stats(), 3 | 4) && super::tune::lod_cs() >= 2
}

/// `DS_LOD_CS_WAIT=1`: a dispatch's LOD-measuring variant made where the dispatch stands when it
/// is missing, and the shader preparation making them all (before 2026-12-01). Else it measures
/// once its pipeline is made, made meanwhile in the background (`compile::submit_optional`; the
/// dispatch carries its textures' recent measurements until then), so no dispatch waits for one
/// and the preparation leaves them out (4,116 of its 13,529 compute pipelines on 2026-11-23:
/// docs/SHADERS.md P2, from the `shader-prep` branch).
pub fn lod_cs_wait() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_LOD_CS_WAIT").ok().as_deref() == Some("1"))
}

/// Whether `p` is a compute stage prepared without the LOD statistics its
/// dispatches measure when they bind counted textures (`cs_lod_rotation`).
pub fn cs_lod_rotated(p: &Prepared) -> bool {
    let s = &p.tr.spec;
    s.stage == Stage::Compute && !s.lod_stats && !s.batched && cs_lod_rotation()
}

thread_local! {
    /// This thread's view of the shared caches (entries never change once
    /// made), so that every command does not take their locks: programs by
    /// address with the shader registrations count at which they were last
    /// confirmed and the address's registration number (validating them by
    /// hashing their code took a few microseconds per command), plans, and
    /// translations.
    /// Per-thread handles (`Rc`) on the shared programs and plans: a
    /// preparation clones the handle, not the shared reference count the
    /// recording threads all touch (only a new preparation keeps a shared
    /// clone).
    static LOCAL_PROGRAMS: std::cell::RefCell<super::fx::Map<u64, (u64, u64, Arc<Local<Vec<rdna::Inst>>>, u64)>> = std::cell::RefCell::new(super::fx::Map::default());
    static LOCAL_PLANS: std::cell::RefCell<super::fx::Map<u64, std::rc::Rc<Arc<Plan>>>> = std::cell::RefCell::new(super::fx::Map::default());
    /// The reader's sizes in the last full preparation of each plan (ranges
    /// read, words read, pointers loaded): its vectors start at that
    /// capacity instead of doubling from empty (their growth was ~4% of the
    /// graphics command processor's busy samples, run 20261013-143720).
    static READ_HINTS: std::cell::RefCell<super::fx::Map<u64, [u32; 3]>> = std::cell::RefCell::new(super::fx::Map::default());
    static LOCAL_TRANSLATIONS: std::cell::RefCell<super::fx::Map<(u64, u64), Arc<Translated>>> = std::cell::RefCell::new(super::fx::Map::default());
    /// Translations by (plan key, fast hash of the specialization), checked
    /// by comparing the specialization: SipHashing the whole Spec for every
    /// command took about a microsecond per stage.
    static FAST_TRANSLATIONS: std::cell::RefCell<super::fx::Map<(u64, u64), Arc<Local<Translated>>>> = std::cell::RefCell::new(super::fx::Map::default());
    /// Each plan's latest translation on this thread: a preparation whose
    /// specialization equals it skips hashing the specialization (runs of
    /// commands repeat their shaders' specializations).
    static LAST_TRANSLATIONS: std::cell::RefCell<super::fx::Map<u64, Arc<Local<Translated>>>> = std::cell::RefCell::new(super::fx::Map::default());
    /// The vectors of the specializations being built (`spec_vecs`), kept
    /// for the next preparation.
    static SPEC_VECS: std::cell::RefCell<(Vec<PsInput>, Vec<ResSpec>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Empty vectors for a specialization's pixel inputs and resources, with
/// the capacity of earlier ones (`spec_vecs_back`).
fn spec_vecs() -> (Vec<PsInput>, Vec<ResSpec>) {
    SPEC_VECS.with(|v| {
        let (mut a, mut b) = std::mem::take(&mut *v.borrow_mut());
        a.clear();
        b.clear();
        (a, b)
    })
}

fn spec_vecs_back(spec: Spec) {
    SPEC_VECS.with(|v| *v.borrow_mut() = (spec.ps_inputs, spec.resources));
}

/// A recording thread's own handle on a shared program or translation:
/// preparations and their copies clone the handle, whose reference count
/// only its thread touches. (The shared counts are contended: a clone and
/// drop took up to ~100 ns on the development machine's Ryzen 9 5900X with
/// several recording threads, 3 ns uncontended.)
pub struct Local<T>(pub Arc<T>);

impl<T> std::ops::Deref for Local<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

#[derive(Clone)]
pub struct Translated {
    pub program_hash: u64,
    pub binding_facts: super::record_opts::BindingFacts,
    #[cfg(gpu_metal)]
    pub vsharp_candidates: u64,
    pub out: Output,
    pub plan: Arc<Plan>,
    /// Cache key (program hash ^ specialization hash).
    pub key: u64,
    /// Buffer resources targeted by atomic instructions.
    pub atomic_res: Vec<usize>,
    /// Image resources (bit n: resource n) declared R64 for 64-bit image atomics
    /// (`rdna::translate::image_atomic64_res`): bound through an R64 view.
    pub atomic64_res: u64,
    /// Float image resources (bit n: resource n) with 32-bit atomics, declared R32 unsigned
    /// (`rdna::translate::image_atomic_float_res`): bound through an R32_UINT view.
    pub atomic_float_res: u64,
    /// Its 64-bit atomics the device has no instruction for (`rdna::translate::atomic64_fallbacks`:
    /// on buffers, through flat or global memory, on images); counted as they run
    /// (`note_atomic64_run`).
    pub atomic64_fallbacks: [u32; 3],
    /// It may write guest memory that no binding of it lists (`writes_unbound`).
    pub writes_unbound: bool,
    /// The specialization it was made for (program address zero unless
    /// DS_WAVEMASK keys translations by it): the per-thread lookup by a fast
    /// hash compares it.
    pub spec: Spec,
    /// `DS_SPIRV_PACKED`: `out.spirv` deflated (`out.spirv` is then empty), or in the translation
    /// store alone; read through `code`.
    kept: code::Kept,
    /// The SPIR-V's length in words (`out.spirv`'s, or the packed module's).
    spirv_words: usize,
}

impl Translated {
    /// Its length in words.
    pub fn spirv_len(&self) -> usize {
        self.spirv_words
    }

    /// Replaces the module (diagnosis: an external module in its place), kept unpacked.
    pub fn set_spirv(&mut self, words: Vec<u32>) {
        self.spirv_words = words.len();
        self.out.spirv = words;
        self.kept = code::Kept::new(None);
    }
}

/// On by default (`DS_SPIRV_PACKED=0` to opt out): translations keep their SPIR-V deflated,
/// inflated for each pipeline build (the modules held all session were ~650 MB of the heap in
/// play, 2026-12-11; packed, ~200 MB, with no fps or pipeline-build cost). Lossless.
pub(crate) fn spirv_packed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_SPIRV_PACKED").map_or(true, |v| v.trim() != "0"))
}

/// Packed SPIR-V: [modules packed, words before, bytes after, inflations].
pub(crate) static SPIRV_PACK_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
pub(crate) static SPIRV_INFLATES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `out`'s SPIR-V deflated (fast level) and `out.spirv` emptied, when `spirv_packed`.
fn pack_spirv(out: &mut Output) -> Option<Arc<[u8]>> {
    if !spirv_packed() || out.spirv.is_empty() {
        return None;
    }
    let bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    let z: Arc<[u8]> = miniz_oxide::deflate::compress_to_vec(&bytes, 1).into();
    use std::sync::atomic::Ordering::Relaxed;
    SPIRV_PACK_STATS[0].fetch_add(1, Relaxed);
    SPIRV_PACK_STATS[1].fetch_add(out.spirv.len() as u64, Relaxed);
    SPIRV_PACK_STATS[2].fetch_add(z.len() as u64, Relaxed);
    out.spirv = Vec::new();
    Some(z)
}

/// Whether the data-only scalar loads of the program with code hash `code` are read by the shader
/// on the GPU instead of resolved on the CPU when the command is recorded
/// (`rdna::analysis::analyze_opts`): GPU work writing such data (per-view constants, counts) just
/// before then costs the recording thread no wait for it. Programs seen waiting so are
/// (`note_data_wait`); `DS_GPU_DATA_LOADS=1`: all, 0: none.
pub(crate) fn gpu_data_loads(code: u64) -> bool {
    match data_loads_mode() {
        Some(all) => all,
        None => waits_for_data(code),
    }
}

fn data_loads_mode() -> Option<bool> {
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| std::env::var("DS_GPU_DATA_LOADS").ok().map(|v| v == "1"))
}

/// Programs (by code hash) whose recording waited for GPU work that writes data they only load:
/// their data loads are read on the GPU from then on.
static DATA_WAITERS: parking_lot::RwLock<std::collections::BTreeMap<u64, u64>> = parking_lot::RwLock::new(std::collections::BTreeMap::new());
/// How often [`DATA_WAITERS`] has grown; 0: empty.
static DATA_WAITERS_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether `code` is in [`DATA_WAITERS`]. Asked for every stage prepared, while the set grows a few
/// times a session: each thread keeps a copy and takes it again when the set has grown (the shared
/// lock and the tree cost the recorder ~0.16 ms a frame in GTA VI).
fn waits_for_data(code: u64) -> bool {
    thread_local! {
        static OWN: std::cell::RefCell<(u64, std::collections::HashSet<u64, std::hash::BuildHasherDefault<super::fx::FxHasher>>)> = const {
            std::cell::RefCell::new((0, std::collections::HashSet::with_hasher(std::hash::BuildHasherDefault::new())))
        };
    }
    // (Read before the set is: a program added meanwhile is taken at the next question.)
    let now = DATA_WAITERS_GEN.load(std::sync::atomic::Ordering::Acquire);
    now != 0
        && OWN.with(|own| {
            let mut own = own.borrow_mut();
            if own.0 != now {
                own.1 = DATA_WAITERS.read().keys().copied().collect();
                own.0 = now;
            }
            own.1.contains(&code)
        })
}
/// Those of [`DATA_WAITERS`] that waited for words of buffers' V#s: the GPU takes these too
/// (`rdna::analysis::GpuLoads::Vsharps`). `DS_GPU_VSHARPS=1` (off without): their dispatches write
/// where the executor cannot know, so its queue's CPU reads wait for them (`Exec::blind`).
static VSHARP_WAITERS: parking_lot::RwLock<std::collections::BTreeSet<u64>> = parking_lot::RwLock::new(std::collections::BTreeSet::new());

fn gpu_vsharps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_GPU_VSHARPS").is_ok_and(|v| v == "1"))
}

/// Which loads of the program with code hash `code` the GPU reads.
pub(crate) fn gpu_loads(code: u64) -> GpuLoads {
    if !gpu_data_loads(code) {
        GpuLoads::Cpu
    } else if gpu_vsharps() && VSHARP_WAITERS.read().contains(&code) {
        GpuLoads::Vsharps
    } else {
        GpuLoads::Data
    }
}

/// Whether the translation of `p` was made so ([`GpuLoads::Vsharps`]) and stores through such a V#.
pub(crate) fn stores_blind(p: &Prepared) -> bool {
    gpu_vsharps() && gpu_loads(p.code_hash) == GpuLoads::Vsharps && p.tr.plan.resources.iter().any(|r| r.runtime && r.written)
}

/// Whether the program of `p` may take its buffers' V#s on the GPU: a compute program of buffers
/// alone, none used with atomics (`refused`: a loop that waits on what other lanes count could
/// then run without end), with a buffer the CPU resolves from loaded words.
fn vsharps_fit(p: &Prepared) -> bool {
    let plan = &p.tr.plan;
    gpu_vsharps()
        && p.stage == Stage::Compute
        && super::pagetable::address() != 0
        && plan.resources.iter().all(|r| matches!(r.kind, ResKind::Buffer | ResKind::Global) && !r.atomic && !r.picked)
        && plan.loads.len() > plan.load_data.iter().filter(|&&d| d).count()
}

/// Waits for a program's data before it counts as one: a wait now and then costs less than the
/// second translation. (Compute programs only: a draw's pipelines are kept for the next session by
/// specs its plan then would not have.)
const DATA_WAITS: u32 = 8;

/// The recording of `p` waited for GPU work writing [c.0, c.0+c.1), which it read. Counted when
/// only its data loads read it (a descriptor or pointer there is needed on the CPU as before).
pub(crate) fn note_data_wait(p: &Prepared, c: (u64, u64)) {
    let now = gpu_loads(p.code_hash);
    if data_loads_mode().is_some() || now == GpuLoads::Vsharps || now == GpuLoads::Data && !vsharps_fit(p) {
        return;
    }
    let hit = |a: u64, n: u64| a < c.0 + c.1 && c.0 < a + n;
    let plan = &p.tr.plan;
    let mut rd = Reader::new(p.addr);
    let free = if gpu_lengths() { &plan.load_lengths } else { &plan.load_data };
    let data = plan.loads.iter().zip(free).filter(|&(l, &free)| free && rd.ptr(&l.ptr, &p.user).is_some_and(|b| hit(b + l.offset as u64, 4 * l.dwords as u64))).count();
    // (The loads, data or not, that read it.)
    let loads = read_sources(p).iter().filter(|(_, a, n)| hit(*a, *n)).count();
    static WAITS: Mutex<std::collections::BTreeMap<u64, (u32, bool)>> = Mutex::new(std::collections::BTreeMap::new());
    let mut g = WAITS.lock();
    let w = g.entry(p.code_hash).or_default();
    if data == 0 || loads > data {
        if !std::mem::replace(&mut w.1, true) {
            crate::info!("gpu: {:?} shader {:#x} waits for GPU-written descriptors or pointers at {:#x}+{:#x} ({data} data loads of {loads} reads)", p.stage, p.addr, c.0, c.1);
        }
        if !vsharps_fit(p) {
            return;
        }
        w.0 += 1;
        if w.0 < DATA_WAITS {
            return;
        }
        drop(g);
        // (The set first: whoever finds the program in the map finds it here too.)
        if VSHARP_WAITERS.write().insert(p.code_hash) {
            DATA_WAITERS.write().insert(p.code_hash, p.addr);
            DATA_WAITERS_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
            BATCH_GEN.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            crate::info!("gpu: {:?} shader {:#x} waited {DATA_WAITS} times for V#s GPU work writes ({:#x}+{:#x}): the GPU takes them from now on", p.stage, p.addr, c.0, c.1);
        }
        return;
    }
    w.0 += 1;
    if w.0 < DATA_WAITS {
        return;
    }
    drop(g);
    if DATA_WAITERS.write().insert(p.code_hash, p.addr).is_none() {
        DATA_WAITERS_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        // (The templates and memos hold plans from before.)
        BATCH_GEN.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        crate::info!("gpu: {:?} shader {:#x} waited {DATA_WAITS} times for data GPU work writes ({:#x}+{:#x}): the GPU reads its data loads from now on", p.stage, p.addr, c.0, c.1);
    }
}

/// Salt of the plan keys (and so of the translation cache) of the program with code hash `code` for
/// `gpu_data_loads`: the two kinds of plan translate to different programs.
pub(crate) fn plan_mode(code: u64) -> u64 {
    salt_of(gpu_loads(code))
}

fn salt_of(how: GpuLoads) -> u64 {
    match how {
        GpuLoads::Cpu => 0,
        GpuLoads::Data => loads_salt(),
        GpuLoads::Vsharps => loads_salt().rotate_left(17),
    }
}

/// (Another with `gpu_lengths`: other plans.)
fn loads_salt() -> u64 {
    if gpu_lengths() { 0xd6e8_feb8_6659_fd93 } else { 0x9e37_79b9_7f4a_7c15 }
}

/// Whether programs that read their data on the GPU also leave it the lengths of buffers earlier
/// GPU work counted (`rdna::analysis::analyze_opts`). `DS_GPU_LENGTHS=0`: not.
pub(crate) fn gpu_lengths() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_GPU_LENGTHS").ok().as_deref() != Some("0"))
}

/// The mode whose salt (`plan_mode`) `plan_key` was made with: the plan made for it goes by its key
/// (a program can be found waiting between the two).
fn salted(plan_key: u64, code: u64, user_sgprs: u16, user_base: u16) -> GpuLoads {
    match plan_key ^ code ^ (user_sgprs as u64) << 48 ^ (user_base as u64) << 56 {
        0 => GpuLoads::Cpu,
        s if s == salt_of(GpuLoads::Vsharps) => GpuLoads::Vsharps,
        _ => GpuLoads::Data,
    }
}

/// The analysis of a program as its translations take it, made once and kept with theirs
/// (`plan_once`): 29 ms on average in GTA VI, and the inventory before play made one per list entry
/// (two per pixel program) and threw it away, for the build after it to make again.
pub(crate) fn kept_plan(insts: &[rdna::Inst], code_hash: u64, user_sgprs: u16, user_base: u16) -> Arc<Plan> {
    let plan_key = code_hash ^ (user_sgprs as u64) << 48 ^ (user_base as u64) << 56 ^ plan_mode(code_hash);
    plan_once(plan_key, || rdna::analysis::analyze_opts(insts, user_sgprs, user_base, salted(plan_key, code_hash, user_sgprs, user_base), gpu_lengths()))
}

/// The code hash in `k`, a plan key without its user-data bits: with or without the salt.
pub(crate) fn unsalted(k: u64) -> u64 {
    [GpuLoads::Vsharps, GpuLoads::Data].into_iter().map(|how| (how, k ^ salt_of(how))).find(|&(how, code)| gpu_loads(code) == how).map_or(k, |x| x.1)
}

/// Programs earlier sessions (or the game's list) know to wait for data: they read it on the GPU
/// from their first use, so what is built ahead is the form they run in. (Either form is right for
/// any values; only when a program changed was a matter of timing.) `DS_KNOWN_WAITERS=0`: each
/// session finds them again.
pub(crate) fn know_waiters(codes: impl IntoIterator<Item = u64>) {
    if !known_waiters() {
        return;
    }
    let mut new = 0;
    {
        let mut g = DATA_WAITERS.write();
        for h in codes {
            new += g.insert(h, 0).is_none() as u32;
        }
    }
    if new > 0 {
        DATA_WAITERS_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        // (The templates and memos hold plans from before.)
        BATCH_GEN.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Whether the forms of waiting programs are kept and taken up (`know_waiters`).
pub(crate) fn known_waiters() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_KNOWN_WAITERS").ok().as_deref() != Some("0")) && data_loads_mode().is_none() && gpu_lengths() && !gpu_vsharps()
}

/// Whether `code` was found waiting (`note_data_wait`), in this session or before.
pub(crate) fn data_waiter(code: u64) -> bool {
    data_loads_mode().is_none() && gpu_data_loads(code)
}

pub(crate) fn hash_words(w: &[u32]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    w.hash(&mut h);
    h.finish()
}

/// The code hash of a program whose switch was proven by its table
/// (`rdna::pcflow::prove_switch`), `raw` being its words' hash, by which the program is known while
/// the table is not read or leads elsewhere. The two are analysed differently, so plans,
/// translations, pipelines and what is learned are kept apart, in memory and in the stores: each
/// is found only by the program whose flow it was made with.
const fn proven_hash(raw: u64) -> u64 {
    raw ^ 0x5377_6974_6368_2E31
}

#[path = "farkept.rs"]
pub(super) mod farkept;

/// Whether the code hash `h` names a program of these words, its switch proven or not.
pub(crate) fn names_code(words: &[u32], h: u64) -> bool {
    if let Some(k) = farkept::read(words) {
        return k.own == h;
    }
    let raw = hash_words(words);
    raw == h || proven_hash(raw) == h
}

/// Kept words decoded as the program their code hash `h` names: the table is not kept with them,
/// but the hash says whether it proved the switch.
pub(crate) fn decode_named(words: &[u32], h: u64) -> Result<Vec<rdna::Inst>, rdna::DecodeError> {
    if let Some(k) = farkept::read(words) {
        return k.program();
    }
    let mut insts = rdna::decode_program(words)?;
    if proven_hash(hash_words(words)) == h {
        rdna::pcflow::mark_proven(&mut insts);
    }
    Ok(insts)
}

/// The code hash of a program just decoded, whose words hash to `raw`: its switch, if it has one,
/// is compared with its table, which `read` gives (from an offset from the program, so many
/// words). With the table and what it held.
pub(crate) fn name_program(addr: u64, insts: &mut [rdna::Inst], raw: u64, read: impl Fn(u32, u32) -> Option<Vec<u32>>) -> (u64, Option<(rdna::pcflow::JumpTable, Option<Vec<u32>>)>) {
    let Some((t, to)) = rdna::pcflow::switch_cases(insts) else { return (raw, None) };
    let words = read(t.at, t.entries);
    let proven = rdna::pcflow::prove_switch(insts, words.as_deref());
    if let (false, Some(w)) = (proven, &words) {
        let missed: Vec<String> = w.iter().map(|&w| t.target(w)).filter(|p| !p.is_some_and(|p| to.contains(&p))).map(|p| p.map_or_else(|| "far away".into(), |p| format!("{p:#x}"))).collect();
        crate::warn!("gpu: program {addr:#x}: the jump at {:#x} has cases its code does not show: {} (known: {to:x?}); it keeps every successor", t.jump, missed.join(" "));
    }
    (if proven { proven_hash(raw) } else { raw }, Some((t, words)))
}

/// The words of a table `at` bytes from the program at `addr`, as they are now (a read that fails
/// where the title unmaps them meanwhile).
fn table_now(addr: u64, at: u32, n: u32) -> Option<Vec<u32>> {
    let from = addr.wrapping_add(at as i32 as i64 as u64);
    if !super::cp::guest_readable(from, 4 * n as u64) {
        return None;
    }
    let mut words = vec![0u32; n as usize];
    copy_into(from, &mut words).then_some(words)
}

/// The programs with a proven switch by address: their code hash, the table's address and its
/// words. A record kept by address does not hash the code again, and no registration tells of a
/// change of the table: it is compared at every use ([`switch_holds`]). `PROVEN_GEN` counts the
/// changes, 0 while there is none; each thread has a copy.
type Proven = super::fx::Map<u64, (u64, u64, Arc<Vec<u32>>)>;
static PROVEN: Mutex<Option<Proven>> = Mutex::new(None);
static PROVEN_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_proven(addr: u64, hash: u64, raw: u64, table: &Option<(rdna::pcflow::JumpTable, Option<Vec<u32>>)>) {
    let mut g = PROVEN.lock();
    let changed = match table {
        Some((t, Some(w))) if hash != raw => {
            g.get_or_insert_with(Default::default).insert(addr, (hash, addr.wrapping_add(t.at as i32 as i64 as u64), Arc::new(w.clone())));
            true
        }
        // (Kept: a record of the proven form still asks for it, and must be refused.)
        _ => false,
    };
    if changed {
        PROVEN_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// Whether what was kept of the program at `addr` by its code hash still stands as far as its
/// switch goes: it was not proven, or its table holds the words that proved it.
pub(super) fn switch_holds(addr: u64, code_hash: u64) -> bool {
    let now = PROVEN_GEN.load(std::sync::atomic::Ordering::Acquire);
    if now == 0 {
        return true;
    }
    thread_local! {
        static MINE: std::cell::RefCell<(u64, Proven)> = std::cell::RefCell::new((0, Proven::default()));
    }
    MINE.with(|m| {
        let mut m = m.borrow_mut();
        if m.0 != now {
            *m = (now, PROVEN.lock().clone().unwrap_or_default());
        }
        let Some((hash, from, words)) = m.1.get(&addr) else { return true };
        if *hash != code_hash {
            return true;
        }
        // (Copied by a read that fails: the title may unmap the table between any check and it.
        // A table has 65 words at most, `JumpTable::of`.)
        let mut now = [0u32; 65];
        let Some(now) = now.get_mut(..words.len()) else { return false };
        super::cp::guest_readable(*from, 4 * words.len() as u64) && copy_into(*from, now) && *now == words[..]
    })
}

/// The size in bytes of a program no shader object describes: up to the
/// `s_endpgm` that ends it, the first one no branch before it jumps past (an
/// early exit's `s_endpgm` is followed by the blocks a branch reaches past it,
/// as `rdna::decode_program` has it). Kept per address while its words are
/// unchanged.
fn unregistered_code_size(addr: u64) -> usize {
    const LIMIT: usize = guest_gpu::shader_metadata::MAX_SCANNED_SHADER_CODE_BYTES;
    static SIZES: Mutex<Option<HashMap<u64, (usize, u64)>>> = Mutex::new(None);
    let readable = |n: usize| super::cp::guest_readable(addr + n as u64, 4);
    let words = |n: usize| unsafe { std::slice::from_raw_parts(::platform::guestspace::host(addr as u64) as *const u32, n / 4) };
    if let Some(&(n, h)) = SIZES.lock().as_ref().and_then(|m| m.get(&addr)) {
        if super::cp::guest_readable(addr, n as u64) && hash_words(words(n)) == h {
            return n;
        }
    }
    let mut n = 0usize;
    loop {
        while n < LIMIT && readable(n) {
            let w = unsafe { std::ptr::read_volatile(::platform::guestspace::host(((addr + n as u64)) as u64) as *const u32) };
            n += 4;
            if w == 0xBF81_0000 {
                break;
            }
        }
        if n >= LIMIT || !readable(n) {
            break;
        }
        // A branch past this s_endpgm: the program goes on.
        let past = rdna::decode_program(words(n)).is_ok_and(|insts| insts.iter().any(|i| i.branch_target().is_some_and(|t| t as usize >= n)));
        if !past {
            break;
        }
    }
    if n >= 4 && super::cp::guest_readable(addr, n as u64) {
        SIZES.lock().get_or_insert_with(HashMap::new).insert(addr, (n, hash_words(words(n))));
    }
    n
}

/// `code_slice`'s words copied by a read that fails instead of faulting where the title unmaps
/// them meanwhile (None then, as for memory never mapped). For threads that look at programs
/// beside the title's own (`gpu::precompile`), which no command orders against its unmaps.
/// (Known rest: a program without a registered size is measured by `unregistered_code_size`,
/// which reads the live words, each after a readability check. The pre-compile thread only looks
/// at programs whose shader object was registered just before, with their size; it gets there
/// only if that registration is gone by the time it looks.)
fn code_copy(addr: u64) -> Option<Vec<u32>> {
    let code = code_slice(addr)?;
    copy_words(addr, code)
}

/// A copy of the program at `addr` up to its last instruction, decoded, with its code hash.
pub(crate) fn program_copy(addr: u64) -> Result<(Vec<u32>, Vec<rdna::Inst>, u64), String> {
    let mut code = code_copy(addr).ok_or_else(|| format!("shader {addr:#x} not mapped"))?;
    let mut insts = rdna::decode_program(&code).map_err(|e| format!("decode {addr:#x}: {}", e.0))?;
    let last = insts.last().ok_or("empty program")?;
    code.truncate((last.pc / 4 + last.len as u32) as usize);
    let (hash, _) = name_program(addr, &mut insts, hash_words(&code), |at, n| table_now(addr, at, n));
    Ok((code, insts, hash))
}

/// `words` (the slice at `addr`) copied by a read that fails instead of faulting (one call for
/// every system); None where not all of it could be read.
fn copy_words(addr: u64, words: &[u32]) -> Option<Vec<u32>> {
    let mut v = vec![0u32; words.len()];
    copy_into(addr, &mut v).then_some(v)
}

/// Fills `to` from guest memory at `addr` by such a read; whether all of it could be read.
fn copy_into(addr: u64, to: &mut [u32]) -> bool {
    use crate::platform::os::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use crate::platform::os::Win32::System::Threading::GetCurrentProcess;
    let (len, mut n) = (to.len() * 4, 0usize);
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), ::platform::guestspace::host(addr) as *const core::ffi::c_void, to.as_mut_ptr() as *mut core::ffi::c_void, len, &mut n) } != 0;
    ok && n == len
}

/// Program words at `addr`: the Agc shader object's code size when known,
/// else `unregistered_code_size`'s.
fn code_slice(addr: u64) -> Option<&'static [u32]> {
    let size = match crate::hle::libs::agc::shader_code_size(addr) {
        Some(n) => n,
        None => unregistered_code_size(addr),
    };
    if size < 4 || !super::cp::guest_readable(addr, size as u64) {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(::platform::guestspace::host(addr as u64) as *const u32, size / 4) })
}

/// Whether the program at `addr` uses ds_ordered_count (diagnostics: `DS_EMU_CHECK=ordered`).
pub(crate) fn uses_ordered_count(addr: u64) -> bool {
    program(addr).is_ok_and(|(p, _)| p.iter().any(|i| i.name() == Some("ds_ordered_count")))
}

/// Decodes (and caches) the program at `addr`; returns it and its hash.
pub(crate) fn program(addr: u64) -> Result<(Arc<Vec<rdna::Inst>>, u64), String> {
    program_local(addr).map(|(p, h)| (Arc::clone(&p.0), h))
}

/// `program` as this thread's handle on it.
fn program_local(addr: u64) -> Result<(Arc<Local<Vec<rdna::Inst>>>, u64), String> {
    use crate::hle::libs::agc;
    // A program from a shader object stays as decoded until a shader object
    // is created again at its address (or anywhere: then it is checked).
    let regs = agc::shader_registrations();
    let hit = LOCAL_PROGRAMS.with(|c| {
        let mut c = c.borrow_mut();
        let e = c.get_mut(&addr)?;
        if e.0 != regs {
            if agc::shader_registration(addr) != Some(e.1) {
                return None;
            }
            e.0 = regs;
        }
        switch_holds(addr, e.3).then(|| (e.2.clone(), e.3))
    });
    if let Some(h) = hit {
        return Ok(h);
    }
    let reg = agc::shader_registration(addr);
    let (insts, hash) = program_checked(addr)?;
    let insts = Arc::new(Local(insts));
    if let Some(r) = reg {
        LOCAL_PROGRAMS.with(|c| c.borrow_mut().insert(addr, (regs, r, insts.clone(), hash)));
    }
    Ok((insts, hash))
}

/// The program at `addr`, decoded (cached and checked by hashing its code and comparing its
/// switch's table).
fn program_checked(addr: u64) -> Result<(Arc<Vec<rdna::Inst>>, u64), String> {
    let code = code_slice(addr).ok_or_else(|| format!("shader {addr:#x} not mapped"))?;
    let mut g = PROGRAMS.lock();
    let map = g.get_or_insert_with(HashMap::new);
    if let Some(p) = map.get(&addr) {
        if p.words <= code.len() && hash_words(&code[..p.words]) == p.raw && p.table.as_ref().is_none_or(|(t, w)| table_now(addr, t.at, t.entries) == *w) {
            return Ok((p.insts.clone(), p.hash));
        }
    }
    let mut insts = rdna::decode_program(code).map_err(|e| format!("decode {addr:#x}: {}", e.0))?;
    let last = insts.last().ok_or("empty program")?;
    let words = (last.pc / 4 + last.len as u32) as usize;
    let raw = hash_words(&code[..words.min(code.len())]);
    let (hash, table) = name_program(addr, &mut insts, raw, |at, n| table_now(addr, at, n));
    note_per_lane(addr, &code[..words.min(code.len())], hash);
    note_append(addr, &insts, hash);
    note_proven(addr, hash, raw, &table);
    let insts = Arc::new(insts);
    map.insert(addr, Program { words, raw, hash, insts: insts.clone(), table });
    Ok((insts, hash))
}

#[cfg(test)]
#[path = "switch_proof_tests.rs"]
mod switch_proof_tests;

#[cfg(test)]
mod counts_lanes_tests {
    /// v_cmp_lg_u32 vcc, 0, v0; s_bcnt1_i32_b64 s4, vcc; s_mov_b32 m0, 0x1003;
    /// s_sendmsg(GS_ALLOC_REQ); exp prim v0 done; exp pos0 v0-v3 done; s_endpgm
    const COUNTS: [u32; 10] = [0x7D8A_0080, 0xBE84_106A, 0xBEFC_03FF, 0x0000_1003, 0xBF90_0009, 0xF800_0941, 0, 0xF800_08CF, 0x0302_0100, 0xBF81_0000];

    #[test]
    fn a_program_is_looked_through_once_and_each_has_its_own_answer() {
        let counting = rdna::decode_program(&COUNTS).unwrap();
        let plain = rdna::decode_program(&COUNTS[2..]).unwrap();
        assert!(super::counts_lanes(&counting, 1, true));
        assert!(!super::counts_lanes(&plain, 2, true));
        for wave64 in [true, false] {
            assert_eq!(super::counts_lanes(&counting, 3, wave64), rdna::translate::mesh::counts_lanes(&counting, wave64));
        }
        // (By the hash: other instructions under a known one are not looked through.)
        assert!(super::counts_lanes(&plain, 1, true));
        assert!(!super::counts_lanes(&counting, 2, true));
    }

    /// `DS_RACE_CODES`: a store's `shader-specs.code` (as built here: /target/race.code).
    #[test]
    #[ignore = "a race; needs a game's shader store"]
    fn race_counts_lanes() {
        let raw = std::fs::read(std::env::var("DS_RACE_CODES").unwrap_or("/target/race.code".into())).unwrap();
        let (mut at, mut progs) = (0, Vec::new());
        while at + 12 <= raw.len() {
            let hash = u64::from_le_bytes(raw[at..at + 8].try_into().unwrap());
            let len = 4 * u32::from_le_bytes(raw[at + 8..at + 12].try_into().unwrap()) as usize;
            let Some(b) = raw.get(at + 12..at + 12 + len) else { break };
            let words: Vec<u32> = b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
            if let Ok(i) = rdna::decode_program(&words) && rdna::translate::mesh::makes_primitives(&i) {
                progs.push((hash, i));
            }
            at += 12 + len;
        }
        assert!(!progs.is_empty());
        let each = |f: &dyn Fn(u64, &[rdna::Inst]) -> bool| {
            let t = std::time::Instant::now();
            for _ in 0..20 {
                for (h, i) in &progs {
                    std::hint::black_box(f(*h, i));
                }
            }
            t.elapsed().as_nanos() as u64 / (20 * progs.len() as u64)
        };
        for (h, i) in &progs {
            assert_eq!(super::counts_lanes(i, *h, true), rdna::translate::mesh::counts_lanes(i, true));
        }
        let mean = progs.iter().map(|p| p.1.len()).sum::<usize>() / progs.len();
        println!("{} mesh programs, {mean} instructions on average, {} count lanes", progs.len(), progs.iter().filter(|p| super::counts_lanes(&p.1, p.0, true)).count());
        for pair in 0..12 {
            let old = || each(&|_, i| rdna::translate::mesh::counts_lanes(i, true));
            let new = || each(&|h, i| super::counts_lanes(i, h, true));
            let (o, n) = if pair % 2 == 0 { let o = old(); (o, new()) } else { let n = new(); (old(), n) };
            println!("pair {pair}: looked through {o} ns, remembered {n} ns");
        }
    }
}

/// A pointer chain's structural hash (`Reader::ptrs`).
fn ptr_hash(p: &Ptr) -> u64 {
    #[cfg(test)]
    PTR_HASHES_DONE.with(|c| c.set(c.get() + 1));
    match p {
        Ptr::User(i) => 0x9E37_79B9_7F4A_7C15 ^ *i as u64,
        Ptr::Pair(lo, hi, clear) => 0xC2B2_AE3D_27D4_EB4F ^ ((*clear as u64) << 32 | (*hi as u64) << 16 | *lo as u64),
        Ptr::Mem(inner, off) => ptr_hash(inner).rotate_left(17) ^ (*off as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9),
        Ptr::Base(inner, off) => ptr_hash(inner).rotate_left(23) ^ (*off as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        Ptr::Pc(o) => (*o ^ 0x94D0_49BB_1331_11EB).wrapping_mul(0x2545_F491_4F6C_DD1D),
        Ptr::Words(w) => {
            let mut h = super::fx::FxHasher::default();
            w.hash(&mut h);
            h.finish()
        }
    }
}

#[cfg(test)]
mod odd_format_tests {
    use super::*;

    fn v(format: u32, base: u32, records: u32) -> Vsharp {
        Vsharp::decode(&[base, 0, records, 0xFAC | (format << 12)])
    }

    #[test]
    fn odd_formats_are_the_table_gap_and_a_used_format_zero() {
        // 77 (32_32_32_32_FLOAT) and 128 (8_SRGB) exist; 78-127 do not.
        assert!(!odd_format(&v(77, 0x1000, 4)));
        assert!(odd_format(&v(78, 0x1000, 4)));
        assert!(odd_format(&v(96, 0x1000, 4)));
        assert!(odd_format(&v(127, 0, 0)));
        // Format 0: an all-zero descriptor is unbound; one with a base or records is odd.
        assert!(!odd_format(&v(0, 0, 0)));
        assert!(odd_format(&v(0, 0x1000, 0)));
        assert!(odd_format(&v(0, 0, 16)));
        assert_eq!(v(96, 0, 0).format, 96);
    }
}

#[cfg(test)]
mod iter_samples_tests {
    use super::*;

    /// A draw iterates its samples by PA_SC_MODE_CNTL_1 bit 16 with DB_EQAA bits 4-6 not 0;
    /// nothing else in either register (MW4's two 4x states: 0x6020000 / 0x6030000 with 0x100222).
    #[test]
    fn a_draw_iterates_its_samples_only_by_its_registers() {
        assert!(!iterates_samples(0, 0));
        assert!(!iterates_samples(1 << 16, 0));
        assert!(!iterates_samples(0, 2 << 4));
        assert!(!iterates_samples(0x602_0000, 0x10_0222));
        assert!(iterates_samples(0x603_0000, 0x10_0222));
        assert!(iterates_samples(1 << 16, 7 << 4));
        assert!(!iterates_samples(!(1 << 16), !(7 << 4)));
        assert_eq!(translate::PS_ITER_SAMPLES & (0xFFFF | translate::PS_LAYER | translate::PS_FRONT_FACE_ALL_BITS), 0);
    }

    /// Every register `ps_input_addr` reads is one whose write invalidates a cached pixel
    /// preparation (`reg_lists`), with and without `tune msaa_real`: else a preparation outlives a
    /// change of that register alone (MW4 switches PS_ITER_SAMPLE draw by draw, one program).
    #[test]
    fn every_register_the_pixel_input_word_reads_invalidates_a_cached_preparation() {
        for ms in [false, true] {
            let read = std::cell::RefCell::new(Vec::new());
            // (Every input bit set: each branch reads its registers.)
            let ctx = |r: u32| {
                read.borrow_mut().push(r);
                u32::MAX
            };
            let _ = ps_input_addr_with(&ctx, ms);
            let list = ps_ctx_list(false, ms);
            for r in read.borrow().iter() {
                assert!(list.contains(r), "register {r:#x} read with ms_real {ms} is not in the pixel preparation's list");
            }
            assert_eq!(list.contains(&PA_SC_MODE_CNTL_1) && list.contains(&DB_EQAA), ms);
        }
    }
}

#[cfg(test)]
mod chain_numbers_tests {
    use rdna::analysis::{BinOp, Expr, Prov, Ptr, Shared};

    /// A tree of `depth` levels without shared nodes (`2^depth` leaves), made anew each call.
    fn tree(depth: u32) -> Shared<Expr> {
        if depth == 0 {
            return Shared::new(Expr::Leaf(Prov::User(2)));
        }
        Shared::new(Expr::Bin(if depth % 2 == 0 { BinOp::Add } else { BinOp::Xor }, tree(depth - 1), tree(depth - 1)))
    }

    /// As a material program's plan names one material address again and again: `n` equal
    /// chains, each its own nodes.
    fn named_again(n: usize) -> Vec<Ptr> {
        (0..n).map(|_| Ptr::Words(Shared::new([Prov::Expr(tree(6)), Prov::Const(8)]))).collect()
    }

    /// `n` different chains (64 leaves each, the leaf constant differs), each named once: a
    /// material program's many textures, each resolved once per preparation.
    fn named_once(n: usize) -> Vec<Ptr> {
        fn tree(depth: u32, k: u32) -> Shared<Expr> {
            if depth == 0 {
                return Shared::new(Expr::Bin(BinOp::Add, Shared::new(Expr::Leaf(Prov::User(2))), Shared::new(Expr::Leaf(Prov::Const(k)))));
            }
            Shared::new(Expr::Bin(if depth % 2 == 0 { BinOp::Add } else { BinOp::Xor }, tree(depth - 1, k), tree(depth - 1, k)))
        }
        (0..n as u32).map(|k| Ptr::Words(Shared::new([Prov::Expr(tree(6, k)), Prov::Const(8)]))).collect()
    }

    /// Hash calls on this thread while `f` runs.
    fn hashes<T>(f: impl FnOnce() -> T) -> (T, u64) {
        let before = super::PTR_HASHES_DONE.with(|c| c.get());
        let r = f();
        (r, super::PTR_HASHES_DONE.with(|c| c.get()) - before)
    }

    /// 65 preparations of `chains` (a first one, then 64 counted) in `mode`: their values, and
    /// the hashes and time of the 64.
    fn prepare(chains: &[Ptr], mode: u64) -> (Vec<Vec<Option<u64>>>, u64, std::time::Duration) {
        let user = [0u32, 0, 3, 0];
        assert!(crate::gpu::tune::set("chain_numbers", mode));
        let mut rd = super::Reader::new(0);
        let mut out = vec![chains.iter().map(|p| rd.ptr(p, &user)).collect::<Vec<_>>()];
        let t = std::time::Instant::now();
        let (more, n) = hashes(|| {
            (0..64)
                .map(|_| {
                    let mut rd = super::Reader::new(0);
                    chains.iter().map(|p| rd.ptr(p, &user)).collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        });
        let took = t.elapsed();
        out.extend(more);
        (out, n, took)
    }

    /// The benches in turn: they set the one switch.
    #[test]
    fn chain_numbers_give_the_same_values_without_hashing_again() {
        used_once();
        named_by_many();
        assert!(crate::gpu::tune::set("chain_numbers", 1));
    }

    /// 300 different chains, each once per preparation (a material program's textures):
    /// numbered, a first use in a preparation is read directly, no hash; checked (2), read both
    /// ways and compared, none differing; `chain_stats` counts them all equal to the last time.
    fn used_once() {
        use std::sync::atomic::Ordering::Relaxed;
        let chains = named_once(300);
        let (old, old_hashes, slow) = prepare(&chains, 0);
        let (new, new_hashes, fast) = prepare(&chains, 1);
        let checks = super::CHAIN_CHECK[0].load(Relaxed);
        let (checked, _, _) = prepare(&chains, 2);
        assert_eq!(old, new);
        assert_eq!(old, checked);
        assert!(old[0].iter().all(|v| v.is_some()));
        assert!(old_hashes >= 64 * 300, "old way: {old_hashes} hashes");
        assert_eq!(new_hashes, 0);
        assert!(super::CHAIN_CHECK[0].load(Relaxed) - checks >= 65 * 300);
        assert_eq!(super::CHAIN_CHECK[1].load(Relaxed), 0);
        // (Nothing changes between the preparations: every first evaluation equals the last.)
        assert!(crate::gpu::tune::set("chain_stats", 1));
        let s0 = super::CHAIN_STATS.each_ref().map(|c| c.load(Relaxed));
        prepare(&chains, 1);
        let s1 = super::CHAIN_STATS.each_ref().map(|c| c.load(Relaxed));
        assert!(crate::gpu::tune::set("chain_stats", 0));
        assert!(s1[0] - s0[0] >= 65 * 300);
        assert!(s1[1] - s0[1] >= 65 * 300);
        assert!(s1[3] > s0[3]);
        assert!(s1[5] - s0[5] >= 64);
        eprintln!("64 preparations resolving 300 different 64-leaf chains once each: old way {slow:?} ({old_hashes} hashes), numbered {fast:?} ({new_hashes})");
    }

    /// One chain named by 300 nodes: numbered, resolved once a preparation and never hashed
    /// again; and the node table stays bounded.
    fn named_by_many() {
        use std::sync::atomic::Ordering::Relaxed;
        let chains = named_again(300);
        let user = [0u32, 0, 3, 0];
        let (old, old_hashes, slow) = prepare(&chains, 0);
        let (new, new_hashes, fast) = prepare(&chains, 1);
        let (checked, _, _) = prepare(&chains, 2);
        assert_eq!(old, new);
        assert_eq!(old, checked);
        assert!(old[0][0].is_some());
        assert!(old_hashes >= 64, "old way: {old_hashes} hashes");
        assert_eq!(new_hashes, 0);
        assert_eq!(super::CHAIN_CHECK[1].load(Relaxed), 0);
        eprintln!("64 preparations resolving one 64-leaf chain named by 300 nodes: old way {slow:?} ({old_hashes} hashes), numbered {fast:?} ({new_hashes})");
        // (The node table stays bounded: past its cap the numbering starts again.)
        let many = named_again(16);
        assert!(crate::gpu::tune::set("chain_numbers", 1));
        let epoch = super::CHAIN_NUMBERS.with(|c| c.borrow().epoch);
        let small = || Ptr::Words(Shared::new([Prov::User(2), Prov::Const(8)]));
        let mut rd = super::Reader::new(0);
        let want = rd.ptr(&small(), &user);
        for _ in 0..super::CHAIN_NODES_KEPT + 2 {
            let mut rd = super::Reader::new(0);
            assert_eq!(rd.ptr(&small(), &user), want);
        }
        let mut rd = super::Reader::new(0);
        assert!(rd.ptr(&many[0], &user).is_some());
        assert!(super::CHAIN_NUMBERS.with(|c| c.borrow().by_node.len()) < super::CHAIN_NODES_KEPT);
        assert!(super::CHAIN_NUMBERS.with(|c| c.borrow().epoch) != epoch);
    }
}

/// `tune chain_numbers` (#21): every pointer chain a preparation resolves (`Ptr::Mem`, `Base`,
/// `Words`, nested ones included) gets a number on this thread the first time its node is seen,
/// by the node's identity (its shared allocation and offset: plan nodes live while their plan
/// does, and the entry keeps a clone, so an identity is never reused while numbered); equal
/// chains from other nodes get the same number through one structural hash and comparison then.
/// A preparation's resolved chains are kept by number (`CHAIN_VALS`, stamped per reader), so a
/// chain seen again costs one table look-up instead of a hash of its whole tree and a linear
/// search with deep comparisons over the chains resolved so far (`Reader::ptrs`; 57 % of
/// gpu-gfx's busy samples in NBA's play, gs-1). Past `CHAIN_NUMBERS_KEPT` numbers or
/// `CHAIN_NODES_KEPT` nodes the numbering starts again with a new epoch; readers begun before it use the old way.
struct ChainNumbers {
    by_node: super::fx::Map<(u8, usize, u32), (Ptr, u32)>,
    by_shape: super::fx::Map<u64, Vec<(Ptr, u32)>>,
    next: u32,
    epoch: u32,
}

const CHAIN_NUMBERS_KEPT: u32 = 1 << 18;
/// The most nodes numbered (`ChainNumbers::by_node`) before the numbering starts again.
const CHAIN_NODES_KEPT: usize = 1 << 18;
std::thread_local! {
    static CHAIN_NUMBERS: std::cell::RefCell<ChainNumbers> = std::cell::RefCell::new(ChainNumbers { by_node: Default::default(), by_shape: Default::default(), next: 0, epoch: 0 });
    static CHAIN_VALS: std::cell::RefCell<Vec<(u32, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    static STAMPS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
std::thread_local! {
    /// `ptr_hash` calls on this thread, nested ones included (the benches count them).
    static PTR_HASHES_DONE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// `tune chain_stats` (diagnosis): a numbered chain's first evaluation in a preparation against
/// the value it had in the last preparation that used it. Counts: first evaluations, of them
/// equal to that value, ns of the timed ones (1 in 64) and how many were timed, preparations with
/// first evaluations that ended, of them those whose first evaluations were all equal.
static CHAIN_STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

std::thread_local! {
    /// The preparation being counted (`CHAIN_STATS`): its stamp, whether one of its first
    /// evaluations differed; and the first evaluations seen, for the 1-in-64 timing.
    static CHAIN_PREP: std::cell::Cell<(u32, bool, bool)> = const { std::cell::Cell::new((0, false, false)) };
    static CHAIN_SEEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// One first evaluation for `tune chain_stats`: in the preparation `stamp`, `last` the value
/// the chain had before (None: none), `now` its value; `ns` when it was timed.
fn chain_stats_note(stamp: u32, last: Option<u64>, now: u64, ns: Option<u64>) {
    use std::sync::atomic::Ordering::Relaxed;
    let same = last == Some(now);
    CHAIN_PREP.with(|c| {
        let (s, any, changed) = c.get();
        if s != stamp {
            if any {
                CHAIN_STATS[4].fetch_add(1, Relaxed);
                if !changed {
                    CHAIN_STATS[5].fetch_add(1, Relaxed);
                }
            }
            c.set((stamp, true, !same));
        } else {
            c.set((s, true, changed || !same));
        }
    });
    CHAIN_STATS[0].fetch_add(1, Relaxed);
    if same {
        CHAIN_STATS[1].fetch_add(1, Relaxed);
    }
    if let Some(ns) = ns {
        CHAIN_STATS[2].fetch_add(ns, Relaxed);
        CHAIN_STATS[3].fetch_add(1, Relaxed);
    }
}

/// Zeroes `tune chain_stats`'s counts (`profile reset`).
pub fn chain_stats_reset() {
    for c in &CHAIN_STATS {
        c.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// [checked, differing] (`tune chain_numbers` 2).
static CHAIN_CHECK: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A new reader's stamp (never 0: `CHAIN_VALS` starts with 0).
fn next_stamp() -> u32 {
    STAMPS.with(|c| {
        let v = c.get().wrapping_add(1).max(1);
        c.set(v);
        v
    })
}

/// The identity of a chain node (None for chains that need no number).
fn chain_node(p: &Ptr) -> Option<(u8, usize, u32)> {
    match p {
        Ptr::Mem(inner, off) => Some((1, &**inner as *const Ptr as usize, *off)),
        Ptr::Base(inner, off) => Some((2, &**inner as *const Ptr as usize, *off)),
        Ptr::Words(w) => Some((3, &**w as *const [rdna::analysis::Prov; 2] as usize, 0)),
        _ => None,
    }
}

/// `p`'s number on this thread, numbered now if new; None when the numbering's epoch is no
/// longer `epoch` (the reader then resolves the old way).
fn chain_number(p: &Ptr, epoch: u32) -> Option<u32> {
    let node = chain_node(p)?;
    CHAIN_NUMBERS.with(|c| {
        let mut c = c.borrow_mut();
        if c.epoch != epoch {
            return None;
        }
        if let Some(&(_, id)) = c.by_node.get(&node) {
            return Some(id);
        }
        // (Nodes too: equal chains of new nodes take no new number, and each entry keeps its
        // node's plan parts alive.)
        if c.next >= CHAIN_NUMBERS_KEPT || c.by_node.len() >= CHAIN_NODES_KEPT {
            // (Readers of the old epoch see None from here on.)
            c.by_node.clear();
            c.by_shape.clear();
            c.next = 0;
            c.epoch = c.epoch.wrapping_add(1);
            return None;
        }
        let h = ptr_hash(p);
        let id = match c.by_shape.get(&h).and_then(|v| v.iter().find(|e| e.0 == *p)).map(|e| e.1) {
            Some(id) => id,
            None => {
                let id = c.next;
                c.next += 1;
                c.by_shape.entry(h).or_default().push((p.clone(), id));
                id
            }
        };
        c.by_node.insert(node, (p.clone(), id));
        Some(id)
    })
}

/// Profile line of `tune chain_numbers` 2 ("" otherwise).
pub fn chain_numbers_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let [n, d] = CHAIN_CHECK.each_ref().map(|c| c.load(Relaxed));
    let mut s = String::new();
    if n != 0 {
        s += &format!("    chain numbers checked (`tune chain_numbers` 2): {n} values, {d} differing\n");
    }
    let [first, same, ns, timed, preps, all_same] = CHAIN_STATS.each_ref().map(|c| c.load(Relaxed));
    if first != 0 {
        let pct = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
        s += &format!(
            "    chain first evaluations (`tune chain_stats`): {first}, equal to their last value {same} ({:.1} %), ~{:.0} ns each ({timed} timed, ~{:.0} ms in all); preparations with them {preps}, all equal {all_same} ({:.1} %)\n",
            pct(same, first),
            ns as f64 / timed.max(1) as f64,
            ns as f64 / timed.max(1) as f64 * first as f64 / 1e6,
            pct(all_same, preps)
        );
    }
    s
}

/// Guest memory reader that records what it read (hazard checks; adjacent
/// reads merged). It lives within one preparation of a stage whose plan
/// (`'a`) holds the pointer chains it resolves.
pub struct Reader<'a> {
    pub reads: Vec<(u64, u64)>,
    /// The words read, in the order of `reads` (a preparation made ahead of
    /// execution is checked against them, see `words_unchanged`).
    pub words: Vec<u32>,
    /// Ranges it could not read (not mapped or not readable): what was
    /// resolved without them holds while they stay so.
    pub unread: Vec<(u64, u64)>,
    /// The mappings of recent reads (no memory-map lookup inside them; a
    /// stage reads its user data, descriptor tables and constants from a few
    /// mappings in turn), replaced round robin. (R2: eight, kept per thread
    /// across preparations while the mappings are unchanged: `load_spans`.)
    spans: [(u64, u64); 8],
    next_span: usize,
    /// Pointers loaded from memory so far, by the plan's chain (each resource
    /// dword names its pointer chain again; kept by reference, not cloned:
    /// the clones' allocations and deep comparisons were ~6% of the graphics
    /// command processor's time, run 20261012-202512), with the chain's
    /// structural hash (equal chains elsewhere in the plan are found by it
    /// before one deep comparison: comparing every entry deeply was up to 7%
    /// of the compute queues' busy samples, run 20261013-115322).
    ptrs: Vec<(&'a Ptr, u64, u64)>,
    /// Address of the program (program-relative pointers).
    code_base: u64,
    /// Pointers resolved so far by the plan's chain number
    /// (`Plan::chain_ids`): loads and resources naming equal chains find
    /// them without hashing or comparing chains (`ptr_hash` was 7.8% of the
    /// compute queues' busy samples, run 20261014-145828).
    chain_vals: Vec<Option<u64>>,
    /// This reader's stamp in `CHAIN_VALS` and the chain numbering's epoch when it began
    /// (`tune chain_numbers`).
    stamp: u32,
    epoch: u32,
    /// `mem::MAP_GEN` when the spans were loaded (`load_spans`; u64::MAX:
    /// not kept).
    span_gen: u64,
    /// This preparation's memo of forwarding (`tune::fast_read`).
    fwd: super::forward::Memo,
    /// What the records of this preparation's tables were read from so far (`PickGroup`; None: not
    /// asked for, or a table's answer is not to be kept).
    walked: Option<(Vec<(u64, u64)>, Vec<u32>)>,
}

thread_local! {
    /// R2: this thread's reader spans (`Reader::load_spans`) and the
    /// mapping generation they hold for.
    static R2_SPANS: std::cell::Cell<(u64, [(u64, u64); 8], usize)> = const { std::cell::Cell::new((u64::MAX, [(0, 0); 8], 0)) };
    /// R2: the next stage template's number (`CsTmpl::id` etc.; 0 is none).
    static TMPL_IDS: std::cell::Cell<u64> = const { std::cell::Cell::new(1) };
}

/// A new stage template's number on this thread (never 0).
fn next_tmpl_id() -> u64 {
    TMPL_IDS.with(|c| {
        let v = c.get();
        c.set(v + 1);
        v
    })
}

/// The most records looked at for a draw's table (`Reader::record_picks`).
const RECORDS: u32 = 1024;

// The recorded-draw race keeps the unchanged address-conversion loop available.
#[cfg(test)]
thread_local! { pub(super) static DIRECT_READER: std::cell::Cell<bool> = const { std::cell::Cell::new(true) }; }

#[inline]
fn reader_uses_host_addresses() -> bool {
    #[cfg(test)]
    if !DIRECT_READER.with(|c| c.get()) { return false; }
    ::platform::guestspace::table() == 0
}

impl<'a> Reader<'a> {
    pub fn new(code_base: u64) -> Reader<'a> {
        Self::with_sizes(code_base, [0; 3])
    }

    /// A reader whose vectors start with room for `sizes` (ranges read,
    /// words read, pointers loaded).
    fn with_sizes(code_base: u64, sizes: [u32; 3]) -> Reader<'a> {
        Reader {
            reads: pool::pairs(sizes[0] as usize),
            words: pool::words(sizes[1] as usize),
            unread: pool::pairs(0),
            spans: [(0, 0); 8],
            next_span: 0,
            ptrs: Vec::with_capacity(sizes[2] as usize),
            code_base,
            chain_vals: pool::addrs(0),
            stamp: next_stamp(),
            epoch: CHAIN_NUMBERS.with(|c| c.borrow().epoch),
            span_gen: u64::MAX,
            fwd: super::forward::Memo::new(),
            walked: None,
        }
    }

    /// The lean lane's reader (`lean::prepare`): no pointer list or chain values (its plans
    /// keep node values of their own).
    fn lean(code_base: u64, sizes: [u32; 3]) -> Reader<'a> {
        Reader {
            reads: pool::pairs(sizes[0] as usize),
            words: pool::words(sizes[1] as usize),
            unread: pool::pairs(0),
            spans: [(0, 0); 8],
            next_span: 0,
            ptrs: Vec::new(),
            code_base,
            chain_vals: Vec::new(),
            stamp: next_stamp(),
            epoch: CHAIN_NUMBERS.with(|c| c.borrow().epoch),
            span_gen: u64::MAX,
            fwd: super::forward::Memo::new(),
            walked: None,
        }
    }

    /// R2: this thread's spans from its earlier preparations, while the
    /// mappings are unchanged (`mem::MAP_GEN`; `readable_span` answers the
    /// same then).
    fn load_spans(&mut self) {
        let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        R2_SPANS.with(|c| {
            let (g, spans, next) = c.get();
            if g == generation {
                self.spans = spans;
                self.next_span = next;
            }
        });
        self.span_gen = generation;
    }

    /// R2: the spans kept for this thread's next preparation.
    fn save_spans(&self) {
        R2_SPANS.with(|c| c.set((self.span_gen, self.spans, self.next_span)));
    }

    /// `ptr` of the chain numbered `id` in its plan (u32::MAX: unnumbered).
    fn chain(&mut self, id: u32, p: &'a Ptr, user: &[u32]) -> Option<u64> {
        if id == u32::MAX || !super::tune::chain_memo() {
            return self.ptr(p, user);
        }
        let i = id as usize;
        if let Some(Some(v)) = self.chain_vals.get(i) {
            return Some(*v);
        }
        let v = self.ptr(p, user)?;
        if self.chain_vals.len() <= i {
            self.chain_vals.resize(i + 1, None);
        }
        self.chain_vals[i] = Some(v);
        Some(v)
    }

    /// Whether guest memory [addr, addr + n) is readable: within a recent
    /// read's mapping, else one memory-map lookup (`readable_span` was ~7% of
    /// the recording threads' time, about 50 lookups per command, mostly
    /// from here: run 20261012-202512).
    ///
    /// `tune::fast_read`: a read inside a kept span answers here, inline (the same answer
    /// as `readable_full`, which looks in the spans first).
    #[inline(always)]
    fn readable(&mut self, addr: u64, n: u64) -> bool {
        if super::tune::fast_read() != 0 && super::tune::span_cache() {
            let end = addr.saturating_add(n);
            if self.spans.iter().any(|&(s, e)| addr >= s && end <= e) {
                return true;
            }
        }
        self.readable_full(addr, n)
    }

    #[inline(never)]
    fn readable_full(&mut self, addr: u64, n: u64) -> bool {
        let end = addr.saturating_add(n);
        if !super::tune::span_cache() {
            // The earlier behavior: the last read's mapping, two lookups.
            if addr >= self.spans[0].0 && end <= self.spans[0].1 {
                return true;
            }
            if !super::cp::guest_readable(addr, n) {
                return false;
            }
            self.spans[0] = crate::mem::readable_span(addr).unwrap_or((addr, end));
            return true;
        }
        if self.spans.iter().any(|&(s, e)| addr >= s && end <= e) {
            return true;
        }
        if !super::cp::valid(addr, n) {
            return false;
        }
        // R2: the readability map's "readable" stands without the table's
        // lock (other answers go the table's way: a mapping in progress is
        // waited for there).
        if self.span_gen != u64::MAX && crate::mem::rg_readable(addr, n) == Some(true) {
            // Its granules are readable as a whole while the mappings stay as they are: kept as a
            // span, the next read beside it answers above (the map was asked again for every read
            // of a table no span held, ~7% of Wolverine's graphics thread, 2026-12-17).
            if super::tune::granule_spans() {
                self.spans[self.next_span] = crate::mem::rg_span(addr, n);
                self.next_span = (self.next_span + 1) % self.spans.len();
            }
            return true;
        }
        match crate::mem::readable_span(addr) {
            Some((s, e)) if end <= e => {
                self.spans[self.next_span] = (s, e);
                self.next_span = (self.next_span + 1) % self.spans.len();
                true
            }
            // Across mappings with different protections: the slow check.
            Some(_) => crate::mem::readable(addr, n),
            None => false,
        }
    }

    fn u32(&mut self, addr: u64) -> Option<u32> {
        if addr % 4 != 0 {
            return None;
        }
        if !self.readable(addr, 4) {
            self.unread.push((addr, 4));
            return None;
        }
        Some(self.word(addr))
    }

    /// The word at `addr`, aligned and known to be readable.
    #[inline(always)]
    fn word(&mut self, addr: u64) -> u32 {
        match self.reads.last_mut() {
            Some(r) if r.0 + r.1 == addr => r.1 += 4,
            _ => self.reads.push((addr, 4)),
        }
        let w = self.peek(addr);
        self.words.push(w);
        w
    }

    /// `word`, not noted as read.
    #[inline(always)]
    fn peek(&mut self, addr: u64) -> u32 {
        // A copy recorded earlier leaves other words there (`gpu::forward`).
        let mem = unsafe { std::ptr::read_volatile(::platform::guestspace::host(addr as u64) as *const u32) };
        if super::tune::fast_read() != 0 { super::forward::word_or_memo(&mut self.fwd, addr, mem) } else { super::forward::word_or(addr, mem) }
    }

    /// Reads `out.len()` consecutive dwords at `addr` with one readability
    /// check; false (nothing read) if any of them is not readable.
    fn read_into(&mut self, addr: u64, out: &mut [u32]) -> bool {
        let n = 4 * out.len() as u64;
        if addr % 4 != 0 || n == 0 {
            return false;
        }
        if !self.readable(addr, n) {
            self.unread.push((addr, n));
            return false;
        }
        match self.reads.last_mut() {
            Some(r) if r.0 + r.1 == addr => r.1 += n,
            _ => self.reads.push((addr, n)),
        }
        // On hosts without guest relocation, test the table once per block rather than
        // loading its atomic address for every dword. Relocated hosts keep per-word lookup.
        if reader_uses_host_addresses() {
            for (k, o) in out.iter_mut().enumerate() {
                *o = unsafe { std::ptr::read_volatile((addr + 4 * k as u64) as *const u32) };
            }
        } else {
            for (k, o) in out.iter_mut().enumerate() {
                *o = unsafe { std::ptr::read_volatile(::platform::guestspace::host(((addr + 4 * k as u64)) as u64) as *const u32) };
            }
        }
        if super::tune::fast_read() != 0 {
            super::forward::overlay_memo(&mut self.fwd, addr, out);
        } else {
            super::forward::overlay(addr, out);
        }
        self.words.extend_from_slice(out);
        true
    }

    fn ptr(&mut self, p: &'a Ptr, user: &[u32]) -> Option<u64> {
        let mode = super::tune::chain_numbers();
        if mode != 0 && matches!(p, Ptr::Mem(..) | Ptr::Base(..) | Ptr::Words(..)) {
            if let Some(id) = chain_number(p, self.epoch) {
                let had = CHAIN_VALS.with(|c| c.borrow().get(id as usize).filter(|e| e.0 == self.stamp).map(|e| e.1));
                if let Some(v) = had {
                    if mode == 2 {
                        // (Checked: the chain resolved again the old way.)
                        let old = self.ptr_found(p, user);
                        CHAIN_CHECK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if old != Some(v) && CHAIN_CHECK[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                            crate::warn!("shaders: chain number {id} gave {v:#x}, the chain itself {old:x?} (`tune chain_numbers` 2)");
                        }
                    }
                    return Some(v);
                }
                // (Numbered: the number already finds it again within this preparation, so it is
                // resolved without the reader's own search, which hashes the whole tree. Checked,
                // the old way too, and compared.)
                let stats = super::tune::chain_stats() != 0;
                let t = (stats && CHAIN_SEEN.with(|c| {
                    c.set(c.get() + 1);
                    c.get() % 64 == 0
                }))
                .then(std::time::Instant::now);
                let v = self.ptr_direct(p, user);
                let ns = t.map(|t| t.elapsed().as_nanos() as u64);
                if mode == 2 {
                    let old = self.ptr_found(p, user);
                    CHAIN_CHECK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if old != v && CHAIN_CHECK[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                        crate::warn!("shaders: chain number {id} read directly {v:x?}, the old way {old:x?} (`tune chain_numbers` 2)");
                    }
                }
                let v = v?;
                if stats {
                    let last = CHAIN_VALS.with(|c| c.borrow().get(id as usize).filter(|e| e.0 != 0).map(|e| e.1));
                    chain_stats_note(self.stamp, last, v, ns);
                }
                CHAIN_VALS.with(|c| {
                    let mut c = c.borrow_mut();
                    if c.len() <= id as usize {
                        c.resize(id as usize + 1, (0, 0));
                    }
                    c[id as usize] = (self.stamp, v);
                });
                return Some(v);
            }
        }
        self.ptr_found(p, user)
    }

    /// A loaded or computed chain's value read anew, its inner chains through `ptr` (a numbered
    /// chain's first use in a preparation, `ptr`).
    fn ptr_direct(&mut self, p: &'a Ptr, user: &[u32]) -> Option<u64> {
        match p {
            Ptr::Mem(inner, off) | Ptr::Base(inner, off) => {
                let base = self.ptr(inner, user)? + *off as u64;
                let mut v = (self.u32(base)? as u64) | ((self.u32(base + 4)? as u64) << 32);
                if matches!(p, Ptr::Base(..)) {
                    v &= 0xFFFF_FFFF_FFFF;
                }
                Some(v)
            }
            Ptr::Words(w) => Some(self.eval(&w[0], user)? as u64 | (self.eval(&w[1], user)? as u64) << 32),
            _ => self.ptr_found(p, user),
        }
    }

    /// `ptr` without the chain numbers.
    fn ptr_found(&mut self, p: &'a Ptr, user: &[u32]) -> Option<u64> {
        match p {
            Ptr::User(i) => Some((*user.get(*i as usize)? as u64) | ((*user.get(*i as usize + 1)? as u64) << 32)),
            Ptr::Mem(inner, off) | Ptr::Base(inner, off) => {
                // The same chain object first, then an equal one elsewhere in
                // the plan.
                if let Some(&(_, _, v)) = self.ptrs.iter().find(|e| std::ptr::eq(e.0, p)) {
                    return Some(v);
                }
                let h = ptr_hash(p);
                if let Some(&(_, _, v)) = self.ptrs.iter().find(|e| e.1 == h && e.0 == p) {
                    return Some(v);
                }
                let base = self.ptr(inner, user)? + *off as u64;
                let mut v = (self.u32(base)? as u64) | ((self.u32(base + 4)? as u64) << 32);
                if matches!(p, Ptr::Base(..)) {
                    v &= 0xFFFF_FFFF_FFFF;
                }
                self.ptrs.push((p, h, v));
                Some(v)
            }
            Ptr::Pair(lo, hi, clear) => Some((*user.get(*lo as usize)? & !clear) as u64 | (*user.get(*hi as usize)? as u64 & 0xFFFF) << 32),
            Ptr::Pc(o) => Some(self.code_base + *o),
            Ptr::Words(w) => {
                // (Kept like a loaded pointer: a material's address is asked for once per texture.)
                if let Some(&(_, _, v)) = self.ptrs.iter().find(|e| std::ptr::eq(e.0, p)) {
                    return Some(v);
                }
                let h = ptr_hash(p);
                if let Some(&(_, _, v)) = self.ptrs.iter().find(|e| e.1 == h && e.0 == p) {
                    return Some(v);
                }
                let v = self.eval(&w[0], user)? as u64 | (self.eval(&w[1], user)? as u64) << 32;
                self.ptrs.push((p, h, v));
                Some(v)
            }
        }
    }

    fn eval(&mut self, p: &'a Prov, user: &[u32]) -> Option<u32> {
        match p {
            Prov::User(i) => user.get(*i as usize).copied(),
            Prov::Const(c) => Some(*c),
            Prov::Mem(ptr, off) => {
                let b = self.ptr(ptr, user)?;
                self.u32(b + *off as u64)
            }
            Prov::PtrLo(ptr, b) => Some((self.ptr(ptr, user)? + *b as u64) as u32),
            Prov::PtrHi(ptr, b) => Some(((self.ptr(ptr, user)? + *b as u64) >> 32) as u32),
            // A value the shader computes before using it (`rdna::analysis::Expr`): its leaves
            // and loads read through this reader, so they are tracked like the other words.
            Prov::Expr(e) => e.eval(&mut ExprReader { rd: self, user, record: FIRST_RECORD }),
            Prov::Record(_) => rdna::analysis::ExprEnv::leaf(&mut ExprReader { rd: self, user, record: FIRST_RECORD }, p),
            Prov::Unknown | Prov::Table(..) => None,
        }
    }
}

impl<'a> Reader<'a> {
    /// The records that `l` may read its offset from.
    fn record_count(&mut self, l: &'a rdna::analysis::BufLoad, user: &[u32]) -> u32 {
        l.reg.record().and_then(|w| Some(w.count(self.eval(&w.word1, user)?, self.eval(&w.records, user)?, self.eval(&w.from, user)?))).unwrap_or(0)
    }

    /// The offsets into a table of T#s that the records of a draw's buffer name
    /// (`Plan::table_picks`), in rising order, each once: at most as many as a table binds. An
    /// offset whose T# does not lie in the table is left out.
    ///
    /// `id`: the plan and the table's load; `size`: a T#'s bytes. The same answer as the last time for the same buffers
    /// stands while every word it was made from does (`RecordPicks`).
    fn record_picks(&mut self, id: (u64, u32), size: u32, l: &'a rdna::analysis::BufLoad, user: &[u32]) -> Vec<u32> {
        use std::sync::atomic::Ordering::Relaxed;
        let len = rdna::translate::IMAGE_TABLE_LEN as usize;
        let n = self.record_count(l, user).min(RECORDS);
        let mut env = RecordReader { rd: self, user, record: 0, leaves: Vec::new(), records: Vec::new() };
        let key = env.same_for_all(l).map(|mut k| {
            k.extend([id.0, id.1 as u64, size as u64, n as u64]);
            k
        });
        let hash = key.as_ref().map_or(0, |k| {
            let mut h = super::fx::FxHasher::default();
            k.hash(&mut h);
            h.finish()
        });
        PICK_STATS[0].fetch_add(1, Relaxed);
        if let Some(k) = &key {
            let known = picks_get(hash).filter(|m| m.key == *k).and_then(|m| {
                if !env.rd.picks_unchanged(&m) {
                    PICK_STATS[2].fetch_add(1, Relaxed);
                    return None;
                }
                env.rd.reads.extend_from_slice(&m.reads);
                env.rd.words.extend_from_slice(&m.words);
                if let Some((reads, words)) = &mut env.rd.walked {
                    reads.extend_from_slice(&m.reads);
                    words.extend_from_slice(&m.words);
                }
                Some(pool::picks_of(&m.picks))
            });
            if let Some(p) = known {
                PICK_STATS[1].fetch_add(1, Relaxed);
                return p;
            }
        }
        PICK_STATS[3].fetch_add(n as u64, Relaxed);
        if key.is_none() {
            PICK_STATS[4].fetch_add(1, Relaxed);
        }
        // (What the records are read from, apart from what was read before.)
        let before = (std::mem::take(&mut env.rd.reads), std::mem::take(&mut env.rd.words), env.rd.unread.len());
        let mut v: Vec<u32> = Vec::new();
        for record in 0..n {
            env.record = record;
            let Some(Some(at)) = l.place(size, &mut env) else { continue };
            if v.last() == Some(&at) {
                continue;
            }
            if let Err(i) = v.binary_search(&at) {
                if v.len() == len {
                    static FULL: std::sync::Once = std::sync::Once::new();
                    FULL.call_once(|| crate::warn!("gpu: a draw's records name more than {len} textures of a table: the rest are not bound"));
                    break;
                }
                v.insert(i, at);
            }
        }
        let whole = self.unread.len() == before.2;
        let reads = std::mem::replace(&mut self.reads, before.0);
        let words = std::mem::replace(&mut self.words, before.1);
        self.reads.extend_from_slice(&reads);
        self.words.extend_from_slice(&words);
        match &mut self.walked {
            Some((r, w)) if whole && key.is_some() => {
                r.extend_from_slice(&reads);
                w.extend_from_slice(&words);
            }
            w => *w = None,
        }
        if let Some(key) = key.filter(|_| whole) {
            let runs = read_runs(&reads);
            picks_put(hash, RecordPicks { key, reads, words, runs, picks: v.clone() });
        }
        v
    }

    /// What decides the picks of all of a stage's tables beside the records' words (`PickGroup`):
    /// its leaves' values. None: one cannot be read.
    fn group_key(&mut self, g: &'a PickGroup, plan_key: u64, user: &[u32]) -> Option<Vec<u64>> {
        #[cfg(test)]
        let _key_part = lean::resource_part(13);
        let unread = self.unread.len();
        let mut k = Vec::with_capacity(g.leaves.len() + 1);
        k.push(plan_key);
        for l in &g.leaves {
            let v = match l {
                PickLeaf::Word(p) => self.eval(p, user).map(u64::from),
                PickLeaf::Ptr(p) => self.ptr(p, user),
            };
            let Some(v) = v else {
                // (Perhaps of a branch no record takes: not a read that failed.)
                self.unread.truncate(unread);
                return None;
            };
            k.push(v);
        }
        Some(k)
    }

    /// The answer kept for a stage's tables under `key` while every word it was made from stands;
    /// its reads are this preparation's then.
    fn group_known(&mut self, key: &Vec<u64>, hash: u64) -> Option<Arc<GroupPicks>> {
        use std::sync::atomic::Ordering::Relaxed;
        group_note(0);
        #[cfg(test)]
        let lookup_part = lean::resource_part(14);
        let m = GROUP_PICKS[(hash >> 60) as usize].lock().map.get(&hash).cloned()?;
        #[cfg(test)]
        drop(lookup_part);
        if m.read.key != *key {
            return None;
        }
        if !self.picks_unchanged(&m.read) {
            GROUP_STATS[2].fetch_add(1, Relaxed);
            return None;
        }
        #[cfg(test)]
        let _replay_part = lean::resource_part(15);
        self.reads.extend_from_slice(&m.read.reads);
        self.words.extend_from_slice(&m.read.words);
        // (Written once a frame and entry: the line is shared.)
        let frame = super::FRAMES.load(Relaxed) as u32;
        if m.used.load(Relaxed) != frame {
            m.used.store(frame, Relaxed);
        }
        group_note(1);
        Some(m)
    }

    /// Whether the words `m` was made from are still the same (`unchanged`), each run of them
    /// looked up once (`tune picks_span`): draws of GTA VI name their textures in ~150 words
    /// apart from each other, and asking for each was a sixth of its graphics thread.
    fn picks_unchanged(&mut self, m: &RecordPicks) -> bool {
        #[cfg(test)]
        if !DEFER_PICK_COUNT.with(|c| c.get()) { return self.picks_unchanged_loop::<false>(m); }
        self.picks_unchanged_loop::<true>(m)
    }

    fn picks_unchanged_loop<const DEFER: bool>(&mut self, m: &RecordPicks) -> bool {
        #[cfg(test)]
        let _validation_part = lean::resource_part(16);
        if !super::tune::picks_span() || super::tune::fast_read() != 1 {
            return self.unchanged(&m.reads, &m.words);
        }
        let (mut at, mut words) = (0, &m.words[..]);
        for r in &m.runs {
            let reads = &m.reads[at..r.end];
            at = r.end;
            // The clear fast proof does not need this count. Only forwarding fallback does.
            let counted = if DEFER { None } else {
                Some(reads.iter().map(|r| (r.1 / 4) as usize).sum::<usize>())
            };
            #[cfg(test)]
            let mapping_part = lean::resource_part(17);
            let clear = self.readable(r.lo, r.hi - r.lo) && self.fwd.clear_of(r.lo, r.hi);
            #[cfg(test)]
            drop(mapping_part);
            let same = clear.then(|| same_words_shape(reads, words, r.one_word));
            // (A copy recorded meanwhile: asked word by word.)
            match same {
                Some(rest) if self.fwd.clear_of(r.lo, r.hi) => match rest {
                    Some(rest) => words = rest,
                    None => return false,
                },
                _ => {
                    let n = counted.unwrap_or_else(|| {
                        reads.iter().map(|r| (r.1 / 4) as usize).sum()
                    });
                    let Some((want, after)) = words.split_at_checked(n) else { return false };
                    if !self.unchanged(reads, want) {
                        return false;
                    }
                    words = after;
                }
            }
        }
        true
    }

    /// Whether the words at `reads` are still `words`, as this reader would take them.
    fn unchanged(&mut self, reads: &[(u64, u64)], words: &[u32]) -> bool {
        let mut w = words.iter();
        reads.iter().all(|&(a, n)| self.readable(a, n) && (a..a + n).step_by(4).all(|a| w.next() == Some(&self.peek(a))))
    }

    /// The dwords of a descriptor read whole from a buffer at one run-time offset
    /// (`rdna::analysis::BufLoad`), that offset evaluated once; false: not of that form, or not
    /// readable.
    ///
    /// `whole`: that the descriptor is of that form (`picked_whole`), when known.
    fn picked(&mut self, dwords: &'a [Prov], whole: Option<bool>, user: &[u32], out: &mut [u32]) -> bool {
        if !whole.unwrap_or_else(|| picked_whole(dwords)) {
            return false;
        }
        let Some(first) = buf_load(&dwords[0]) else { return false };
        match first.place(4 * dwords.len() as u32, &mut ExprReader { rd: self, user, record: FIRST_RECORD }) {
            Some(Some(at)) => self.ptr(&first.base, user).is_some_and(|b| self.read_into(b + at as u64, out)),
            Some(None) => {
                out.fill(0);
                true
            }
            None => false,
        }
    }
}

/// The buffer load a descriptor's dword is.
fn buf_load(p: &Prov) -> Option<&rdna::analysis::BufLoad> {
    match p {
        Prov::Expr(e) => match &**e {
            rdna::analysis::Expr::Buf(l) => Some(l),
            _ => None,
        },
        _ => None,
    }
}

/// Whether a descriptor's dwords are read one after the other at one run-time offset
/// (`Reader::picked`).
fn picked_whole(dwords: &[Prov]) -> bool {
    let Some(first) = dwords.first().and_then(buf_load) else { return false };
    dwords.iter().enumerate().all(|(k, p)| buf_load(p).is_some_and(|l| l.at == first.at.wrapping_add(4 * k as u32) && l.base == first.base && l.reg == first.reg))
}

/// `ExprReader::record`: the one each word names as read (`RecordWord::first`).
const FIRST_RECORD: u32 = u32::MAX;

/// Resource `i`'s descriptor words, one by one through `rd` (when not read as one block): the
/// full path's rules, shared with the lean path's for words it has no rule of its own for
/// (`shaders_lean`, `DS_LEAN_EXPR`). `whole`: `picked_whole` of it, when known. Err: the word that
/// could not be resolved.
pub(super) fn resource_words<'a>(rd: &mut Reader<'a>, plan: &'a rdna::analysis::Plan, i: usize, whole: Option<bool>, user: &[u32], w: &mut [u32; 8]) -> Result<(), usize> {
    let res = &plan.resources[i];
    let n = res.dwords.len().min(8);
    // (A T# picked from an array by the draw's constants: its offset worked out once.)
    let picked = res.kind == ResKind::Image && matches!(res.dwords[0], Prov::Expr(_));
    if picked && rd.picked(&res.dwords, whole, user, &mut w[..n]) {
        return Ok(());
    }
    for (k, p) in res.dwords.iter().enumerate() {
        match rd.eval(p, user) {
            Some(v) => w[k] = v,
            // A buffer the program only reaches through a branch, behind a pointer to
            // nothing: this draw does not take the branch (on the console the read
            // would fault), so a null descriptor serves.
            None if plan.conditional.get(i).copied().unwrap_or(false) && matches!(res.kind, ResKind::Buffer | ResKind::Global | ResKind::Sampler) => {
                *w = [0; 8];
                break;
            }
            None if picked => {
                *w = [0; 8];
                break;
            }
            None => return Err(k),
        }
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Leaves and loads of expressions followed as trees (`ExprReader`) on this thread.
    static LEAVES_MADE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// `Reader` as the environment of draw-time expressions.
struct ExprReader<'r, 'a, 'u> {
    rd: &'r mut Reader<'a>,
    user: &'u [u32],
    /// The record that `Prov::Record` words are read from.
    record: u32,
}

impl<'a> rdna::analysis::ExprEnv<'a> for ExprReader<'_, 'a, '_> {
    fn leaf(&mut self, p: &'a Prov) -> Option<u32> {
        #[cfg(test)]
        LEAVES_MADE.with(|c| c.set(c.get() + 1));
        let Prov::Record(w) = p else { return self.rd.eval(p, self.user) };
        // (Past the last record a read gives 0.)
        let (word1, records, from) = (self.rd.eval(&w.word1, self.user)?, self.rd.eval(&w.records, self.user)?, self.rd.eval(&w.from, self.user)?);
        let record = if self.record == FIRST_RECORD { self.rd.eval(&w.first, self.user)? } else { self.record };
        let Some(at) = w.place(record, word1, records, from) else { return Some(0) };
        let b = self.rd.ptr(&w.base, self.user)?;
        self.rd.u32(b + at)
    }
    fn load(&mut self, ptr: &'a Ptr, offset: u32) -> Option<u32> {
        #[cfg(test)]
        LEAVES_MADE.with(|c| c.set(c.get() + 1));
        let b = self.rd.ptr(ptr, self.user)?;
        self.rd.u32(b.wrapping_add(offset as u64))
    }
}

/// An expression's values for one record of a draw after another: what is the same for each of
/// them is read once (the descriptors of the buffers, a whole buffer's readability). Read anew
/// for every record it was a third of the graphics thread in Wolverine, whose draws name their
/// textures in up to 1024 records (2026-12-17).
struct RecordReader<'r, 'a, 'u> {
    rd: &'r mut Reader<'a>,
    user: &'u [u32],
    record: u32,
    /// Leaves of no record, by their place in the plan, and their values.
    leaves: Vec<(&'a Prov, Option<u32>)>,
    records: Vec<(&'a rdna::analysis::RecordWord, Option<RecordWords>)>,
}

/// Where the records' words lie.
#[derive(Clone, Copy)]
struct RecordWords {
    base: u64,
    word1: u32,
    records: u32,
    from: u32,
    /// The bytes known to be readable.
    span: (u64, u64),
}

/// The textures a draw's records named, and what that was read from. Draw after draw takes its
/// records from the same few buffers, and walking them was a quarter of the graphics thread in
/// Wolverine; comparing the words again costs a twentieth of it (2026-12-17).
struct RecordPicks {
    /// `RecordReader::same_for_all`, the plan, the load and the number of records.
    key: Vec<u64>,
    reads: Vec<(u64, u64)>,
    words: Vec<u32>,
    /// `read_runs` of `reads`.
    runs: Vec<ReadRun>,
    picks: Vec<u32>,
}

impl RecordPicks {
    fn bytes(&self) -> usize {
        64 + self.key.capacity() * 8 + self.reads.capacity() * 16 + self.words.capacity() * 4 + self.picks.capacity() * 4 + self.runs.capacity() * 8
    }
}

/// Bytes a cache of `RecordPicks` keeps at most (a thread's, or one shard of the shared one in
/// four of it) before it starts again: kept by count only, Demon's Souls' grew by ~8 MiB a minute
/// for good (their words: tables of thousands of records; leak1 2026-12-19).
const PICKS_BYTES: usize = 16 << 20;

/// Neighbouring ranges of a list of reads: the span they lie in and where they end in the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadRun {
    lo: u64,
    hi: u64,
    end: usize,
    /// Every range in this run contains exactly one dword. Fixed when the proof is made.
    one_word: bool,
}

/// `reads` as runs of ranges at most 64 KiB apart: whether a run may be read is asked once.
fn read_runs(reads: &[(u64, u64)]) -> Vec<ReadRun> {
    const GAP: u64 = 64 << 10;
    let mut v: Vec<ReadRun> = Vec::new();
    for (i, &(a, n)) in reads.iter().enumerate() {
        match v.last_mut() {
            Some(r) if a + n + GAP >= r.lo && a <= r.hi + GAP => {
                r.lo = r.lo.min(a);
                r.hi = r.hi.max(a + n);
                r.end = i + 1;
                r.one_word &= n == 4;
            }
            _ => v.push(ReadRun { lo: a, hi: a + n, end: i + 1, one_word: n == 4 }),
        }
    }
    v
}

/// Whether guest memory holds `words` at `reads` (all of it readable); the words left over.
#[cfg(test)]
thread_local! { pub(super) static DIRECT_PICKS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) }; }
#[cfg(test)]
thread_local! { pub(super) static DEFER_PICK_COUNT: std::cell::Cell<bool> = const { std::cell::Cell::new(true) }; }
#[cfg(test)]
thread_local! { pub(super) static ONE_WORD_PICKS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) }; }

#[cfg(test)]
fn same_words<'w>(reads: &[(u64, u64)], words: &'w [u32]) -> Option<&'w [u32]> {
    same_words_shape(reads, words, false)
}

fn same_words_shape<'w>(reads: &[(u64, u64)], words: &'w [u32], one_word: bool) -> Option<&'w [u32]> {
    // The same timer surrounds both comparisons; no per-arm or per-word timing checks.
    #[cfg(test)]
    let _words_part = lean::resource_part(18);
    #[cfg(test)]
    let one_word = one_word && ONE_WORD_PICKS.with(|c| c.get());
    let direct = ::platform::guestspace::table() == 0;
    #[cfg(test)]
    let direct = direct && DIRECT_PICKS.with(|c| c.get());
    if one_word {
        if direct { same_one_word_loop::<true>(reads, words) } else { same_one_word_loop::<false>(reads, words) }
    } else if direct {
        same_words_loop::<true>(reads, words)
    } else {
        same_words_loop::<false>(reads, words)
    }
}

#[inline]
fn same_one_word_loop<'w, const DIRECT: bool>(reads: &[(u64, u64)], words: &'w [u32]) -> Option<&'w [u32]> {
    let mut rest = words;
    for &(a, _) in reads {
        // Check one prefix word at a time, just as the general loop does. Even an
        // incomplete proof reads its valid prefix in order before refusing its tail.
        let (&want, after) = rest.split_first()?;
        // SAFETY: the caller checked readability; the run's shape was fixed by read_runs.
        if unsafe { std::ptr::read_volatile((if DIRECT { a } else { ::platform::guestspace::host(a) }) as *const u32) } != want {
            return None;
        }
        rest = after;
    }
    Some(rest)
}

#[inline]
fn same_words_loop<'w, const DIRECT: bool>(reads: &[(u64, u64)], words: &'w [u32]) -> Option<&'w [u32]> {
    let mut rest = words;
    for &(a, n) in reads {
        let (want, after) = rest.split_at_checked((n / 4) as usize)?;
        for (j, &w) in want.iter().enumerate() {
            // SAFETY: readable, as the caller checked.
            if unsafe { std::ptr::read_volatile((if DIRECT { a + 4 * j as u64 } else { ::platform::guestspace::host(a + 4 * j as u64) }) as *const u32) } != w {
                return None;
            }
        }
        rest = after;
    }
    Some(rest)
}

#[cfg(test)]
mod read_run_tests {
    use super::*;

    #[test]
    fn ranges_near_each_other_are_one_run() {
        let far = 0x100_0000;
        let v = read_runs(&[(0x1000, 4), (0x1040, 4), (0x800, 8), (far, 4), (far + 64, 4)]);
        assert_eq!(v, [ReadRun { lo: 0x800, hi: 0x1044, end: 3, one_word: false }, ReadRun { lo: far, hi: far + 68, end: 5, one_word: true }]);
        assert!(read_runs(&[]).is_empty());
    }

    #[test]
    fn one_word_runs_keep_prefixes_mismatches_and_suffixes() {
        let mem: Vec<u32> = (0..64).map(|i| i * 19 + 7).collect();
        let base = mem.as_ptr() as u64;
        for direct in [false, true] {
        DIRECT_PICKS.with(|c| c.set(direct));
        for reads in [vec![], vec![(base, 0)], vec![(base, 4)],
                      vec![(base, 4), (base + 160, 4), (base, 4)],
                      vec![(base, 4), (base + 160, 8)],
                      vec![(base, 0), (base + 160, 8)]] {
            let runs = read_runs(&reads);
            let mut at = 0;
            for r in &runs {
                assert_eq!(r.one_word, reads[at..r.end].iter().all(|r| r.1 == 4));
                at = r.end;
            }
            let expected: Vec<u32> = reads.iter().flat_map(|&(a, n)| {
                let i = ((a - base) / 4) as usize;
                mem[i..i + (n / 4) as usize].iter().copied()
            }).collect();
            for length in 0..=expected.len() + 2 {
                for mismatch in [None, Some(0), expected.len().checked_sub(1)] {
                    let mut words = expected.clone(); words.resize(length, 99);
                    if let Some(i) = mismatch.filter(|&i| i < words.len()) { words[i] ^= 1; }
                    let one_word = reads.iter().all(|r| r.1 == 4);
                    assert_eq!(same_words_shape(&reads, &words, one_word), same_words(&reads, &words));
                }
            }
        }
        }
        DIRECT_PICKS.with(|c| c.set(true));
    }

    #[test]
    fn deferred_count_preserves_clear_and_fallback_proofs() {
        let mem: Vec<u32> = (0..64).map(|i| i * 17 + 3).collect();
        let base = mem.as_ptr() as u64;
        let reads = vec![(base, 8), (base + 160, 12)];
        let expected = vec![mem[0], mem[1], mem[40], mem[41], mem[42]];
        for fallback in [false, true] {
            for length in 0..=expected.len() + 1 {
                for mismatch in [None, Some(0), Some(4)] {
                    let mut words = expected.clone();
                    words.resize(length, 99);
                    if let Some(i) = mismatch.filter(|&i| i < words.len()) { words[i] ^= 1; }
                    let mut proof = RecordPicks { key: Vec::new(), runs: read_runs(&reads), reads: reads.clone(), words, picks: Vec::new() };
                    if fallback { proof.runs[0].lo = 0; }
                    let answers = [false, true].map(|defer| {
                        let mut rd = Reader::new(0);
                        rd.spans[0] = (base, base + 172);
                        if fallback {
                            // A run's broad span need not be mapped although each read is.
                            // Force that refusal without reading outside either live buffer range.
                            rd.spans[0] = (base, base + 8);
                            rd.spans[1] = (base + 160, base + 172);
                            assert!(!rd.readable(proof.runs[0].lo, proof.runs[0].hi));
                        }
                        let result = if defer { rd.picks_unchanged_loop::<true>(&proof) }
                                     else { rd.picks_unchanged_loop::<false>(&proof) };
                        (result, rd.reads, rd.words, rd.unread)
                    });
                    assert_eq!(answers[0], answers[1], "fallback={fallback} length={length} mismatch={mismatch:?}");
                    assert_eq!(answers[1].0, length >= expected.len() && mismatch.is_none());
                }
            }
        }
    }

    #[test]
    fn a_changed_word_is_seen_wherever_it_lies() {
        let mut mem: Vec<u32> = (0..64).collect();
        let at = |m: &Vec<u32>, i: usize| m.as_ptr() as u64 + 4 * i as u64;
        let reads = [(at(&mem, 0), 8), (at(&mem, 20), 4), (at(&mem, 40), 12)];
        let words = [0, 1, 20, 40, 41, 42];
        assert_eq!(same_words(&reads, &words), Some(&[][..]));
        for i in [1, 20, 42] {
            let was = std::mem::replace(&mut mem[i], 99);
            assert_eq!(same_words(&reads, &words), None);
            mem[i] = was;
        }
        // (A word nobody read may change.)
        mem[21] = 7;
        assert_eq!(same_words(&reads, &words), Some(&[][..]));
        // Fewer words than the ranges hold: not the same.
        assert_eq!(same_words(&reads, &words[..5]), None);
    }
}

thread_local! {
    static RECORD_PICKS: std::cell::RefCell<HashMap<u64, Arc<RecordPicks>, std::hash::BuildHasherDefault<super::fx::FxHasher>>> = std::cell::RefCell::new(HashMap::default());
    static RECORD_PICKS_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
static SHARED_PICKS_BYTES: [std::sync::atomic::AtomicUsize; 16] = [const { std::sync::atomic::AtomicUsize::new(0) }; 16];

/// `RecordPicks` of every recording thread (`tune shared_picks`), in shards by hash: the parallel
/// workers take a frame's draws in other shares each frame, so a thread's own answers mostly
/// missed (31% of Wolverine's tables were answered as the last time, 2026-12-17).
static SHARED_PICKS: [Mutex<Option<HashMap<u64, Arc<RecordPicks>, std::hash::BuildHasherDefault<super::fx::FxHasher>>>>; 16] = [const { Mutex::new(None) }; 16];

/// The answer kept for `hash` (`record_picks`).
fn picks_get(hash: u64) -> Option<Arc<RecordPicks>> {
    if super::tune::shared_picks() {
        return SHARED_PICKS[(hash >> 60) as usize].lock().as_ref()?.get(&hash).cloned();
    }
    RECORD_PICKS.with(|c| c.borrow().get(&hash).cloned())
}

/// Keeps an answer for `hash` (`record_picks`).
fn picks_put(hash: u64, m: RecordPicks) {
    // (Wolverine's frames ask for ~2500 tables.)
    let n = m.bytes();
    let m = Arc::new(m);
    if super::tune::shared_picks() {
        let shard = (hash >> 60) as usize;
        let mut g = SHARED_PICKS[shard].lock();
        let c = g.get_or_insert_with(HashMap::default);
        let b = &SHARED_PICKS_BYTES[shard];
        if c.len() >= 16384 / 4 || b.load(std::sync::atomic::Ordering::Relaxed) + n > PICKS_BYTES / 4 {
            c.clear();
            b.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(old) = c.insert(hash, m) {
            b.fetch_sub(old.bytes().min(b.load(std::sync::atomic::Ordering::Relaxed)), std::sync::atomic::Ordering::Relaxed);
        }
        b.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    RECORD_PICKS.with(|c| {
        let mut c = c.borrow_mut();
        let mut b = RECORD_PICKS_BYTES.get();
        if c.len() >= 16384 || b + n > PICKS_BYTES {
            c.clear();
            b = 0;
        }
        if let Some(old) = c.insert(hash, m) {
            b = b.saturating_sub(old.bytes());
        }
        RECORD_PICKS_BYTES.set(b + n);
    });
}

/// What the records' words do not decide of the textures that all tables of a stage name
/// (`Plan::table_picks`): where the records lie and how many there are, each value once. GTA VI's
/// materials pick from one table of every texture, through other words of the same few records for
/// each kind of texture: up to 27 tables a stage, and each read the same descriptors, took a lock
/// and compared its words (~10 us a pixel stage, 2026-12-19).
struct PickGroup {
    leaves: Vec<PickLeaf>,
}

#[derive(Debug, PartialEq)]
enum PickLeaf {
    Word(Prov),
    Ptr(Ptr),
}

impl PickGroup {
    /// None: fewer than two such tables, or a value nothing here reads.
    fn of(plan: &Plan) -> Option<PickGroup> {
        let mut pcs: Vec<u32> = plan.resources.iter().filter(|r| r.kind == ResKind::ImageTable && !r.written).filter_map(|r| r.table).filter(|pc| plan.table_picks.contains_key(pc)).collect();
        pcs.sort_unstable();
        pcs.dedup();
        if pcs.len() < 2 {
            return None;
        }
        let mut leaves: Vec<PickLeaf> = Vec::new();
        let mut known = true;
        for l in pcs.iter().map(|pc| &plan.table_picks[pc]) {
            let mut put = |l: PickLeaf| {
                if !leaves.contains(&l) {
                    leaves.push(l);
                }
            };
            let mut word = |p: &Prov| match p {
                Prov::Const(_) => {}
                Prov::Unknown | Prov::Table(..) | Prov::Expr(_) | Prov::Record(_) => known = false,
                p => put(PickLeaf::Word(p.clone())),
            };
            let mut ptrs: Vec<Ptr> = Vec::new();
            word(&l.word1);
            word(&l.records);
            l.reg.visit(&mut |p, q| {
                match p {
                    Some(Prov::Record(w)) => {
                        word(&w.word1);
                        word(&w.records);
                        word(&w.from);
                        ptrs.push(w.base.clone());
                    }
                    Some(p) => word(p),
                    None => {}
                }
                ptrs.extend(q.cloned());
            });
            ptrs.into_iter().for_each(|p| put(PickLeaf::Ptr(p)));
        }
        known.then_some(PickGroup { leaves })
    }
}

/// The picks of all of a stage's tables and what they were read from.
struct GroupPicks {
    /// (Its `picks` are empty.)
    read: RecordPicks,
    tables: Vec<TablePicks>,
    /// The frame of its last use.
    used: std::sync::atomic::AtomicU32,
}

/// A table by its load: the records its offset may come from, and the offsets they name.
struct TablePicks {
    load: u32,
    records: u32,
    picks: Vec<u32>,
}

impl GroupPicks {
    fn table(&self, load: u32) -> Option<&TablePicks> {
        self.tables.iter().find(|t| t.load == load)
    }

    /// About what it takes of memory.
    fn bytes(&self) -> usize {
        let r = &self.read;
        std::mem::size_of::<Self>() + 8 * r.key.len() + 16 * r.reads.len() + 4 * r.words.len() + std::mem::size_of::<ReadRun>() * r.runs.len() + self.tables.iter().map(|t| std::mem::size_of::<TablePicks>() + 4 * t.picks.len()).sum::<usize>()
    }
}

/// A shard of `GROUP_PICKS` and the bytes its entries take.
struct GroupShard {
    map: std::collections::BTreeMap<u64, Arc<GroupPicks>>,
    bytes: usize,
}

/// What a shard holds at most (32 MiB in all).
const GROUP_SHARD_BYTES: usize = 2 << 20;

impl GroupShard {
    /// Adds an entry. A full shard first drops what no draw asked for in the last frames (a title
    /// that writes its records at a new place each frame leaves the old ones behind), and is
    /// emptied when that frees less than half of it.
    fn put(&mut self, hash: u64, m: Arc<GroupPicks>, frame: u32, most: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        let n = m.bytes();
        if self.bytes + n > most {
            self.map.retain(|_, e| frame.wrapping_sub(e.used.load(Relaxed)) <= 3);
            self.bytes = self.map.values().map(|e| e.bytes()).sum();
            if self.bytes + n > most / 2 {
                self.map.clear();
                self.bytes = 0;
            }
        }
        if let Some(old) = self.map.insert(hash, m) {
            self.bytes -= old.bytes();
        }
        self.bytes += n;
    }
}

/// `GroupPicks` of every recording thread, in shards by hash.
static GROUP_PICKS: [Mutex<GroupShard>; 16] = [const { Mutex::new(GroupShard { map: std::collections::BTreeMap::new(), bytes: 0 }) }; 16];

/// [stages asked for, answered as before, not for a changed word, kept, tables that differed from
/// their own answer (`tune group_picks` 2)].
static GROUP_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// One more for `GROUP_STATS[k]` (0 or 1), added by the thread in sixty-fours: all recording
/// threads count here, a few thousand times a frame.
fn group_note(k: usize) {
    thread_local! {
        static N: std::cell::Cell<[u32; 2]> = const { std::cell::Cell::new([0; 2]) };
    }
    N.with(|c| {
        let mut n = c.get();
        n[k] += 1;
        if n[k] == 64 {
            GROUP_STATS[k].fetch_add(64, std::sync::atomic::Ordering::Relaxed);
            n[k] = 0;
        }
        c.set(n);
    });
}

fn group_put(key: Vec<u64>, hash: u64, walked: (Vec<(u64, u64)>, Vec<u32>), tables: Vec<TablePicks>) {
    let Some((reads, words)) = each_word_once(&walked.0, &walked.1) else { return };
    let runs = read_runs(&reads);
    let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed) as u32;
    let m = Arc::new(GroupPicks { read: RecordPicks { key, reads, words, runs, picks: Vec::new() }, tables, used: std::sync::atomic::AtomicU32::new(frame) });
    GROUP_PICKS[(hash >> 60) as usize].lock().put(hash, m, frame, GROUP_SHARD_BYTES);
    GROUP_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Ranges of words read, in rising order, each word once. None: a word was read twice and
/// changed in between.
fn each_word_once(reads: &[(u64, u64)], words: &[u32]) -> Option<(Vec<(u64, u64)>, Vec<u32>)> {
    let at = reads.iter().flat_map(|&(a, n)| (a..a + n).step_by(4));
    let mut v: Vec<(u64, u32)> = at.zip(words.iter().copied()).collect();
    v.sort_unstable();
    v.dedup();
    if v.windows(2).any(|w| w[0].0 == w[1].0) {
        return None;
    }
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for &(a, _) in &v {
        match ranges.last_mut() {
            Some(r) if r.0 + r.1 == a => r.1 += 4,
            _ => ranges.push((a, 4)),
        }
    }
    Some((ranges, v.into_iter().map(|x| x.1).collect()))
}

/// [draws asked for, answered as before, not for a changed word, records walked].
static PICK_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Status line of `RecordPicks`.
/// Of tables picked by a branch-bounded record (`base_picks`): bound by their picks, and learned
/// instead because they named none, more than a list holds, or words a batch not finished writes.
static BASE_PICKS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The picks of table `i` of program `addr`, picked by a branch-bounded record
/// (`BufLoad::by_branch`), if they stand; `reads`: what they were read from. None (learned as
/// before, counted, named once per program and reason): none named; more than the list holds
/// beside its empty last entry; or a batch not finished writes a word they were read from (the
/// card writes the records, and the values read are old). (A batch still being recorded may write
/// them too: nothing tells that here.)
fn base_picks(addr: u64, i: usize, p: Vec<u32>, reads: &[(u64, u64)]) -> Option<Vec<u32>> {
    use std::sync::atomic::Ordering::Relaxed;
    let busy = || reads.iter().find_map(|&(a, n)| super::exec::pending_writes(a, n));
    let why = if p.is_empty() {
        Some((1, "its records name no entry".to_string()))
    } else if p.len() >= rdna::translate::IMAGE_TABLE_LEN as usize {
        Some((2, format!("its records name {} entries, more than {} beside the empty one", p.len(), rdna::translate::IMAGE_TABLE_LEN - 1)))
    } else {
        busy().map(|b| (3, format!("batch {b}, not finished, writes a word they were read from")))
    };
    let Some((k, why)) = why else {
        BASE_PICKS[0].fetch_add(1, Relaxed);
        return Some(p);
    };
    BASE_PICKS[k].fetch_add(1, Relaxed);
    static TOLD: Mutex<Vec<(u64, usize, usize)>> = Mutex::new(Vec::new());
    let mut told = TOLD.lock();
    if !told.contains(&(addr, i, k)) && told.len() < 256 {
        told.push((addr, i, k));
        crate::info!("shaders: program {addr:#x} table {i}: entries picked by a bounded record learned instead: {why}");
    }
    None
}

pub(crate) fn record_picks_line() -> String {
    let [asked, kept, changed, walked, keyless] = [0, 1, 2, 3, 4].map(|i| PICK_STATS[i].load(std::sync::atomic::Ordering::Relaxed));
    if asked == 0 {
        return String::new();
    }
    let [stages, whole, moved, put, differ] = [0, 1, 2, 3, 4].map(|i| GROUP_STATS[i].load(std::sync::atomic::Ordering::Relaxed));
    let (held, bytes) = GROUP_PICKS.iter().fold((0, 0), |(n, b), g| {
        let g = g.lock();
        (n + g.map.len(), b + g.bytes)
    });
    let [bound, none, many, busy] = [0, 1, 2, 3].map(|i| BASE_PICKS[i].load(std::sync::atomic::Ordering::Relaxed));
    format!("    textures named by a draw's records: {asked} tables, {kept} as the last time, {changed} with a changed word, {keyless} not to be kept; {walked} records walked; all tables of a stage at once (`tune group_picks`): {stages} stages, {whole} as the last time, {moved} with a changed word, {put} kept, {held} of them now ({} MiB), {differ} tables different from their own answer; bounded by a branch (`tune pick_base`): {bound} bound, learned instead: {none} naming none, {many} too many, {busy} still written\n", bytes >> 20)
}

impl<'a> RecordReader<'_, 'a, '_> {
    /// The values `l` takes from no record: where its buffers lie and how large they are, read
    /// once here. With the records' words they decide every answer. None: one cannot be read.
    fn same_for_all(&mut self, l: &'a rdna::analysis::BufLoad) -> Option<Vec<u64>> {
        use rdna::analysis::ExprEnv;
        let unread = self.rd.unread.len();
        let mut v: Vec<u64> = Vec::new();
        let mut known = true;
        let mut note = |p: Option<&'a Prov>, q: Option<&'a Ptr>| {
            let mut put = |x: Option<u64>| match x {
                Some(x) => v.push(x),
                None => known = false,
            };
            match p {
                Some(Prov::Record(w)) => {
                    let r = self.record_words(w);
                    put(r.map(|r| r.base));
                    put(r.map(|r| (r.word1 as u64) << 32 | r.records as u64));
                    put(r.map(|r| r.from as u64));
                }
                Some(p) => put(self.leaf(p).map(u64::from)),
                None => {}
            }
            if let Some(q) = q {
                put(self.rd.ptr(q, self.user));
            }
        };
        note(Some(&l.word1), None);
        note(Some(&l.records), None);
        l.reg.visit(&mut note);
        if !known {
            // (Perhaps of a branch no record takes: not a read that failed.)
            self.rd.unread.truncate(unread);
        }
        known.then_some(v)
    }

    fn record_words(&mut self, w: &'a rdna::analysis::RecordWord) -> Option<RecordWords> {
        if let Some(&(_, v)) = self.records.iter().find(|e| std::ptr::eq(e.0, w)) {
            return v;
        }
        let v = (|| {
            let (word1, records, from) = (self.rd.eval(&w.word1, self.user)?, self.rd.eval(&w.records, self.user)?, self.rd.eval(&w.from, self.user)?);
            let base = self.rd.ptr(&w.base, self.user)?;
            // (Asked for the whole buffer at once; a part of it alone: word by word.)
            let end = base.saturating_add(records as u64 * ((word1 >> 16 & 0x3FFF) as u64).max(1));
            let span = if end > base && base % 4 == 0 && self.rd.readable(base, end - base) { (base, end) } else { (0, 0) };
            Some(RecordWords { base, word1, records, from, span })
        })();
        self.records.push((w, v));
        v
    }
}

impl<'a> rdna::analysis::ExprEnv<'a> for RecordReader<'_, 'a, '_> {
    fn leaf(&mut self, p: &'a Prov) -> Option<u32> {
        match p {
            Prov::User(i) => self.user.get(*i as usize).copied(),
            Prov::Const(c) => Some(*c),
            Prov::Record(w) => {
                let r = self.record_words(w)?;
                // (Past the last record a read gives 0.)
                let Some(at) = w.place(self.record, r.word1, r.records, r.from) else { return Some(0) };
                let a = r.base + at;
                if a % 4 == 0 && a >= r.span.0 && a + 4 <= r.span.1 {
                    Some(self.rd.word(a))
                } else {
                    self.rd.u32(a)
                }
            }
            _ => {
                if let Some(&(_, v)) = self.leaves.iter().find(|e| std::ptr::eq(e.0, p)) {
                    return v;
                }
                let v = self.rd.eval(p, self.user);
                self.leaves.push((p, v));
                v
            }
        }
    }
    fn load(&mut self, ptr: &'a Ptr, offset: u32) -> Option<u32> {
        let b = self.rd.ptr(ptr, self.user)?;
        self.rd.u32(b.wrapping_add(offset as u64))
    }
}

#[cfg(test)]
#[test]
fn records_name_their_textures_as_read_one_by_one() {
    use rdna::analysis::{BinOp, BufLoad, Expr, RecordWord};
    // 100 records of 16 bytes, the second word of each a texture's number; a table of 40 T#s.
    let mut mem: Vec<u32> = (0..400u32).map(|i| if i % 4 == 1 { i * 7 % 45 } else { 0xFFFF_FFFF }).collect();
    let base = mem.as_ptr() as u64;
    let user = [base as u32, (base >> 32) as u32, 16 << 16, 100];
    let number = Prov::Record(rdna::analysis::Shared::new(RecordWord { base: Ptr::User(0), word1: Prov::User(2), records: Prov::User(3), at: 4, step: 0, from: Prov::Const(0), first: Prov::Const(0), most: rdna::analysis::LIST }));
    let l = BufLoad {
        base: Ptr::User(0),
        word1: Prov::Const(32 << 16),
        records: Prov::Const(40),
        at: 0,
        reg: Expr::Bin(BinOp::Shl, rdna::analysis::Shared::new(Expr::Leaf(number)), rdna::analysis::Shared::new(Expr::Leaf(Prov::Const(5)))),
    };
    let reader = || {
        let mut rd = Reader::new(0);
        rd.spans[0] = (base, base + 1600);
        rd
    };
    let mut want: Vec<u32> = Vec::new();
    let mut one = reader();
    for record in 0..100 {
        want.extend(l.place(32, &mut ExprReader { rd: &mut one, user: &user, record }).flatten());
    }
    want.sort_unstable();
    want.dedup();
    let mut rd = reader();
    assert_eq!(rd.record_picks((1, 2), 32, &l, &user), want);
    assert!(want.len() > 20 && want.iter().all(|at| at % 32 == 0 && *at < 40 * 32));
    // Every record's word is among the reads, for the hazards and the staleness check.
    assert_eq!((rd.reads.len(), rd.words.len()), (100, 100));
    // Asked again: the same, with the same reads; and not once a word has changed.
    let mut again = reader();
    assert_eq!(again.record_picks((1, 2), 32, &l, &user), want);
    assert_eq!((&again.reads, &again.words), (&rd.reads, &rd.words));
    for k in 0..100 {
        unsafe { std::ptr::write_volatile(mem.as_mut_ptr().add(4 * k + 1), 3) };
    }
    assert_eq!(reader().record_picks((1, 2), 32, &l, &user), [3 * 32]);
    // The last entry's second half, the end of the table: a 128-bit T# lies in it, a whole one not.
    unsafe { std::ptr::write_volatile(mem.as_mut_ptr().add(1), 39) };
    let half = BufLoad { at: 16, ..l };
    // One plan/load can name both T# sizes: neither cached answer may stand for the other.
    assert_eq!(reader().record_picks((1, 3), 16, &half, &user), [3 * 32 + 16, 39 * 32 + 16]);
    assert_eq!(reader().record_picks((1, 3), 32, &half, &user), [3 * 32 + 16]);
    assert_eq!(reader().record_picks((1, 3), 16, &half, &user), [3 * 32 + 16, 39 * 32 + 16]);
}

#[cfg(test)]
#[test]
fn a_ring_base_and_bounded_records_name_their_textures() {
    use rdna::analysis::{BinOp, BufLoad, CmpOp, Expr, RecordWord, Shared};
    // 8 records of 16 bytes, word 0 an index << 22 (0..5, of which 4 and 5 are past the count);
    // at word 64 a list: its count (4) at +0x10, the ring's base (1000) at +0x18, entry i's word
    // (10 + i) at +0x28 + 0x60 i: what `rdna::analysis` makes of such a program (its test
    // `a_branch_bounded_record_and_a_base_pick_textures`).
    let mut mem: Vec<u32> = vec![0; 64 + 0x200];
    for r in 0..8 {
        mem[4 * r] = ((r % 6) as u32) << 22;
    }
    mem[64 + 4] = 4;
    mem[64 + 6] = 1000;
    for i in 0..6 {
        mem[64 + (0x28 + 0x60 * i) / 4] = 10 + i as u32;
    }
    let base = mem.as_ptr() as u64;
    let list = base + 256;
    let user = [base as u32, (base >> 32) as u32, 16 << 16, 8, list as u32, (list >> 32) as u32];
    let record = Expr::Leaf(Prov::Record(Shared::new(RecordWord { base: Ptr::User(0), word1: Prov::User(2), records: Prov::User(3), at: 0, step: 0, from: Prov::Const(0), first: Prov::Const(0), most: rdna::analysis::LIST })));
    let k = |v: u32| Shared::new(Expr::Leaf(Prov::Const(v)));
    let x = Shared::new(Expr::Bin(BinOp::Shr, Shared::new(record), k(22)));
    let n = Shared::new(Expr::Leaf(Prov::Mem(Ptr::User(4), 0x10)));
    let load = Expr::Load(Ptr::User(4), 0x28, Shared::new(Expr::Bin(BinOp::Mul, x.clone(), k(0x60))));
    let inner = Expr::When(CmpOp::Lt, x.clone(), n.clone(), Shared::new(load), None);
    let chosen = Expr::When(CmpOp::Ge, x, n, k(0), Some(Shared::new(inner)));
    let sum = Expr::Bin(BinOp::Add, Shared::new(chosen), Shared::new(Expr::Leaf(Prov::Mem(Ptr::User(4), 0x18))));
    let l = BufLoad { base: Ptr::User(0), word1: Prov::Const(32 << 16), records: Prov::Const(1 << 20), at: 0, reg: Expr::Bin(BinOp::Shl, Shared::new(sum), k(5)) };
    assert!(l.by_branch());
    let end = base + 4 * mem.len() as u64;
    let reader = || {
        let mut rd = Reader::new(0);
        rd.spans[0] = (base, end);
        rd
    };
    let want = |b: u32| -> Vec<u32> { [b, b + 10, b + 11, b + 12, b + 13].iter().map(|v| v * 32).collect() };
    let mut rd = reader();
    assert_eq!(rd.record_picks((3, 0), 32, &l, &user), want(1000));
    // The ring moves: so do the entries.
    unsafe { std::ptr::write_volatile(mem.as_mut_ptr().add(64 + 6), 1255) };
    assert_eq!(reader().record_picks((3, 0), 32, &l, &user), want(1255));
    // They stand only as a list beside its empty entry can hold them, and not when none.
    assert_eq!(base_picks(0x100, 0, want(1255), &[]), Some(want(1255)));
    assert_eq!(base_picks(0x100, 0, Vec::new(), &[]), None);
    assert_eq!(base_picks(0x100, 0, (0..rdna::translate::IMAGE_TABLE_LEN).map(|i| 32 * i).collect(), &[]), None);
}

#[cfg(test)]
#[test]
fn a_stages_tables_are_answered_together() {
    use rdna::analysis::{BinOp, BufLoad, Expr, RecordWord, Shared};
    // 50 records of 16 bytes: words 1 and 2 of each are textures' numbers in a table of 40 T#s.
    let mut mem: Vec<u32> = (0..200u32).map(|i| i * 7 % 37).collect();
    let base = mem.as_mut_ptr();
    let user = [base as u64 as u32, (base as u64 >> 32) as u32, 16 << 16, 50];
    let load = |at: u32| {
        let w = Prov::Record(Shared::new(RecordWord { base: Ptr::User(0), word1: Prov::User(2), records: Prov::User(3), at, step: 0, from: Prov::Const(0), first: Prov::Const(0), most: rdna::analysis::LIST }));
        BufLoad { base: Ptr::User(0), word1: Prov::Const(32 << 16), records: Prov::Const(40), at: 0, reg: Expr::Bin(BinOp::Shl, Shared::new(Expr::Leaf(w)), Shared::new(Expr::Leaf(Prov::Const(5)))) }
    };
    let loads = [load(4), load(8)];
    let group = PickGroup { leaves: vec![PickLeaf::Word(Prov::User(2)), PickLeaf::Word(Prov::User(3)), PickLeaf::Ptr(Ptr::User(0))] };
    let reader = || {
        let mut rd = Reader::new(0);
        rd.spans[0] = (base as u64, base as u64 + 800);
        rd
    };
    let mut rd = reader();
    let key = rd.group_key(&group, 0x9_0001, &user).unwrap();
    assert_eq!(key, [0x9_0001, 16 << 16, 50, base as u64]);
    let hash = 0x1234_5678_9ABC_DEF0;
    assert!(rd.group_known(&key, hash).is_none());
    rd.walked = Some(Default::default());
    let picks: Vec<Vec<u32>> = (0..2).map(|i| rd.record_picks((0x9_0001, i as u32), 32, &loads[i], &user)).collect();
    let tables = picks.iter().enumerate().map(|(i, p)| TablePicks { load: i as u32, records: 50, picks: p.clone() }).collect();
    group_put(key.clone(), hash, rd.walked.take().unwrap(), tables);
    let mut again = reader();
    let m = again.group_known(&key, hash).expect("nothing changed");
    assert_eq!((0..2).map(|i| m.table(i).unwrap().picks.clone()).collect::<Vec<_>>(), picks);
    assert!(m.table(2).is_none());
    // The two words of each record are one range.
    assert_eq!((again.reads.len(), again.words.len()), (50, 100));
    assert!(reader().group_known(&key[..3].to_vec(), hash).is_none());
    // A number another record names now; a word no table reads does not matter.
    unsafe { std::ptr::write_volatile(base.add(4 * 7), 99) };
    assert!(reader().group_known(&key, hash).is_some());
    unsafe { std::ptr::write_volatile(base.add(4 * 7 + 2), 99) };
    assert!(reader().group_known(&key, hash).is_none());
}

#[cfg(test)]
#[test]
fn a_full_shard_keeps_what_is_in_use() {
    let entry = |frame: u32| Arc::new(GroupPicks { read: RecordPicks { key: vec![1], reads: Vec::new(), words: vec![0; 64], runs: Vec::new(), picks: Vec::new() }, tables: Vec::new(), used: std::sync::atomic::AtomicU32::new(frame) });
    let one = entry(0).bytes();
    let mut g = GroupShard { map: Default::default(), bytes: 0 };
    for h in 0..10u64 {
        // (The first seven are of old frames.)
        g.put(h, entry(if h < 7 { 1 } else { 100 }), 100, 10 * one);
    }
    assert_eq!((g.map.len(), g.bytes), (10, 10 * one));
    g.put(10, entry(100), 101, 10 * one);
    assert_eq!((g.map.keys().copied().collect::<Vec<_>>(), g.bytes), (vec![7, 8, 9, 10], 4 * one));
    g.put(10, entry(101), 101, 10 * one);
    assert_eq!((g.map.len(), g.bytes), (4, 4 * one));
    // All of it in use: emptied.
    (11..17).for_each(|h| g.put(h, entry(101), 101, 10 * one));
    g.put(20, entry(101), 101, 10 * one);
    assert_eq!((g.map.len(), g.bytes), (1, one));
}

#[cfg(test)]
#[test]
fn words_read_twice_are_kept_once() {
    let r = [(0x100, 8), (0x40, 4), (0x104, 8)];
    assert_eq!(each_word_once(&r, &[1, 2, 9, 2, 3]), Some((vec![(0x40, 4), (0x100, 12)], vec![9, 1, 2, 3])));
    assert_eq!(each_word_once(&r, &[1, 2, 9, 7, 3]), None);
}

#[derive(Clone, Debug, PartialEq)]
pub enum Resolved {
    Buffer(Vsharp),
    /// A base address and, for data loads at constant offsets, the bytes they
    /// read from it.
    Global(u64, Option<u64>),
    Image(Tsharp),
    /// The entries of an image table (None: unusable entry, bound as a
    /// dummy image).
    ImageTable(Vec<Option<Tsharp>>),
    Sampler([u32; 4]),
    ResidentTable { base: u64, count: u32, stride: u32, class: u32 },
}

/// What preparing a stage found in guest memory, shared by the
/// preparation's copies (one allocation: a copy costs no deep copy).
/// `Prepared` derefs to it.
/// The program and its translation are held here too: the recording
/// threads share their reference counts, so a copy of a preparation
/// touches only this block's (contended clones cost up to ~100 ns each on
/// the development machine's Ryzen 9 5900X).
#[cfg_attr(gpu_metal, derive(Clone))]
pub struct Found {
    pub insts: Arc<Local<Vec<rdna::Inst>>>,
    pub tr: Arc<Local<Translated>>,
    pub resources: Vec<Resolved>,
    /// Guest address of each descriptor's first dword when read from memory.
    pub res_addrs: Vec<Option<u64>>,
    /// Guest memory read while resolving (for write hazards).
    pub reads: Vec<(u64, u64)>,
    /// The words read, in the order of `reads`.
    pub words: Vec<u32>,
    /// Guest ranges it could not read (`Reader::unread`).
    pub unread: Vec<(u64, u64)>,
    /// The data-only scalar loads (`Plan::load_data`) as read: where their
    /// dwords sit in `sgpr_data`, the guest address, and where their words
    /// start in `words`.
    pub data_loads: Vec<DataLoad>,
    pub(super) dim_checks: Vec<ImageDimCheck>,
}

impl Drop for Found {
    fn drop(&mut self) {
        pool::put_resolved(std::mem::take(&mut self.resources));
        pool::put_addrs(std::mem::take(&mut self.res_addrs));
        pool::put_pairs(std::mem::take(&mut self.reads));
        pool::put_words(std::mem::take(&mut self.words));
        pool::put_pairs(std::mem::take(&mut self.unread));
        pool::put_loads(std::mem::take(&mut self.data_loads));
    }
}

/// The vectors of finished preparations, kept per thread for the next ones
/// (`Found` and `Prepared` give theirs back when dropped): a preparation
/// made ~10 allocations, ~5% of the recording workers' busy samples in
/// `mi_malloc_aligned` (2026-10-15). From `tune prep_pool` 2 on also the lists inside image tables
/// and those of their picked entries: about 5,500 of the 34,100 blocks a frame that GTA VI's recording
/// thread asked for (2027-01-01).
pub(super) mod pool {
    use super::{DataLoad, Resolved, Tsharp};
    use std::cell::RefCell;

    /// Vectors kept per kind at most, and the largest capacity kept.
    const MAX: usize = 64;
    const CAP_MAX: usize = 1 << 16;
    /// The same of a table's lists, which are short: what a thread keeps of them stays below a few MiB.
    const TABLE_MAX: usize = 1 << 9;

    #[derive(Default)]
    struct Pool {
        pairs: Vec<Vec<(u64, u64)>>,
        words: Vec<Vec<u32>>,
        resolved: Vec<Vec<Resolved>>,
        addrs: Vec<Vec<Option<u64>>>,
        loads: Vec<Vec<DataLoad>>,
        entries: Vec<Vec<Option<Tsharp>>>,
        picks: Vec<Vec<u32>>,
        picked: Vec<Vec<(usize, Vec<u32>)>>,
        learned: Vec<Vec<(usize, Vec<u32>, u32)>>,
    }

    thread_local! {
        static POOL: RefCell<Pool> = RefCell::new(Pool::default());
    }

    macro_rules! kind {
        ($take:ident, $put:ident, $field:ident, $t:ty) => {
            kind!($take, $put, $field, $t, 1, CAP_MAX);
        };
        ($take:ident, $put:ident, $field:ident, $t:ty, $from:literal, $most:ident) => {
            /// An empty vector with room for `cap` (from the pool if one is left).
            pub fn $take(cap: usize) -> Vec<$t> {
                if crate::gpu::tune::prep_pool() < $from {
                    return Vec::with_capacity(cap);
                }
                let v = POOL.try_with(|p| p.try_borrow_mut().ok().and_then(|mut p| p.$field.pop())).ok().flatten();
                match v {
                    Some(mut v) => {
                        v.reserve(cap);
                        v
                    }
                    None => Vec::with_capacity(cap),
                }
            }

            /// Gives `v` back (emptied) for a later preparation.
            pub fn $put(mut v: Vec<$t>) {
                if v.capacity() == 0 || v.capacity() > $most || crate::gpu::tune::prep_pool() < $from {
                    return;
                }
                v.clear();
                let _ = POOL.try_with(|p| {
                    if let Ok(mut p) = p.try_borrow_mut() {
                        if p.$field.len() < MAX {
                            p.$field.push(v);
                        }
                    }
                });
            }
        };
    }

    kind!(pairs, put_pairs, pairs, (u64, u64));
    kind!(words, put_words, words, u32);
    kind!(resolved, put_resolved_list, resolved, Resolved);
    kind!(addrs, put_addrs, addrs, Option<u64>);
    kind!(loads, put_loads, loads, DataLoad);
    kind!(entries, put_entries, entries, Option<Tsharp>, 2, TABLE_MAX);
    kind!(picks, put_picks, picks, u32, 2, TABLE_MAX);
    kind!(picked, put_picked_list, picked, (usize, Vec<u32>), 2, TABLE_MAX);
    kind!(learned, put_learned_list, learned, (usize, Vec<u32>, u32), 2, TABLE_MAX);

    /// Gives a stage's resources back, its image tables' entries each as a list of their own.
    pub fn put_resolved(mut v: Vec<Resolved>) {
        for r in &mut v {
            if let Resolved::ImageTable(e) = r {
                put_entries(std::mem::take(e));
            }
        }
        put_resolved_list(v);
    }

    /// A copy of the list `of`.
    pub fn picks_of(of: &[u32]) -> Vec<u32> {
        let mut v = picks(of.len());
        v.extend_from_slice(of);
        v
    }

    /// Gives back a stage's lists of picked entries and of learned ones.
    pub fn put_table_lists(mut picked: Vec<(usize, Vec<u32>)>, mut learned: Vec<(usize, Vec<u32>, u32)>) {
        picked.drain(..).for_each(|(_, p)| put_picks(p));
        learned.drain(..).for_each(|(_, p, _)| put_picks(p));
        put_picked_list(picked);
        put_learned_list(learned);
    }
}

impl Found {
    pub fn has_resident_tables(&self) -> bool {
        #[cfg(gpu_vulkan)]
        { super::rtimages::resident_wanted() && self.resources.iter().any(|r| matches!(r, Resolved::ResidentTable { .. })) }
        #[cfg(not(gpu_vulkan))]
        { false }
    }
}

/// Everything needed to bind one shader stage for a draw/dispatch: what was
/// found (`Found`, shared by copies; fields reached through `Deref`), and
/// the SGPR data and user data, a copy's own.
pub struct Prepared {
    pub stage: Stage,
    pub addr: u64,
    pub found: Arc<Found>,
    /// SGPR data buffer contents (resource info blocks filled at binding).
    pub sgpr_data: Vec<u32>,
    pub user: UserData,
    /// `mem::MAP_GEN` and `images::GPU_IMAGES_GEN` when it was made (a
    /// preparation made ahead of execution is checked against them).
    pub map_gen: u64,
    pub images_gen: u64,
    /// Image resources that depth-comparison instructions sample (bit per
    /// resource index) and whether each was a depth view (the only part of a
    /// preparation that depends on the image cache).
    pub cmp_images: u64,
    pub cmp_depth: u64,
    /// The program code's hash (`program_checked`).
    pub code_hash: u64,
    /// Where it was made, for `DS_FE2_CALLERS` (`fe2::StageSource`): 1 by
    /// the thread binding it, 2 ahead by a worker (`gpu::ahead`).
    pub ahead: u8,
}

/// Cached preparations made before an admission refusal cannot keep their resident
/// specialization: rebuild resource reads and translation using the original unlinked code.
/// This is called before the normal read/hazard synchronization of the replacement command.
pub fn ordinary_after_refusal(p: Prepared) -> Result<Prepared, String> {
    #[cfg(gpu_vulkan)]
    if super::rtimages::resident_admission_closed() && p.has_resident_tables() {
        let mut spec = p.tr.spec.clone();
        spec.resources.clear();
        let (insts, hash) = program_local(p.addr)?;
        return prepare(p.addr, insts, hash, &p.user, &mut spec, 0);
    }
    Ok(p)
}

impl Clone for Prepared {
    fn clone(&self) -> Prepared {
        let mut sgpr_data = pool::words(self.sgpr_data.len());
        sgpr_data.extend_from_slice(&self.sgpr_data);
        Prepared {
            stage: self.stage,
            addr: self.addr,
            found: self.found.clone(),
            sgpr_data,
            user: self.user,
            map_gen: self.map_gen,
            images_gen: self.images_gen,
            cmp_images: self.cmp_images,
            cmp_depth: self.cmp_depth,
            code_hash: self.code_hash,
            ahead: self.ahead,
        }
    }
}

impl Drop for Prepared {
    fn drop(&mut self) {
        pool::put_words(std::mem::take(&mut self.sgpr_data));
    }
}

/// A stage's user-data dwords (at most 32), held inline: a preparation
/// and each copy of one would otherwise allocate them.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct UserData {
    n: u8,
    w: [u32; 32],
}

impl UserData {
    /// Its words.
    pub fn words(&self) -> &[u32] {
        &self.w[..self.n as usize]
    }

    pub fn new(s: &[u32]) -> UserData {
        let n = s.len().min(32);
        let mut w = [0u32; 32];
        w[..n].copy_from_slice(&s[..n]);
        UserData { n: n as u8, w }
    }
}

impl std::ops::Deref for UserData {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        &self.w[..self.n as usize]
    }
}

impl std::fmt::Debug for UserData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

impl std::ops::Deref for Prepared {
    type Target = Found;
    fn deref(&self) -> &Found {
        &self.found
    }
}

/// A data-only scalar load of a prepared stage (`Prepared::data_loads`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DataLoad {
    pub sgpr: u32,
    pub addr: u64,
    pub dwords: u32,
    pub word: u32,
}

/// Per-plan instruction scans (`compare_images`, `format_resources`) shared
/// by every thread behind their per-thread caches: a new plan is scanned
/// once, not on each recording thread (FINDINGS.md 2026-10-31: 4.9% of the
/// graphics CP's busy samples over Castlewall's arrival went to the scans'
/// instruction names). Keyed by (plan key, scan).
static SCANS: [parking_lot::Mutex<Option<super::fx::Map<(u64, u8), u64>>>; 16] = [const { parking_lot::Mutex::new(None) }; 16];

/// `shared_scan`'s kind of `wide_formats`.
const WIDE_SCAN: u8 = 2;

fn shared_scan(kind: u8, key: u64, f: impl FnOnce() -> u64) -> u64 {
    let shard = &SCANS[((key ^ (key >> 29)) % 16) as usize];
    if let Some(v) = shard.lock().as_ref().and_then(|m| m.get(&(key, kind)).copied()) {
        return v;
    }
    let v = f();
    shard.lock().get_or_insert_with(Default::default).insert((key, kind), v);
    v
}

/// Image resources (bit per index) that depth-comparison sampling
/// instructions (`image_sample_c*`, `image_gather4_c*`) use: only for them
/// does the translation depend on whether the image is a depth view.
fn compare_images(plan_key: u64, insts: &[rdna::Inst], plan: &Plan) -> u64 {
    thread_local! {
        static MASKS: std::cell::RefCell<super::fx::Map<u64, u64>> = std::cell::RefCell::new(super::fx::Map::default());
    }
    MASKS.with(|m| {
        *m.borrow_mut().entry(plan_key).or_insert_with(|| shared_scan(0, plan_key, || {
            let mut mask = 0u64;
            for i in insts {
                let Some(name) = i.name() else { continue };
                if name == "image_get_lod" || !(name.starts_with("image_sample") || name.starts_with("image_gather4")) {
                    continue;
                }
                let has_c = name.trim_start_matches("image_sample").trim_start_matches("image_gather4").split('_').any(|m| m == "c");
                if let (true, Some(&(ri, _))) = (has_c, plan.inst_res.get(&i.pc)) {
                    if ri < 64 {
                        mask |= 1 << ri;
                    }
                }
            }
            mask
        }))
    })
}

/// Whether the depth-view decisions a preparation made for its compared
/// images still hold (`images::Images::depth_view`).
pub fn depth_views_hold(p: &Prepared) -> bool {
    if p.cmp_images == 0 || p.images_gen == super::images::GPU_IMAGES_GEN.load(std::sync::atomic::Ordering::Acquire) {
        return true;
    }
    super::images::with(|im| {
        p.resources.iter().enumerate().all(|(i, r)| match r {
            Resolved::Image(t) if i < 64 && p.cmp_images & (1 << i) != 0 => im.depth_view(t) == (p.cmp_depth & (1 << i) != 0),
            _ => true,
        })
    })
}

/// The registers a stage preparation reads: the live command processor, or
/// a snapshot taken ahead of execution (`StageRegs`).
pub trait RegRead {
    fn sh(&self, i: u32) -> u32;
    /// Context register by byte address (0x28000..).
    fn ctx(&self, a: u32) -> u32;
}

impl RegRead for Cp {
    fn sh(&self, i: u32) -> u32 {
        self.reg(Space::Sh, i)
    }
    fn ctx(&self, a: u32) -> u32 {
        self.reg(Space::Ctx, (a - 0x28000) / 4)
    }
}

/// The kind of stage a preparation is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StageKind {
    Vertex,
    Pixel,
    Compute,
}

/// SH registers (dword indices) and context registers (byte addresses) the
/// preparation of a stage kind reads (`prepare_ngg`, `prepare_ps`,
/// `prepare_compute`; keep in step with them).
pub(super) fn reg_lists(kind: StageKind) -> (&'static [u32], &'static [u32]) {
    static LISTS: std::sync::OnceLock<[(Vec<u32>, Vec<u32>); 3]> = std::sync::OnceLock::new();
    let l = LISTS.get_or_init(|| {
        let joined = super::tune::gs_mesh() || super::tune::tess();
        let vs_sh: Vec<u32> = [ES_PGM_LO, ES_PGM_LO + 1, GS_PGM_LO, GS_PGM_LO + 1, GS_RSRC2].into_iter().chain(GS_USER_DATA..GS_USER_DATA + 32).chain(merged_sh(joined)).collect();
        let ps_sh: Vec<u32> = [PS_PGM_LO, PS_PGM_LO + 1, PS_RSRC2].into_iter().chain(PS_USER_DATA..PS_USER_DATA + 32).collect();
        let ps_ctx = ps_ctx_list(cfg!(gpu_metal) || dual_source_on(), super::images::ms_real());
        // (The clip and viewport state `pos_xform` reads: without it every vertex stage prepared
        // from a snapshot missed, and no draw's pipeline was ever made ahead, 2026-12-17.)
        let vs_ctx: Vec<u32> = [VGT_SHADER_STAGES_EN, 0x28818, 0x28810, 0x2843C, PA_CL_VS_OUT_CNTL].into_iter().chain(joined_ctx(joined)).collect();
        let cs_sh: Vec<u32> = [CS_PGM_LO, CS_PGM_LO + 1, CS_RSRC2, CS_NUM_THREAD, CS_NUM_THREAD + 1, CS_NUM_THREAD + 2].into_iter().chain(CS_USER_DATA..CS_USER_DATA + 16).collect();
        let mut v = [(vs_sh, vs_ctx), (ps_sh, ps_ctx), (cs_sh, Vec::new())];
        for (sh, ctx) in v.iter_mut() {
            sh.sort_unstable();
            ctx.sort_unstable();
        }
        v
    });
    let e = &l[kind as usize];
    (&e.0, &e.1)
}

/// The context registers a pixel stage's preparation reads (`reg_lists`), with target 0's blend
/// where dual-source blending is on (`blend0`) and the sample iteration with `tune msaa_real`
/// (`ms`).
fn ps_ctx_list(blend0: bool, ms: bool) -> Vec<u32> {
    // (The depth and stencil state `early_ok` and `ps_key` read: without them every pixel
    // stage prepared from a snapshot missed, 2026-11-19.)
    let mut ps_ctx: Vec<u32> = vec![SPI_PS_IN_CONTROL, SPI_PS_INPUT_ADDR, SPI_BARYC_CNTL, SPI_SHADER_COL_FORMAT, CB_SHADER_MASK, DB_SHADER_CONTROL, DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, DB_STENCILREFMASK, DB_STENCILREFMASK_BF, DB_ALPHA_TO_MASK];
    ps_ctx.extend((0..32).map(|n| SPI_PS_INPUT_CNTL_0 + 4 * n));
    ps_ctx.extend((0..8).map(|m| CB_COLOR0_INFO + 0x3C * m));
    // (Target 0's blend, which `MrtSpec::apply_dual_source` reads: without it a pixel stage
    // prepared ahead missed, and a cached preparation outlived a change of the blend alone,
    // its MRT1 export at location 1 where the pipeline blends with source 1.)
    // (Only where that is on: elsewhere each blend state would prepare the stage again.)
    if blend0 {
        ps_ctx.push(CB_BLEND0_CONTROL);
    }
    // (The sample iteration `ps_input_addr` reads with `tune msaa_real`, `iterates_samples`:
    // without it a cached preparation outlived a change of PS_ITER_SAMPLE alone, MW4's draw
    // by draw with one program. Only where that is on: elsewhere they change nothing.)
    if ms {
        ps_ctx.extend([PA_SC_MODE_CNTL_1, DB_EQAA]);
    }
    ps_ctx
}

/// Register writes that invalidate a cached vertex or pixel preparation.
#[cfg(gpu_metal)]
pub(super) struct DrawStageRegMasks {
    sh: [u8; super::cp::SH_DWORDS],
    ctx: [u8; super::cp::CTX_DWORDS],
}

#[cfg(gpu_metal)]
impl DrawStageRegMasks {
    pub(super) fn get() -> &'static Self {
        static MASKS: std::sync::OnceLock<DrawStageRegMasks> = std::sync::OnceLock::new();
        MASKS.get_or_init(|| {
            let mut sh = [0; super::cp::SH_DWORDS];
            let mut ctx = [0; super::cp::CTX_DWORDS];
            for (bit, kind) in [StageKind::Vertex, StageKind::Pixel].into_iter().enumerate() {
                let (sh_regs, ctx_regs) = reg_lists(kind);
                for &i in sh_regs {
                    sh[i as usize] |= 1 << bit;
                }
                for &a in ctx_regs {
                    ctx[((a - 0x28000) / 4) as usize] |= 1 << bit;
                }
            }
            Self { sh, ctx }
        })
    }

    pub(super) fn mask(&self, space: Space, index: u32) -> u8 {
        match space {
            Space::Sh => self.sh.get(index as usize).copied().unwrap_or(0),
            Space::Ctx => self.ctx.get(index as usize).copied().unwrap_or(0),
            Space::Uc => 0,
        }
    }
}

/// The SH user words used by each draw stage.
#[cfg(gpu_metal)]
pub(super) fn draw_user_base(kind: StageKind) -> u32 {
    match kind {
        StageKind::Vertex => GS_USER_DATA,
        StageKind::Pixel => PS_USER_DATA,
        StageKind::Compute => unreachable!("compute has no draw stage cache"),
    }
}

#[cfg(gpu_metal)]
pub(super) fn gpu_perdraw() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_GPU_PERDRAW").ok().as_deref() == Some("1"))
}

#[cfg(gpu_metal)]
pub(super) fn gpu_vsharp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    gpu_perdraw() && *ON.get_or_init(|| std::env::var("DS_GPU_VSHARP").ok().as_deref() == Some("1"))
}

#[cfg(gpu_metal)]
pub(super) fn use_vsharp_translation(p: &mut Prepared, mask: u64) -> bool {
    // Keep alternate translations local to the recording thread, including
    // failures, so a rejected translation takes the ordinary path on reuse.
    thread_local! {
        static VARIANTS: std::cell::RefCell<HashMap<(u64, u64), Option<Arc<Local<Translated>>>>> =
            std::cell::RefCell::new(HashMap::new());
    }
    let key = (p.tr.key, mask);
    let variant = VARIANTS.with_borrow_mut(|variants| variants.entry(key).or_insert_with(|| {
        let mut spec = p.tr.spec.clone();
        spec.gpu_res = mask;
        let (plan_key, spec_hash) = stored_spec_keys(p.code_hash, &spec);
        let mut live = spec.clone();
        live.code_base = p.addr;
        let tr = translate_kept(p.addr, &p.insts, &p.tr.plan, plan_key, spec_hash, &live, spec).ok()?;
        Some(Arc::new(Local(tr)))
    }).clone());
    let Some(tr) = variant else { return false };
    Arc::make_mut(&mut p.found).tr = tr;
    true
}

/// Read live register values and disqualify a preparation if it uses a register
/// outside the list tracked by the command processor.
#[cfg(gpu_metal)]
pub(super) struct DrawStageRegs<'a> {
    cp: &'a Cp,
    masks: &'static DrawStageRegMasks,
    bit: u8,
    pub missed: std::cell::Cell<bool>,
}

#[cfg(gpu_metal)]
impl<'a> DrawStageRegs<'a> {
    pub(super) fn new(cp: &'a Cp, kind: StageKind) -> Self {
        Self { cp, masks: DrawStageRegMasks::get(), bit: 1 << kind as u8, missed: std::cell::Cell::new(false) }
    }
}

#[cfg(gpu_metal)]
impl RegRead for DrawStageRegs<'_> {
    fn sh(&self, i: u32) -> u32 {
        if self.masks.mask(Space::Sh, i) & self.bit == 0 {
            self.missed.set(true);
        }
        self.cp.sh(i)
    }

    fn ctx(&self, a: u32) -> u32 {
        if self.masks.mask(Space::Ctx, (a - 0x28000) / 4) & self.bit == 0 {
            self.missed.set(true);
        }
        self.cp.ctx(a)
    }
}

#[cfg(gpu_metal)]
pub(super) fn draw_cache_gens(vs: u64) -> Option<[u64; 3]> {
    static PROBE_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *PROBE_ENV.get_or_init(|| std::env::var_os("DS_PROBE").is_some())
        || PROBE_ON.load(std::sync::atomic::Ordering::Acquire)
        || super::capture::vs_dump_for(vs).is_some()
        || ps_tests_census()
        || mrtz_census()
        || r2_check()
        || lean::check_on()
        || repeat_stats_on()
    {
        return None;
    }
    let registrations = crate::hle::libs::agc::shader_registrations();
    (registrations == guest_gpu::shader_metadata::published_shader_registrations()).then(|| [
        // (With the notes of buffers past a hole: this cache is keyed by registers and knows no
        // program's code hash, so any note makes its records again; `holes`.)
        super::tune::generation() ^ super::holes::notes().rotate_left(40),
        BATCH_GEN.load(std::sync::atomic::Ordering::Acquire),
        registrations,
    ])
}

#[cfg(gpu_metal)]
pub(super) fn cacheable_draw_program(p: &Prepared) -> bool {
    // Registered code is immutable for one registration. Check that preparation
    // kept the registered instructions, including when the full path links calls.
    LOCAL_PROGRAMS.with(|m| {
        m.borrow().get(&p.addr).is_some_and(|e| {
            e.0 == crate::hle::libs::agc::shader_registrations() && Arc::ptr_eq(&e.2, &p.insts)
        })
    })
    // (That cache asks neither the program nor its switch's table.)
    && !p.insts.iter().any(rdna::pcflow::is_proven)
}

/// The registers a stage preparation reads, captured ahead of execution
/// (values in the order of `reg_lists`).
#[derive(Debug)]
pub struct StageRegs {
    pub kind: StageKind,
    pub sh: Vec<u32>,
    pub ctx: Vec<u32>,
    /// A register outside the lists was read (the preparation is not used).
    pub missed: std::sync::atomic::AtomicBool,
    /// The first such register (SH: dword index; context: byte address).
    pub missed_reg: std::sync::atomic::AtomicU32,
}

impl StageRegs {
    pub fn capture<R: RegRead + ?Sized>(kind: StageKind, r: &R) -> StageRegs {
        let (sh, ctx) = reg_lists(kind);
        StageRegs {
            kind,
            sh: sh.iter().map(|&i| r.sh(i)).collect(),
            ctx: ctx.iter().map(|&a| r.ctx(a)).collect(),
            missed: std::sync::atomic::AtomicBool::new(false),
            missed_reg: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// Whether `r` holds the same values.
    pub fn matches<R: RegRead + ?Sized>(&self, r: &R) -> bool {
        let (sh, ctx) = reg_lists(self.kind);
        sh.iter().zip(&self.sh).all(|(&i, &v)| r.sh(i) == v) && ctx.iter().zip(&self.ctx).all(|(&a, &v)| r.ctx(a) == v)
    }
}

impl RegRead for StageRegs {
    fn sh(&self, i: u32) -> u32 {
        let (sh, _) = reg_lists(self.kind);
        match sh.binary_search(&i) {
            Ok(k) => self.sh[k],
            Err(_) => {
                if !self.missed.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    self.missed_reg.store(i, std::sync::atomic::Ordering::Relaxed);
                }
                0
            }
        }
    }
    fn ctx(&self, a: u32) -> u32 {
        let (_, ctx) = reg_lists(self.kind);
        match ctx.binary_search(&a) {
            Ok(k) => self.ctx[k],
            Err(_) => {
                if !self.missed.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    self.missed_reg.store(a, std::sync::atomic::Ordering::Relaxed);
                }
                0
            }
        }
    }
}

/// Whether the guest words a preparation read are still in memory and what
/// it could not read still cannot be read (a preparation made ahead of
/// execution, or a reused one, is used only then): a data load from pages
/// the title's streaming had not mapped yet resolved to zeros, and a cached
/// preparation kept them after the pages were mapped (DS_PREP_CHECK, run
/// 20261013-064118).
pub fn words_unchanged(p: &Prepared) -> bool {
    compare_words(p, true)
}

/// A cache hit needs the same answer as a fresh reader, including the order
/// in which that reader would discover stale forwarded entries.
#[cfg(gpu_metal)]
pub(super) fn draw_words_unchanged(p: &Prepared) -> bool {
    super::forward::validate_unforwarded(&p.reads, || compare_words(p, false))
}

/// Which user words affect CPU resolution, and which scalar reads at the
/// end of preparation can be refreshed independently into the draw's upload.
#[cfg(gpu_metal)]
pub(super) struct DrawPayload {
    cpu_user: u32,
    first_load: usize,
    prefix_words: usize,
    ranges: Vec<(u64, u64)>,
}

#[cfg(gpu_metal)]
impl DrawPayload {
    pub(super) fn new(p: &Prepared) -> Option<Self> {
        fn ptr(p: &Ptr) -> u32 {
            let bit = |k: u16| 1u32.checked_shl(k as u32).unwrap_or(0);
            match p {
                Ptr::User(k) => bit(*k) | bit(*k + 1),
                Ptr::Pair(lo, hi, _) => bit(*lo) | bit(*hi),
                Ptr::Mem(p, _) | Ptr::Base(p, _) => ptr(p),
                Ptr::Pc(_) => 0,
                // (Any of them.)
                Ptr::Words(_) => u32::MAX,
            }
        }

        let plan = &p.tr.plan;
        if p.tr.spec.batched || p.tr.spec.gpu_loads != 0 || !plan.calls.is_empty() {
            return None;
        }
        let mut cpu_user = 0;
        for r in &plan.resources {
            // Table selection, open lengths and inferred descriptors can
            // inspect more than their immediate provenance.
            if r.runtime || r.open || r.picked || r.written {
                return None;
            }
            for w in &r.dwords {
                cpu_user |= match w {
                    Prov::Const(_) => 0,
                    Prov::User(k) => 1u32.checked_shl(*k as u32).unwrap_or(0),
                    Prov::Mem(p, _) | Prov::PtrLo(p, _) | Prov::PtrHi(p, _) => ptr(p),
                    _ => return None,
                };
            }
        }
        if p.resources.iter().any(|r| matches!(r, Resolved::Buffer(v) if count_in_doubt(v))) {
            return None;
        }
        let first_load = plan.loads.iter().enumerate().rposition(|(i, load)| {
            !plan.load_data.get(i).copied().unwrap_or(false)
                || !matches!(load.ptr, Ptr::User(_) | Ptr::Pair(..) | Ptr::Pc(_))
        }).map_or(0, |i| i + 1);
        for l in &plan.loads[..first_load] {
            cpu_user |= ptr(&l.ptr);
        }

        let suffix = &plan.loads[first_load..];
        let suffix_words = suffix.iter().map(|l| l.dwords as usize).sum::<usize>();
        let prefix_words = p.words.len().checked_sub(suffix_words)?;
        if !suffix.is_empty() {
            let data = p.data_loads.get(p.data_loads.len().checked_sub(suffix.len())?..)?;
            let first_slot = translate::SGPR_DATA_USER + plan.loads[..first_load].iter().map(|l| l.dwords).sum::<u32>();
            if data[0].word as usize != prefix_words || data[0].sgpr != first_slot {
                return None;
            }
        }
        let mut remaining = prefix_words as u64 * 4;
        let ranges = p.reads.iter().map_while(|&(a, n)| {
            let take = n.min(remaining);
            remaining -= take;
            (take > 0).then_some((a, take))
        }).collect();
        Some(Self { cpu_user, first_load, prefix_words, ranges })
    }

    pub(super) fn refresh(&self, old: &Prepared, user: UserData) -> Option<Prepared> {
        if old.user.len() != user.len() || old.user.iter().zip(user.iter()).enumerate()
            .any(|(i, (a, b))| a != b && self.cpu_user & (1 << i) != 0) {
            return None;
        }
        if !super::forward::validate_unforwarded(&self.ranges, || {
            let mut offset = 0;
            self.ranges.iter().all(|&(addr, bytes)| {
                let n = (bytes / 4) as usize;
                let words = &old.words[offset..offset + n];
                offset += n;
                words.iter().enumerate().all(|(i, &want)| {
                    // The cache checks the mapping generation before calling.
                    unsafe { std::ptr::read_volatile(::platform::guestspace::host(((addr + 4 * i as u64)) as u64) as *const u32) == want }
                })
            })
        }) {
            return None;
        }
        let mut p = old.clone();
        p.user = user;
        p.sgpr_data[..user.len()].copy_from_slice(&user);
        let loads = &old.tr.plan.loads[self.first_load..];
        if loads.is_empty() {
            return Some(p);
        }

        // Build exactly the read list a fresh preparation would use, so the
        // regular post-preparation GPU-write checks still cover these bytes.
        let first_data = old.data_loads.len() - loads.len();
        let mut rd = Reader::new(old.addr);
        rd.load_spans();
        rd.reads.extend_from_slice(&self.ranges);
        rd.words.extend_from_slice(&old.words[..self.prefix_words]);
        let mut data_loads = pool::loads(old.data_loads.len());
        data_loads.extend_from_slice(&old.data_loads[..first_data]);
        for (l, saved) in loads.iter().zip(&old.data_loads[first_data..]) {
            let addr = rd.ptr(&l.ptr, &user)?.checked_add(l.offset as u64)?;
            let word = rd.words.len() as u32;
            let start = saved.sgpr as usize;
            if !rd.read_into(addr, &mut p.sgpr_data[start..start + l.dwords as usize]) {
                return None;
            }
            data_loads.push(DataLoad { addr, word, ..*saved });
        }
        if !super::forward::validate_unforwarded(&rd.reads, || true) {
            return None;
        }
        rd.save_spans();
        let Reader { reads, words, unread, .. } = rd;
        p.found = Arc::new(Found {
            insts: old.insts.clone(), tr: old.tr.clone(), resources: old.resources.clone(),
            res_addrs: old.res_addrs.clone(), reads, words, unread, data_loads, dim_checks: old.dim_checks.clone(),
        });
        Some(p)
    }
}

fn compare_words(p: &Prepared, forward: bool) -> bool {
    let checked = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire) != p.map_gen;
    if checked && p.unread.iter().any(|&(a, n)| super::cp::guest_readable(a, n)) {
        return false;
    }
    #[cfg(gpu_metal)]
    let mut small = [0u32; 32];
    #[cfg(gpu_metal)]
    let mut large = Vec::new();
    let mut k = 0usize;
    for &(a, n) in p.reads.iter() {
        let m = (n / 4) as usize;
        if checked && !super::cp::guest_readable(a, n) {
            return false;
        }
        let Some(want) = p.words.get(k..k + m) else { return false };
        if forward && super::forward::active() {
            // As the reader sees them now (`gpu::forward`).
            #[cfg(gpu_metal)]
            let now = if let Some(words) = small.get_mut(..m) {
                words
            } else {
                large.resize(m, 0);
                large.as_mut_slice()
            };
            #[cfg(not(gpu_metal))]
            let mut storage = vec![0u32; m];
            #[cfg(not(gpu_metal))]
            let now = storage.as_mut_slice();
            for (j, o) in now.iter_mut().enumerate() {
                *o = unsafe { std::ptr::read_volatile(::platform::guestspace::host(((a + 4 * j as u64)) as u64) as *const u32) };
            }
            super::forward::overlay(a, now);
            if now != want {
                return false;
            }
            k += m;
            continue;
        }
        for (j, &w) in want.iter().enumerate() {
            if unsafe { std::ptr::read_volatile(::platform::guestspace::host(((a + 4 * j as u64)) as u64) as *const u32) } != w {
                return false;
            }
        }
        k += m;
    }
    k == p.words.len()
}

fn num_class(format: u16) -> NumClass {
    match rdna::format::gfx10(format).map(|f| f.num) {
        Some(rdna::format::Num::Uint) => NumClass::Uint,
        Some(rdna::format::Num::Sint) => NumClass::Sint,
        _ => NumClass::Float,
    }
}

/// Compute-stage registers (SH dword indices).
const CS_PGM_LO: u32 = 0x20C;
const CS_RSRC2: u32 = 0x213;
const CS_NUM_THREAD: u32 = 0x207;
const CS_USER_DATA: u32 = 0x240;
/// The hull stage's program (a merged LS-HS pair's back half).
const HS_PGM_LO: u32 = 0x108;
/// The hull stage's 32 user-data registers (SPI_SHADER_USER_DATA_HS_0 on).
const HS_USER_DATA: u32 = 0x10C;
/// The user-data addresses merged stages start with in s[0:1] (`rdna::analysis::USER_ADDR`).
const USER_DATA_ADDR_HS: u32 = 0x102;
const USER_DATA_ADDR_GS: u32 = 0x82;

/// Resolves and translates the compute shader bound on `cp`. `wave64` comes
/// from the dispatch initiator (CS_W32_EN clear).
/// Programs dispatched in runs of consecutive direct dispatches (`tune
/// batch_cs`, `Exec::note_cs_streak`): translated batched (`Spec::batched`).
static BATCHABLE: [std::sync::atomic::AtomicU64; 64] = [const { std::sync::atomic::AtomicU64::new(0) }; 64];

/// Programs marked batchable while they had a pipeline already: batched
/// once their batched pipeline exists, made by the compile workers
/// (`compile::submit_batched`). Batched at once, the form was translated and
/// compiled at its next dispatch: 1-2's Gatehouse froze 684 ms on 2026-11-01
/// night (cs 0x138a5ab900, 661 ms on queue 0x28, the graphics CP waiting on
/// its label).
static PENDING_BATCHED: [std::sync::atomic::AtomicU64; 64] = [const { std::sync::atomic::AtomicU64::new(0) }; 64];

thread_local! {
    /// The program a compile worker prepares batched (`compile::submit_batched`).
    static FORCE_BATCHED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Programs dispatched with a size in threads that may end inside a workgroup: translated with
/// `Spec::partial` from then on.
static THREAD_SIZED: parking_lot::RwLock<Vec<u64>> = parking_lot::RwLock::new(Vec::new());

fn thread_sized(addr: u64) -> bool {
    addr != 0 && THREAD_SIZED.read().contains(&addr)
}

/// Marks program `addr` as dispatched with such a size (`DS_PARTIAL_GROUPS=0`: never, whole
/// workgroups run; diagnosis).
pub fn mark_thread_sized(addr: u64) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS_PARTIAL_GROUPS").as_deref() != Ok("0")) || thread_sized(addr) {
        return;
    }
    let mut g = THREAD_SIZED.write();
    if !g.contains(&addr) {
        g.push(addr);
        drop(g);
        // (The templates hold specializations from before.)
        BATCH_GEN.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        crate::info!("gpu: cs {addr:#x} is dispatched by threads: its last workgroup may be partial");
    }
}

/// Whether program `addr` is batched (never address 0: the free slots hold 0,
/// and the precompile's specs from kept code have no address; until
/// 2026-10-30 every one of them came out batched, so no non-batched dispatch
/// found its translation made ahead).
pub fn batchable(addr: u64) -> bool {
    addr != 0 && (BATCHABLE.iter().any(|a| a.load(std::sync::atomic::Ordering::Relaxed) == addr) || FORCE_BATCHED.with(|f| f.get()) == addr)
}

/// Runs `f` on this thread with program `addr` prepared batched.
pub fn with_batched<T>(addr: u64, f: impl FnOnce() -> T) -> T {
    FORCE_BATCHED.with(|c| c.set(addr));
    let r = f();
    FORCE_BATCHED.with(|c| c.set(0));
    r
}

/// Whether program `addr` was marked batchable (batched, or waiting for its
/// batched pipeline).
pub fn batch_marked(addr: u64) -> bool {
    batchable(addr) || PENDING_BATCHED.iter().any(|a| a.load(std::sync::atomic::Ordering::Relaxed) == addr)
}

// tessellation-morph-interior/cs_main_70fc2a2e.csdr. Its batches dominate the
// castle tunnel hitches. Try its ordinary buffer bindings and direct dispatches.
const TESS_MORPH_INTERIOR_HASH: u64 = 0x305e_c68a_09f0_111f;

fn unbatch_tess_morph_interior() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_UNBATCH_TESS_MORPH_INTERIOR").as_deref() == Ok("1"))
}

fn cs_batch_enabled(requested: bool, code_hash: u64, unbatch_morph: bool) -> bool {
    requested && !(unbatch_morph && code_hash == TESS_MORPH_INTERIOR_HASH) && !picks_buffer(code_hash)
}

/// Programs (by code hash) that write a buffer whose V# a record names
/// (`rdna::analysis::Resource::picked`). Each dispatch binds the V# its own first job names, which
/// a batch, recorded with its first command's descriptors, does not: they are not batched.
static PICKS_BUFFER: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static PICKS_BUFFER_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn picks_buffer(code_hash: u64) -> bool {
    PICKS_BUFFER_N.load(std::sync::atomic::Ordering::Relaxed) != 0 && PICKS_BUFFER.lock().contains(&code_hash)
}

/// Notes a program of `PICKS_BUFFER`, and logs the first buffers bound for it.
fn note_picked(code_hash: u64, addr: u64, i: usize, v: &Vsharp) {
    static FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    thread_local! {
        /// The program this thread noted last.
        static LAST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
    if LAST.with(|l| l.replace(code_hash)) != code_hash && !picks_buffer(code_hash) {
        let mut g = PICKS_BUFFER.lock();
        if !g.contains(&code_hash) {
            g.push(code_hash);
            PICKS_BUFFER_N.store(g.len(), std::sync::atomic::Ordering::Relaxed);
        }
    }
    if FULL.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    static SEEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock();
    FULL.store(seen.len() >= 48, std::sync::atomic::Ordering::Relaxed);
    if seen.len() < 48 && !seen.contains(&(addr, v.base)) {
        seen.push((addr, v.base));
        crate::info!("shaders: {addr:#x} writes buffer {i} as its first job names it: {:#x} stride {} records {} format {}", v.base, v.stride, v.num_records, v.format);
    }
}

#[cfg(test)]
#[test]
fn tess_morph_batching_is_selective_and_opt_in() {
    assert!(cs_batch_enabled(true, TESS_MORPH_INTERIOR_HASH, false));
    assert!(!cs_batch_enabled(true, TESS_MORPH_INTERIOR_HASH, true));
    assert!(cs_batch_enabled(true, TESS_MORPH_INTERIOR_HASH + 1, true));
    assert!(!cs_batch_enabled(false, TESS_MORPH_INTERIOR_HASH + 1, true));
}

/// Marks program `addr` batchable (at most 64 programs). A program with a
/// pipeline already (`compile::has_pipeline`), or whose learned specs are all
/// unbatched (made ahead from its kept code, `precompile::learned_unbatched_only`),
/// stays unbatched until its batched pipeline is made: true when the caller
/// is to hand its stage to `compile::submit_batched` (once per program).
/// (Before 2026-11-08 a program first dispatched in a run went batched at
/// once and compiled that form at its dispatch: the suite's 284 ms frame.)
/// `DS_BATCH_CS_SKIP` and `DS_BATCH_CS_ONLY` (diagnosis): code hashes (hex, comma-separated)
/// never batched / the only ones batched.
fn batch_hash_lists() -> &'static (Vec<u64>, Option<Vec<u64>>) {
    static L: std::sync::OnceLock<(Vec<u64>, Option<Vec<u64>>)> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        let parse = |v: String| v.split([',', ';', ' ']).filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect::<Vec<u64>>();
        (std::env::var("DS_BATCH_CS_SKIP").map(parse).unwrap_or_default(), std::env::var("DS_BATCH_CS_ONLY").ok().map(parse))
    })
}

pub fn mark_batchable(addr: u64) -> bool {
    use std::sync::atomic::Ordering;
    if batch_marked(addr) {
        return false;
    }
    if unbatch_tess_morph_interior() && program_hash(addr).ok() == Some(TESS_MORPH_INTERIOR_HASH) {
        static LOG: std::sync::Once = std::sync::Once::new();
        LOG.call_once(|| crate::info!("gpu: tessellation-morph-interior at {addr:#x} kept unbatched"));
        return false;
    }
    // (Diagnosis: `DS_BATCH_CS_SKIP` / `DS_BATCH_CS_ONLY`, lists of code hashes, which stay the
    // same across boots where addresses do not: bisecting which batched program misrenders.)
    let hash = program_hash(addr).ok();
    if let Some(h) = hash {
        let (skip, only) = batch_hash_lists();
        if skip.contains(&h) || only.as_ref().is_some_and(|o| !o.contains(&h)) {
            crate::info!("gpu: cs {addr:#x} (hash {h:#x}) kept unbatched (DS_BATCH_CS_SKIP/ONLY)");
            return false;
        }
    }
    // (Every program since 2026-11-18, not only those with a pipeline or unbatched learned
    // specs: a new player's prepared store holds the unbatched forms, and batching a program at
    // once compiled its batched form where the dispatch stood (the follicle update 1.4 s, index
    // culling ~0.2 s in a first 1-1 walk); unbatched until its batched pipeline is made, a
    // dispatch takes the stored form.)
    if super::compile::enabled() {
        for a in &PENDING_BATCHED {
            if a.compare_exchange(0, addr, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                crate::info!("gpu: cs {addr:#x} (hash {:#x}) batched once its batched pipeline is made (runs of consecutive dispatches)", hash.unwrap_or(0));
                return true;
            }
            if a.load(Ordering::Acquire) == addr {
                return false;
            }
        }
    }
    mark_now(addr);
    false
}

/// The batched pipeline of a program `mark_batchable` left pending is made
/// (`ok`), or could not be (the program stays unbatched).
pub fn batched_ready(addr: u64, ok: bool) {
    if ok {
        mark_now(addr);
    } else {
        crate::info!("gpu: cs {addr:#x} stays unbatched (its batched pipeline was not made)");
    }
}

fn mark_now(addr: u64) {
    use std::sync::atomic::Ordering;
    for a in &BATCHABLE {
        if a.compare_exchange(0, addr, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            BATCH_GEN.fetch_add(1, Ordering::AcqRel);
            // (Its code hash: the learned store's and the compile bench's
            // name for it, `DS_CB_HASHES`.)
            let code = program_hash(addr).map(|h| format!(", code {h:#x}")).unwrap_or_default();
            crate::info!("gpu: cs {addr:#x} batched from now on (runs of consecutive dispatches{code})");
            return;
        }
        if a.load(Ordering::Acquire) == addr {
            return;
        }
    }
}

/// Stage preparation by part (`DS_STEP_LAPS=1` or the profiler): TSC
/// cycles of each part of `PREP_PART_NAMES` per stage kind (vertex, pixel,
/// compute, compute of indirect dispatches), then preparations, those the
/// stage cache served, and the words, read ranges, loaded pointers and
/// resources of the others (`prep_lap_volume`).
static PREP_PARTS: [[std::sync::atomic::AtomicU64; PREP_PARTS_N + 6]; 5] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; PREP_PARTS_N + 6] }; 5];
const PREP_PARTS_N: usize = 10;
const PREP_PART_NAMES: [&str; PREP_PARTS_N] = ["registers", "program", "spec", "plan", "cache check", "descriptors", "depth views", "translation", "scalar loads", "result and cache"];

/// A thread's preparation laps: the preparation being timed (its kind, the
/// last lap's TSC) and its sums not yet added to `PREP_PARTS`.
struct PrepLaps {
    on: bool,
    kind: usize,
    last: u64,
    acc: [[u64; PREP_PARTS_N + 6]; 5],
    n: u32,
}

thread_local! {
    static PREP_LAPS: std::cell::RefCell<PrepLaps> = const { std::cell::RefCell::new(PrepLaps { on: false, kind: 0, last: 0, acc: [[0; PREP_PARTS_N + 6]; 5], n: 0 }) };
}

thread_local! {
    /// The compute stage being prepared is an indirect dispatch's (its laps
    /// go to the fourth kind: `IndirectLaps`).
    static PREP_INDIRECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While it lives, this thread's compute preparations are timed as an
/// indirect dispatch's (`DS_STEP_LAPS`).
pub struct IndirectLaps(bool);

impl IndirectLaps {
    pub fn new(indirect: bool) -> IndirectLaps {
        if indirect && prep_laps_on() {
            PREP_INDIRECT.with(|c| c.set(true));
        }
        IndirectLaps(indirect)
    }
}

impl Drop for IndirectLaps {
    fn drop(&mut self) {
        if self.0 {
            PREP_INDIRECT.with(|c| c.set(false));
        }
    }
}

fn prep_laps_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::exec::profiling_on() || std::env::var("DS_STEP_LAPS").ok().as_deref() == Some("1"))
}

thread_local! {
    /// Set during the untimed first preparation of `DS_PREP_TWICE=1`.
    static PREP_WARM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `DS_PREP_TWICE=1` (diagnosis, with the step laps): every stage is
/// prepared once untimed before its timed preparation, whose guest reads
/// then find the caches the first one warmed (the laps' parts without
/// cache misses; frames are slower).
fn prep_warm<T>(f: impl FnOnce() -> T) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("DS_PREP_TWICE").ok().as_deref() == Some("1")) && !PREP_WARM.with(|c| c.get()) {
        PREP_WARM.with(|c| c.set(true));
        let _ = f();
        PREP_WARM.with(|c| c.set(false));
    }
}

/// Starts timing a preparation of stage kind `kind` (0 vertex, 1 pixel,
/// 2 compute).
#[inline]
fn prep_lap_begin(kind: usize) {
    if prep_laps_on() && !PREP_WARM.with(|c| c.get()) {
        PREP_LAPS.with(|l| {
            let mut l = l.borrow_mut();
            l.on = true;
            l.kind = kind;
            l.last = crate::hostarch::cycles();
        });
    }
}

/// A pixel preparation whose plan has a read-only image table: its laps from now on go to kind 4
/// ("pixel with image tables", #21: 2.78 M of NBA's preparations at 23 us; the parts before the
/// plan stay with kind 1).
fn prep_lap_tables() {
    if prep_laps_on() {
        PREP_LAPS.with(|l| {
            let mut l = l.borrow_mut();
            if l.on && l.kind == 1 {
                l.kind = 4;
            }
        });
    }
}

/// Image-table resources of the full path by phase (`DS_STEP_LAPS`): cycles of the base and
/// count, of the picks, of the entries (T# reads, decodes and checks), the tables, and of them those
/// whose picks equal the last ones of their plan and load on the thread, those picked by the
/// records, and the entries in all.
static TABLE_LAPS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

thread_local! {
    /// (Plan key, table load) -> a hash of the last picks (`TABLE_LAPS`' repeats).
    static LAST_PICKS: std::cell::RefCell<HashMap<(u64, u32), u64>> = std::cell::RefCell::new(HashMap::new());
}

fn table_laps_line() -> String {
    let v: Vec<u64> = TABLE_LAPS.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
    if v[3] == 0 {
        return String::new();
    }
    let ns = |c: u64| c as f64 * 1e9 / super::threadcpu::tsc_hz() / v[3] as f64;
    format!("    image tables on the full path ({} tables): base and count {:.0} ns, picks {:.0} ns, entries {:.0} ns each; picks as the last ones of their plan and load {} ({:.1}%), picked by records {}, {:.1} entries a table\n", v[3], ns(v[0]), ns(v[1]), ns(v[2]), v[4], 100.0 * v[4] as f64 / v[3] as f64, v[5], v[6] as f64 / v[3] as f64)
}

/// Adds the cycles since the last lap to part `part`.
#[inline]
fn prep_lap(part: usize) {
    if prep_laps_on() {
        PREP_LAPS.with(|l| {
            let mut l = l.borrow_mut();
            if l.on {
                let now = crate::hostarch::cycles();
                let (k, d) = (l.kind, now.wrapping_sub(l.last));
                l.acc[k][part] += d;
                l.last = now;
            }
        });
    }
}

/// Ends a timed preparation; the sums go to `PREP_PARTS` every 512.
fn prep_lap_end() {
    if prep_laps_on() {
        PREP_LAPS.with(|l| {
            let mut l = l.borrow_mut();
            if !l.on {
                return;
            }
            l.on = false;
            let k = l.kind;
            l.acc[k][PREP_PARTS_N] += 1;
            l.n += 1;
            if l.n >= 512 {
                l.n = 0;
                let acc = std::mem::replace(&mut l.acc, [[0; PREP_PARTS_N + 6]; 5]);
                for (g, a) in PREP_PARTS.iter().zip(acc.iter()) {
                    for (c, &x) in g.iter().zip(a.iter()) {
                        c.fetch_add(x, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        });
    }
}

/// What a full preparation read: words, read ranges, pointers loaded, and
/// its resources.
#[inline]
fn prep_lap_volume(words: usize, ranges: usize, ptrs: usize, resources: usize) {
    if prep_laps_on() {
        PREP_LAPS.with(|l| {
            let mut l = l.borrow_mut();
            if l.on {
                let k = l.kind;
                l.acc[k][PREP_PARTS_N + 2] += words as u64;
                l.acc[k][PREP_PARTS_N + 3] += ranges as u64;
                l.acc[k][PREP_PARTS_N + 4] += ptrs as u64;
                l.acc[k][PREP_PARTS_N + 5] += resources as u64;
            }
        });
    }
}

/// `PREP_PARTS` emptied (`profile reset`).
pub fn reset_prep_parts() {
    for c in PREP_PARTS.iter().flatten().chain(TMPL_CENSUS.iter().flatten()).chain(TABLE_LAPS.iter()) {
        c.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    lean::reset_cycles();
}

/// The profile lines of `PREP_PARTS` ("" before any).
/// The format and swizzle each (program code, resource) read through the
/// run-time decode has seen (`tune fmt_single`): `FMT_MULTI` once it saw two.
static FMT_SEEN: parking_lot::RwLock<Option<HashMap<(u64, usize), u32>>> = parking_lot::RwLock::new(None);
const FMT_MULTI: u32 = u32::MAX;

thread_local! {
    /// This thread's view of `FMT_SEEN` (a pair it saw two formats for, or
    /// one the shared map names so).
    static FMT_LOCAL: std::cell::RefCell<HashMap<(u64, usize), u32>> = std::cell::RefCell::new(HashMap::new());
    /// Moves whenever this thread's `FMT_LOCAL` changes: the lean lane's per-resource
    /// memos of `single_format` hold while it stands (`lean::prepare`).
    static FMT_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[path = "shaders_code.rs"]
pub(crate) mod code;

#[path = "shaders_lean.rs"]
mod lean;
pub use lean::{memo_line as lean_memo_line, memo_window as lean_memo_window};

/// `DS_LEAN_POS=1`: the positional lean census is on (`lean::pos_on`).
pub(super) fn lean_pos_on() -> bool {
    lean::pos_on()
}
pub(super) use lean::{join_content, join_items, join_keys_on, JoinFirst};

/// What a compute stage's template is checked against besides its registers (`tune join`:
/// a joined run's later commands are prepared from its first while these stand): the
/// switches' generation, the batching generation and the title's shader registrations; and
/// whether the lean preparation runs now.
pub(super) fn join_gens() -> Option<[u64; 3]> {
    lean_now().then(|| [super::tune::generation(), BATCH_GEN.load(std::sync::atomic::Ordering::Acquire), crate::hle::libs::agc::shader_registrations()])
}

/// Template lookups by stage [vertex, pixel, compute] and outcome [hit, empty slot, another
/// program in the slot, its shader registrations changed, other keys changed] (`DS_STEP_LAPS`).
static TMPL_CENSUS: [[std::sync::atomic::AtomicU64; 5]; 3] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 5] }; 3];

fn tmpl_census(stage: usize, outcome: usize) {
    if prep_laps_on() {
        TMPL_CENSUS[stage][outcome].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

fn tmpl_census_line() -> String {
    let c: Vec<Vec<u64>> = TMPL_CENSUS.iter().map(|k| k.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect()).collect();
    if c.iter().all(|k| k[0] == 0) {
        return String::new();
    }
    let part = |k: &Vec<u64>| format!("{} hits, {} empty, {} other program, {} registrations moved, {} other keys", k[0], k[1], k[2], k[3], k[4]);
    format!("    stage templates (`DS_STEP_LAPS`): vertex {}; pixel {}; compute {}
", part(&c[0]), part(&c[1]), part(&c[2]))
}

/// `DS_PROFILE_REPEATS=1` with the profiler (the full path's repeat statistics).
fn repeat_stats_on() -> bool {
    static REPEAT_STATS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REPEAT_STATS.get_or_init(|| std::env::var("DS_PROFILE_REPEATS").ok().as_deref() == Some("1")) && super::exec::profiling_on()
}

/// A stage's preparation through the lean lane when it is on (`tune lean`, `lean::prepare`),
/// else (or for what it leaves) through `prepare`; `DS_LEAN_CHECK=1` makes both and compares.
#[allow(clippy::too_many_arguments)]
fn prepare_stage(addr: u64, insts: Arc<Local<Vec<rdna::Inst>>>, code_hash: u64, user: &[u32], spec: &mut Spec, tmpl: u64, tkey: u64) -> Result<Prepared, String> {
    if tkey == 0 || !super::tune::lean() || repeat_stats_on() {
        let t0 = crate::hostarch::cycles();
        let r = prepare(addr, insts, code_hash, user, spec, tmpl);
        lean::time(1, crate::hostarch::cycles().wrapping_sub(t0));
        return r;
    }
    if lean::check_on() {
        let a = lean::prepare(addr, &insts, code_hash, user, spec.stage, spec.user_sgprs, spec.user_base, tkey);
        let b = prepare(addr, insts.clone(), code_hash, user, spec, tmpl);
        if let (Some(Ok(a)), Ok(b)) = (&a, &b) {
            // (A difference in the words alone is checked against a second lean read: the
            // title's data read twice a few microseconds apart.)
            if !lean::compare(a, b, false) {
                if let Some(Ok(a2)) = lean::prepare(addr, &insts, code_hash, user, spec.stage, spec.user_sgprs, spec.user_base, tkey) {
                    if !lean::compare(&a2, b, true) {
                        // The title can be writing that data for longer than the three reads took
                        // (a block of constants several threads' draws read): both made again, a
                        // few times. A wrong rule of the lean path differs every time.
                        let agreed = (0..6).any(|_| {
                            let mut s = spec.clone();
                            s.resources.clear();
                            let (Ok(b), Some(Ok(a))) = (prepare(addr, insts.clone(), code_hash, user, &mut s, tmpl), lean::prepare(addr, &insts, code_hash, user, spec.stage, spec.user_sgprs, spec.user_base, tkey)) else { return false };
                            lean::same(&a, &b)
                        });
                        lean::settled(b, agreed);
                    }
                }
            }
        }
        if let Ok(p) = &b {
            lean::learn(p, spec, tkey);
        }
        return b;
    }
    let t0 = crate::hostarch::cycles();
    let r = prepare(addr, insts, code_hash, user, spec, tmpl);
    let c = crate::hostarch::cycles().wrapping_sub(t0);
    lean::time(2, c);
    if spec.stage == Stage::Fragment {
        lean::pixel(1, c);
    }
    if lean::costs_on() {
        lean::cost_note(addr, 1, c);
    }
    if let Ok(p) = &r {
        lean::learn(p, spec, tkey);
    }
    r
}

/// Whether a template hit tries the lean lane first (`tune lean`, not in its check mode).
fn lean_now() -> bool {
    super::tune::lean() && !lean::check_on() && !repeat_stats_on()
}

/// A template's content key for the lean lane: its specialization without resources and
/// program address, hashed (0, no lean preparations, in the diagnosis modes that key
/// translations by address).
fn tmpl_key(spec: &Spec) -> u64 {
    static BY_ADDRESS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *BY_ADDRESS.get_or_init(|| std::env::var_os("DS_WAVEMASK").is_some() || std::env::var_os("DS_LOCKSTEP_OFF").is_some() || std::env::var_os("DS_TR_PICK").is_some()) {
        return 0;
    }
    let mut s = spec.clone();
    s.resources = Vec::new();
    s.code_base = 0;
    let mut h = super::fx::FxHasher::default();
    s.hash(&mut h);
    // (Which programs trace is known in `prepare` only: without this a program met before a live
    // switch of `rt_hw` would keep the translation it had.)
    if bvh_hw() {
        h.write_u32(0x4256_4857);
    }
    // (And `rays` likewise.)
    match super::tune::rays() {
        0 => {}
        v => h.write_u32(0x5241_5900 | (v != 1) as u32),
    }
    // (And `ray_walk`: `ray_modes`.)
    h.write_u32(super::tune::ray_walk() & 3);
    h.finish() | 1
}

/// Whether a slot that has had two formats begins the next start as one of several
/// (`DS_KEEP_SEVERAL=1`, `seed_formats`). Off, it begins with the one again, and each such slot
/// that changes in play makes one more version: Yotei's cs 0x80001c0300 (519,000 SPIR-V words)
/// had five, in 14 versions, and was built twice in one session's play, 6 s each (2026-12-30).
fn keep_several() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_KEEP_SEVERAL").is_ok_and(|v| v.trim() == "1"))
}

/// Whether a learned spec shows that slot `i` had several formats: decoded at run time there, and
/// another slot not. (With all of them so it is a stand-in, `fmt_run_time`, and says nothing.)
fn names_several(spec: &[ResSpec], i: usize) -> bool {
    matches!(spec.get(i), Some(ResSpec::Buffer { format: translate::FORMAT_RT, .. }))
        && spec.iter().any(|r| matches!(r, ResSpec::Buffer { format, .. } if *format != translate::FORMAT_RT && translate::rt_format_entry(*format as u16) != 0))
}

/// Seeds the formats a program's learned specs (`specs`, each a resource
/// list) give its formatted buffers: one format and swizzle in all of them a
/// single format, two different ones several (run-time); specs keyed with the
/// run-time decode say nothing, but for `keep_several`. Pairs already seen are left as they are.
pub(crate) fn seed_formats(code: u64, specs: &[&[ResSpec]]) {
    // `DS_FMT_SEED=0` (diagnosis): nothing seeded, so precompiles key
    // format-loaded buffers run-time as specs learned before 2026-11-06 do,
    // and dispatches meet their specialized keys as first uses
    // (`fmt_run_time`).
    static SEED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*SEED.get_or_init(|| std::env::var("DS_FMT_SEED").ok().as_deref() != Some("0")) {
        return;
    }
    seed_formats_as(code, specs, keep_several());
}

/// `seed_formats`; `several`: `keep_several`.
fn seed_formats_as(code: u64, specs: &[&[ResSpec]], several: bool) {
    let n = specs.iter().map(|s| s.len()).max().unwrap_or(0);
    for i in 0..n {
        let mut one: Option<u32> = None;
        let mut multi = several && specs.iter().any(|s| names_several(s, i));
        for s in specs {
            if let Some(ResSpec::Buffer { format, dst_sel }) = s.get(i) {
                if translate::rt_format_entry(*format as u16) != 0 {
                    let v = (*format as u32) << 16 | *dst_sel as u32;
                    match one {
                        None => one = Some(v),
                        Some(o) if o != v => multi = true,
                        _ => {}
                    }
                }
            }
        }
        let Some(v) = one else { continue };
        let v = if multi { FMT_MULTI } else { v };
        FMT_SEEN.write().get_or_insert_with(HashMap::new).entry((code, i)).or_insert(v);
    }
}

/// Whether `(code, res)` holds `format` and `dst_sel` as its one format
/// (`seed_formats`, or the dispatches seen so far).
fn seeded_single(code: u64, res: usize, format: u8, dst_sel: u16) -> bool {
    let want = (format as u32) << 16 | dst_sel as u32;
    FMT_SEEN.read().as_ref().and_then(|m| m.get(&(code, res)).copied()) == Some(want)
}

thread_local! {
    /// Set while `with_fmt_rt` runs.
    static FMT_FORCE_RT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with the compute preparations it makes taking every formatted buffer at run time
/// (`translate::FORMAT_RT`), as the run-time variant a missing specialized key falls back to
/// (`fmt_run_time`), without noting formats (`single_format`): a batched program's run-time
/// variant is made beside its specialized one in the background (`gpu::compile`; 2026-11-19:
/// 30 of a first walk's 48 run-time variant misses were batched dispatches, whose run-time
/// variant the launcher's preparation never makes).
pub fn with_fmt_rt<T>(f: impl FnOnce() -> T) -> T {
    FMT_FORCE_RT.with(|c| c.set(true));
    let r = f();
    FMT_FORCE_RT.with(|c| c.set(false));
    r
}

thread_local! {
    /// Set while `with_scanned` runs.
    static FMT_SCANNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f`, a preparation from registers scanned ahead of execution, without noting the formats
/// it meets (`single_format`): its tables may not be written yet. GTA VI's were not, and what they
/// held made every formatted buffer of its deferred programs one of several formats, so that the
/// dispatches themselves decoded formats at run time, in this run and (learned) in the next.
pub(crate) fn with_scanned<T>(f: impl FnOnce() -> T) -> T {
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            FMT_SCANNED.with(|c| c.set(false));
        }
    }
    FMT_SCANNED.with(|c| c.set(true));
    let _off = Off;
    f()
}

/// Whether resource `res` of the program with code `code` can be specialized
/// to `format` and `dst_sel`: the first pair seen for it, or the same as
/// before; a different one makes it run-time from now on (every thread). A
/// specialized translation is used only for V#s of its own format.
fn single_format(code: u64, res: usize, format: u8, dst_sel: u16) -> bool {
    if FMT_FORCE_RT.with(|c| c.get()) {
        return false;
    }
    // (Diagnosis, `DS_FMT_RT_ONLY=1`: every typed buffer through the run-time
    // decode, never specialized: checks of `FORMAT_RT` loads and stores.)
    static RT_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *RT_ONLY.get_or_init(|| std::env::var("DS_FMT_RT_ONLY").ok().as_deref() == Some("1")) {
        return false;
    }
    let want = (format as u32) << 16 | dst_sel as u32;
    let key = (code, res);
    if FMT_SCANNED.with(|c| c.get()) {
        return FMT_SEEN.read().as_ref().and_then(|m| m.get(&key).copied()).is_none_or(|v| v == want);
    }
    let local = FMT_LOCAL.with(|l| l.borrow().get(&key).copied());
    let seen = match local {
        Some(v) => v,
        None => {
            let shared = FMT_SEEN.read().as_ref().and_then(|m| m.get(&key).copied());
            let v = match shared {
                Some(v) => v,
                None => *FMT_SEEN.write().get_or_insert_with(HashMap::new).entry(key).or_insert(want),
            };
            FMT_LOCAL.with(|l| l.borrow_mut().insert(key, v));
            FMT_GEN.with(|g| g.set(g.get() + 1));
            v
        }
    };
    if seen == want {
        return true;
    }
    if seen != FMT_MULTI {
        // Another format: run-time for every thread from now on.
        let shared = *FMT_SEEN.write().get_or_insert_with(HashMap::new).entry(key).and_modify(|v| {
            if *v != want {
                *v = FMT_MULTI;
            }
        }).or_insert(FMT_MULTI);
        FMT_LOCAL.with(|l| l.borrow_mut().insert(key, shared));
        FMT_GEN.with(|g| g.set(g.get() + 1));
        return shared == want;
    }
    false
}

/// The format and swizzle a null V# (no records, no format) of a compute program's formatted buffer
/// is keyed by: its resource's one format where that is known, so that a slot bound later, or not
/// always, keys one translation and not two. Every read of it is out of range and gives 0 whatever
/// the format, but for a component the swizzle makes 1: then (and with no format known) None, and
/// the null V# keys its own. GTA VI's deferred programs: 106 of 569 versions, 15 s each on Metal
/// (2026-12-27). `DS_NULL_FMT=0`: off.
///
/// With no format known (`use_format`): the one its program's use of the value names. A first
/// start's first dispatches find the slots empty, so each program was made for them and again once
/// they were bound: 166 of GTA VI's, 193 of the 640 s its pipelines took (2026-12-29). A guess that
/// the bound V# doesn't bear out costs what no guess did. `DS_NULL_FMT=1`: known ones only.
fn null_format(code: u64, res: usize, v: &Vsharp, loads: u64, use_format: impl Fn() -> Option<(u8, u16)>) -> Option<(u8, u16)> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if v.format != 0 || v.byte_size() != Some(0) || !*ON.get_or_init(|| std::env::var("DS_NULL_FMT").ok().as_deref() != Some("0")) {
        return None;
    }
    if FMT_FORCE_RT.with(|c| c.get()) {
        return Some((translate::FORMAT_RT, 0));
    }
    let key = (code, res);
    let seen = FMT_LOCAL.with(|l| l.borrow().get(&key).copied()).or_else(|| FMT_SEEN.read().as_ref().and_then(|m| m.get(&key).copied()));
    let Some(seen) = seen else {
        static GUESS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        return if *GUESS.get_or_init(|| std::env::var("DS_NULL_FMT").ok().as_deref() != Some("1")) { use_format() } else { None };
    };
    if seen == FMT_MULTI {
        return Some((translate::FORMAT_RT, 0));
    }
    let (format, dst_sel) = ((seen >> 16) as u8, seen as u16);
    // (No component read is the constant 1; the fourth often is one, and seldom read.)
    let one = |c: u32| dst_sel >> (3 * c) & 7 == 1;
    (!(0..3).any(one) && !(one(3) && loads & (1 << res.min(63)) != 0)).then_some((format, dst_sel))
}

/// The resources with a formatted load of all four components (a bit each, all past 63 one).
fn wide_formats(insts: &[rdna::Inst], plan: &Plan) -> u64 {
    insts.iter().fold(0, |m, i| {
        let wide = i.name().is_some_and(|n| n.strip_prefix('t').unwrap_or(n).strip_prefix("buffer_load_format_").is_some_and(|c| c.ends_with("xyzw")));
        match plan.inst_res.get(&i.pc) {
            Some(&(r, _)) if wide => m | 1 << r.min(63),
            _ => m,
        }
    })
}

#[test]
fn a_slot_that_had_several_formats_keeps_them_in_the_next_start() {
    let b = |format: u8| ResSpec::Buffer { format, dst_sel: if format == translate::FORMAT_RT { 0 } else { 516 } };
    let rt = translate::FORMAT_RT;
    // Slot 0 changed in one start, slot 1 in another; slot 2 never; the last is a stand-in.
    let learned = [vec![b(5), b(5), b(5)], vec![b(rt), b(5), b(5)], vec![b(5), b(rt), b(5)], vec![b(rt); 3]];
    let specs: Vec<&[ResSpec]> = learned.iter().map(|s| s.as_slice()).collect();
    let single = |code| [0, 1, 2].map(|i| seeded_single(code, i, 5, 516));
    seed_formats_as(0x5CA4_0101, &specs, false);
    assert_eq!(single(0x5CA4_0101), [true; 3], "as before: each start begins with the one format");
    seed_formats_as(0x5CA4_0102, &specs, true);
    assert_eq!(single(0x5CA4_0102), [false, false, true]);
    assert!(!single_format(0x5CA4_0102, 0, 5, 516) && single_format(0x5CA4_0102, 2, 5, 516), "the first dispatch asks for that version");
    // A stand-in beside the plain version says nothing of any slot.
    seed_formats_as(0x5CA4_0103, &[specs[0], specs[3]], true);
    assert_eq!(single(0x5CA4_0103), [true; 3]);
}

#[test]
fn a_null_buffer_takes_its_slots_format() {
    let code = 0x5CA4_0002;
    let null = Vsharp::decode(&[0; 4]);
    assert_eq!(null_format(code, 3, &null, 0, || None), None, "no format known");
    assert_eq!(null_format(code, 3, &null, 0, || Some((13, 516))), Some((13, 516)), "what the program's use of it names");
    assert!(single_format(code, 3, 20, 516));
    assert_eq!(null_format(code, 3, &null, 0, || None), Some((20, 516)));
    assert_eq!(null_format(code, 3, &null, 0, || Some((13, 516))), Some((20, 516)), "the known one counts");
    assert_eq!(null_format(code, 3, &null, 1 << 3, || None), None, "its fourth component, the constant 1, is read");
    let mut bound = null;
    bound.num_records = 1;
    assert_eq!(null_format(code, 3, &bound, 0, || None), None, "not null");
    assert!(!single_format(code, 3, 13, 516));
    assert_eq!(null_format(code, 3, &null, 0, || None), Some((translate::FORMAT_RT, 0)), "several formats: read at run time");
}

#[test]
fn a_single_components_use_names_its_format() {
    // `buffer_load_format_x v1` of the V# at s0 and what reads it: an integer or a float addition,
    // or nothing; then all four components.
    let format = |load: u32, then: Option<u32>| {
        let words: Vec<u32> = [load, 0x8000_0100].into_iter().chain(then).chain([0xbf81_0000]).collect();
        let insts = rdna::decode_program(&words).unwrap();
        single_use_format(&insts, &rdna::analysis::analyze(&insts, 8, 0), 0)
    };
    // (v_add_nc_u32 v2, v1, v1; v_add_f32 v2, v1, v1.)
    let (int, float) = (0x25 << 25 | 2 << 17 | 1 << 9 | 0x101, 0x03 << 25 | 2 << 17 | 1 << 9 | 0x101);
    assert_eq!(format(0xe000_2000, Some(int)), Some((20, 516)));
    assert_eq!(format(0xe000_2000, Some(float)), Some((13, 516)));
    assert_eq!(format(0xe000_2000, None), Some((20, 516)));
    assert_eq!(format(0xe00c_2000, Some(float)), None, "four components");
}

/// Specialized compute keys whose translation and pipeline are being made
/// in the background (`fmt_later`), by (plan key, spec hash); their count.
/// Until then their preparations take the run-time variant (`fmt_run_time`).
static FMT_PENDING: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
/// `DS_BVH_MISS=1` (GTA 6 trick, gta-vo): ray tracing off. Every ray-node test
/// (`image_bvh*_intersect_ray`, emulated in arithmetic: `rdna::translate::bvh`) answers "nothing
/// hit" (`Spec::bvh_miss`), so the programs that trace end their walk at once and write their
/// no-hit results; their outputs stay well defined, where skipping the programs (`DS_SKIP_CS`)
/// left stale tiles. GTA's three tracing passes cost ~107 ms of GPU time per frame (v104d).
/// A list of program addresses in hex (`DS_BVH_MISS=1071ddd200,1071e2b800`) does so for those
/// alone: the rays that light the scene go on while the dearest passes are off. With every ray
/// missing, GTA's surfaces get no bounced light: rooms and faces out of the sun are black.
/// `tune rays` 1 / 2 overrides it live, to compare one view with rays and without.
fn bvh_miss(addr: u64) -> bool {
    match super::tune::rays() {
        0 => {}
        v => return v != 1,
    }
    static MISS: std::sync::OnceLock<BvhMiss> = std::sync::OnceLock::new();
    match MISS.get_or_init(|| BvhMiss::parse(&std::env::var("DS_BVH_MISS").unwrap_or_default())) {
        BvhMiss::All => true,
        BvhMiss::Of(list) => list.contains(&addr),
    }
}

/// What `DS_BVH_MISS` names.
#[derive(Debug, PartialEq)]
enum BvhMiss {
    All,
    Of(Vec<u64>),
}

impl BvhMiss {
    fn parse(v: &str) -> Self {
        match v.trim() {
            "1" => BvhMiss::All,
            v => BvhMiss::Of(v.split(',').filter_map(|x| u64::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).filter(|&a| a != 0).collect()),
        }
    }
}

#[cfg(test)]
#[test]
fn bvh_miss_names_programs() {
    assert_eq!(BvhMiss::parse("1"), BvhMiss::All);
    assert_eq!(BvhMiss::parse(""), BvhMiss::Of(vec![]));
    assert_eq!(BvhMiss::parse("0"), BvhMiss::Of(vec![]));
    assert_eq!(BvhMiss::parse("0x1071ddd200, 1071e2b800"), BvhMiss::Of(vec![0x10_71dd_d200, 0x10_71e2_b800]));
}

/// Written null T#s bound as null storage views (`prepare`).
static NULL_STORES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FMT_PENDING_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Keys whose background making failed: made in place from then on (which
/// reports the error).
static FMT_FAILED: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
/// The background jobs, their workers, and [preparations given the run-time
/// variant, specialized keys queued, made, ns making them, failed, first
/// uses made in place (no run-time variant ready), run-time variants still
/// compiling ahead, run-time variants made from the store].
struct FmtJob {
    addr: u64,
    insts: Arc<Vec<rdna::Inst>>,
    plan: Arc<Plan>,
    plan_key: u64,
    spec_hash: u64,
    spec: Spec,
    key_spec: Spec,
}
static FMT_JOBS: Mutex<std::collections::VecDeque<FmtJob>> = Mutex::new(std::collections::VecDeque::new());
static FMT_CV: parking_lot::Condvar = parking_lot::Condvar::new();
static FMT_WORKERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FMT_STATS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// The one-format workers' thread name (a number follows).
const FMT_WORKER: &str = "gpu-fmt";

/// (Not `gpu-fmt-rt`, whose run-time variants a dispatch may wait for.)
pub(crate) fn is_fmt_worker(thread: &str) -> bool {
    thread.strip_prefix(FMT_WORKER).is_some_and(|n| n.starts_with(|c: char| c.is_ascii_digit()))
}

/// Whether a one-format worker leaves its next job for now: another build runs or waits, or the game
/// stands still for its shaders. Its version is an improvement over one the game already runs; in the
/// first minute of a cold GTA VI two workers spent 213 s on 258 of them while other programs were
/// built where their dispatches stood (2026-12-29). `DS_FMT_LAST=0`: it never does.
fn fmt_steps_back(on: bool, others_built: bool, others_queued: u64, standing: bool) -> bool {
    on && (others_built || others_queued != 0 || standing)
}

#[cfg(test)]
#[test]
fn one_format_builds_come_after_all_others() {
    assert!(!fmt_steps_back(true, false, 0, false), "nothing else to build");
    assert!(fmt_steps_back(true, true, 0, false) && fmt_steps_back(true, false, 1, false) && fmt_steps_back(true, false, 0, true));
    assert!(!fmt_steps_back(false, true, 9, true), "switched off");
    assert!(is_fmt_worker("gpu-fmt0") && !is_fmt_worker("gpu-fmt-rt") && !is_fmt_worker("gpu-gfx"));
}

fn fmt_wait_turn() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("DS_FMT_LAST").ok().as_deref() != Some("0"));
    while fmt_steps_back(on, super::exec::needed_pipe_in_flight(), super::compile::queued_builds(), super::shaderpause::paused()) {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// Whether a specialized key is being made in the background.
fn fmt_pending(plan_key: u64, spec_hash: u64) -> bool {
    FMT_PENDING_N.load(std::sync::atomic::Ordering::Acquire) != 0 && FMT_PENDING.lock().as_ref().is_some_and(|s| s.contains(&(plan_key, spec_hash)))
}

/// Whether making a specialized key in the background failed.
fn fmt_failed(plan_key: u64, spec_hash: u64) -> bool {
    FMT_STATS[4].load(std::sync::atomic::Ordering::Relaxed) != 0 && FMT_FAILED.lock().as_ref().is_some_and(|s| s.contains(&(plan_key, spec_hash)))
}

/// The run-time variant of a compute stage whose buffers were specialized to their one format and whose
/// specialized translation is missing: its translation when it and its
/// pipeline are made, or when the store holds its pipeline (else None: the
/// specialized one is made in place). `key_spec` is the specialized key
/// spec, `code_base` the dispatch's.
#[allow(clippy::too_many_arguments)]
fn fmt_run_time(key_spec: &Spec, plan_key: u64, addr: u64, insts: &[rdna::Inst], plan: &Arc<Plan>, code_base: u64) -> Option<Arc<Translated>> {
    // (All of them: past the 64th none was, and the programs of GTA VI that have one there never
    // found their variant.)
    let rt = run_time_key(key_spec, insts, plan);
    let h = {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        rt.hash(&mut h);
        h.finish()
    };
    let t = LOCAL_TRANSLATIONS.with(|c| c.borrow().get(&(plan_key, h)).cloned()).or_else(|| TRANSLATIONS.lock().as_ref().and_then(|m| m.get(&(plan_key, h)).cloned()));
    if let Some(t) = &t {
        if t.spec != rt {
            return None;
        }
        if super::exec::compute_pipe_ready(t) {
            return Some(t.clone());
        }
        // (Its pipeline still compiling ahead of use, as after a level load:
        // the dispatch waits for that compile, begun earlier, instead of
        // compiling the specialized one where it stands.)
        if super::exec::compute_pipe_in_flight(t) {
            FMT_STATS[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some(t.clone());
        }
    }
    // Its pipeline in the store, as the launcher's shader preparation leaves
    // the run-time variants (it cannot know the formats dispatches bind):
    // made from its binaries in milliseconds instead of a compile of the
    // specialized key where the dispatch stands (2026-11-11: 1,032 of a
    // prepared session's 1,080 compute first uses). Both push modes are
    // looked up before translating.
    if !super::exec::compute_key_stored(plan_key ^ h.rotate_left(1)) {
        // (Diagnosis, DS_FMT_MISS_TRACE=1: the preparation's guess for the same program against
        // the run-time variant looked up.)
        static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| match std::env::var("DS_FMT_MISS_TRACE").ok().and_then(|v| v.parse::<u32>().ok()) {
            Some(1) => 24,
            Some(n) => n,
            None => 0,
        });
        if limit > 0 {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < limit {
                let code_hash = plan_key ^ (rt.user_sgprs as u64) << 48 ^ (rt.user_base as u64) << 56;
                let mut g = guess_compute_spec(0, insts, plan, code_hash, rt.cs_rsrc2, rt.cs_local_size, Some(rt.wave64));
                if g.lod_stats && !g.batched && cs_lod_rotation() && !rt.lod_stats {
                    g.lod_stats = false;
                    g.lod_lean = false;
                }
                let gh = {
                    let mut x = std::collections::hash_map::DefaultHasher::new();
                    g.hash(&mut x);
                    x.finish()
                };
                let stored = super::exec::compute_key_stored(plan_key ^ gh.rotate_left(1));
                crate::info!("fmt miss: cs {addr:#x} code {code_hash:#x} rsrc2 {:#x} local {:?} user_base {}: guess stored {stored}, guess == run-time {}; differs: {}", rt.cs_rsrc2, rt.cs_local_size, rt.user_base, g == rt, super::exec::spec_diff(&g, &rt));
                // (`DS_FMT_MISS_SPEC=1`: the run-time variant's whole spec, to set beside the
                // preparation's `prep obj:` line, `DS_CB_OBJ`.)
                if std::env::var("DS_FMT_MISS_SPEC").ok().as_deref() == Some("1") {
                    crate::info!("fmt miss spec: cs {addr:#x} code {code_hash:#x}: {rt:?}");
                }
            }
        }
        return None;
    }
    let t = match t {
        Some(t) => t,
        None => {
            let mut spec = rt.clone();
            spec.code_base = code_base;
            let t = translate_kept(addr, insts, plan, plan_key, h, &spec, rt).ok()?;
            LOCAL_TRANSLATIONS.with(|c| c.borrow_mut().insert((plan_key, h), t.clone()));
            t
        }
    };
    if !super::exec::compute_pipe_stored(&t) {
        return None;
    }
    FMT_STATS[7].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(t)
}

/// Queues a specialized key's translation and pipeline (false when it is
/// already queued); its preparations take the run-time variant until both
/// are made.
fn fmt_later(job: FmtJob) -> bool {
    use std::sync::atomic::Ordering;
    {
        let mut g = FMT_PENDING.lock();
        if !g.get_or_insert_with(std::collections::HashSet::new).insert((job.plan_key, job.spec_hash)) {
            return false;
        }
        FMT_PENDING_N.fetch_add(1, Ordering::AcqRel);
    }
    FMT_STATS[1].fetch_add(1, Ordering::Relaxed);
    FMT_JOBS.lock().push_back(job);
    // Two workers below normal priority (an area's first uses come
    // together; the largest programs take seconds).
    while FMT_WORKERS.load(Ordering::Relaxed) < 2 {
        let i = FMT_WORKERS.fetch_add(1, Ordering::Relaxed);
        if i >= 2 {
            break;
        }
        let name = format!("{FMT_WORKER}{i}");
        let _ = crate::thread::spawn_host(&name.clone(), 8 << 20, Box::new(move || fmt_worker(name)));
    }
    FMT_CV.notify_one();
    true
}

fn fmt_worker(name: String) {
    use std::sync::atomic::Ordering;
    crate::log::set_thread_name(&name);
    unsafe {
        crate::platform::os::Win32::System::Threading::SetThreadPriority(crate::platform::os::Win32::System::Threading::GetCurrentThread(), crate::platform::os::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL);
    }
    loop {
        let j = {
            let mut g = FMT_JOBS.lock();
            loop {
                if let Some(j) = g.pop_front() {
                    break j;
                }
                FMT_CV.wait(&mut g);
            }
        };
        fmt_wait_turn();
        let t = std::time::Instant::now();
        let key=j.plan_key ^ j.spec_hash.rotate_left(1);
        let r = super::precompile::shared::guard::build(key,||translate_kept(j.addr, &j.insts, &j.plan, j.plan_key, j.spec_hash, &j.spec, j.key_spec).and_then(|tr| super::exec::precompile_translation(&tr, j.addr).ok_or_else(|| "pipeline creation failed".to_string())));
        match r {
            Ok(_) => {
                FMT_STATS[2].fetch_add(1, Ordering::Relaxed);
                FMT_STATS[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            // (Its next preparation makes it in place and reports why.)
            Err(e) => {
                FMT_FAILED.lock().get_or_insert_with(std::collections::HashSet::new).insert((j.plan_key, j.spec_hash));
                if FMT_STATS[4].fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::warn!("gpu: making cs {:#x}'s specialized translation in the background failed: {e}", j.addr);
                }
            }
        }
        if FMT_PENDING.lock().as_mut().is_some_and(|s| s.remove(&(j.plan_key, j.spec_hash))) {
            FMT_PENDING_N.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Status line: first uses of specialized compute keys.
pub fn fmt_line() -> String {
    let v: Vec<u64> = FMT_STATS.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
    if v.iter().all(|&x| x == 0) {
        return String::new();
    }
    format!(
        "    compute keys specialized to one format, first uses: {} made in the background ({} made, {:.1} s; {} failed; {} pending now), {} preparations ran the run-time variant meanwhile ({} of them with its pipeline still compiling ahead; {} first uses made it from the store); {} made in place (no run-time variant)\n",
        v[1],
        v[2],
        v[3] as f64 / 1e9,
        v[4],
        FMT_PENDING_N.load(std::sync::atomic::Ordering::Relaxed),
        v[0],
        v[6],
        v[7],
        v[5]
    )
}

/// `tune prep_memo` (diagnosis): stage preparations memoized by key during
/// replay iterations (`prep_memo_key`), in shards; [copies served, kept].
static PREP_MEMO: [Mutex<Option<super::fx::Map<u64, Prepared>>>; 64] = [const { Mutex::new(None) }; 64];
static PREP_MEMO_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Empties the memo (a replay starts).
pub fn prep_memo_clear() {
    for s in &PREP_MEMO {
        *s.lock() = None;
    }
}

/// The memo key of a stage preparation at `packet`: the registers it reads
/// and `extra` (how it is prepared).
pub fn prep_memo_key<R: RegRead + ?Sized>(kind: StageKind, packet: u64, r: &R, extra: u64) -> u64 {
    let (sh, ctx) = reg_lists(kind);
    let mut h = super::fx::FxHasher::default();
    h.write_u64(packet);
    h.write_u64(kind as u64);
    h.write_u64(extra);
    // (A buffer found past a hole changes the preparation of its program, `holes`: that
    // program's bits, not a count of all.)
    let pgm = match kind {
        StageKind::Compute => CS_PGM_LO,
        StageKind::Pixel => PS_PGM_LO,
        StageKind::Vertex => ES_PGM_LO,
    };
    h.write_u64(super::holes::at(((r.sh(pgm) as u64) | ((r.sh(pgm + 1) as u64 & 0xFF) << 32)) << 8));
    for &i in sh {
        h.write_u32(r.sh(i));
    }
    for &a in ctx {
        h.write_u32(r.ctx(a));
    }
    h.finish()
}

/// The memoized preparation of `key` (a copy), else `f`'s, kept.
pub fn prep_memo(key: u64, f: impl FnOnce() -> Result<Prepared, String>) -> Result<Prepared, String> {
    use std::sync::atomic::Ordering;
    let shard = &PREP_MEMO[((key ^ (key >> 32)) & 63) as usize];
    if let Some(p) = shard.lock().as_ref().and_then(|m| m.get(&key).cloned()) {
        PREP_MEMO_STATS[0].fetch_add(1, Ordering::Relaxed);
        return Ok(p);
    }
    let p = f()?;
    // (The key has a pixel stage's own registers only.)
    if !p.tr.plan.flats.is_empty() {
        return Ok(p);
    }
    shard.lock().get_or_insert_with(Default::default).insert(key, p.clone());
    PREP_MEMO_STATS[1].fetch_add(1, Ordering::Relaxed);
    Ok(p)
}

/// Profile line of the memo ("" when unused).
pub fn prep_memo_line() -> String {
    let v: Vec<u64> = PREP_MEMO_STATS.iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
    if v[0] == 0 && v[1] == 0 {
        return String::new();
    }
    format!("    replay preparation memo (`tune prep_memo`): {} copies served, {} kept
", v[0], v[1])
}

/// `DS_FMT_CENSUS=1` (diagnosis): the formats and swizzles compute stages
/// read through `FORMAT_RT`, per (program code, resource): [(format,
/// dst_sel) -> preparations], with the program's address.
static FMT_CENSUS: parking_lot::Mutex<Option<HashMap<(u64, usize), (u64, HashMap<(u16, u16), u64>)>>> = parking_lot::Mutex::new(None);

fn fmt_census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_FMT_CENSUS").ok().as_deref() == Some("1"))
}

fn fmt_census_note(code: u64, addr: u64, res: usize, format: u16, dst_sel: u16) {
    let mut g = FMT_CENSUS.lock();
    let e = g.get_or_insert_with(HashMap::new).entry((code, res)).or_insert_with(|| (addr, HashMap::new()));
    *e.1.entry((format, dst_sel)).or_default() += 1;
}

/// The census's lines (`DS_FMT_CENSUS=1`; in the step laps' report): per
/// program, its run-time-format resources by preparations, the formats seen.
pub fn fmt_census_lines() -> String {
    let g = FMT_CENSUS.lock();
    let Some(m) = g.as_ref() else { return String::new() };
    // Per program: preparations (the most counted resource's), resources.
    let mut progs: HashMap<u64, (u64, u64, Vec<(usize, Vec<((u16, u16), u64)>)>)> = HashMap::new();
    for (&(code, res), (addr, f)) in m.iter() {
        let n: u64 = f.values().sum();
        let e = progs.entry(code).or_insert((*addr, 0, Vec::new()));
        e.1 = e.1.max(n);
        let mut fs: Vec<((u16, u16), u64)> = f.iter().map(|(k, v)| (*k, *v)).collect();
        fs.sort_by(|a, b| b.1.cmp(&a.1));
        e.2.push((res, fs));
    }
    let mut v: Vec<_> = progs.into_iter().collect();
    v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
    let (single, multi) = v.iter().fold((0u64, 0u64), |(s, m), (_, (_, n, rs))| if rs.iter().all(|(_, fs)| fs.len() == 1) { (s + n, m) } else { (s, m + n) });
    let mut out = format!("    run-time formats (`DS_FMT_CENSUS`): {} programs; preparations of programs whose every such resource saw one format {}, of the others {}; the most prepared:\n", v.len(), single, multi);
    for (code, (addr, n, mut rs)) in v.into_iter().take(40) {
        rs.sort_by_key(|r| r.0);
        let parts: Vec<String> = rs.iter().map(|(r, fs)| format!("#{r} {}", fs.iter().map(|((f, d), c)| format!("fmt {f} sel {d:#05x} x{c}")).collect::<Vec<_>>().join(" / "))).collect();
        out.push_str(&format!("      cs {addr:#x} (code {code:#x}) {n} preparations: {}\n", parts.join("; ")));
    }
    out
}

/// V#s of formatted accesses whose FORMAT names no gfx10 format: 78-127 (the table jumps from
/// 77 to 128, `rdna::format`), or 0 on a descriptor with a base or records (an all-zero V# is an
/// unbound one). Counted per format; the first three of each are logged with their four words
/// and where the words were read from, to tell a format missing from the table from a
/// descriptor read from the wrong place (`odd_format_line`).
static ODD_FORMATS: Mutex<Option<std::collections::BTreeMap<u8, u64>>> = Mutex::new(None);

/// Image resources prepared from a 128-bit T# (MIMG r128: four words, the upper four read as 0):
/// [all, those naming an image].
static R128_IMAGES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Status line of `R128_IMAGES` (empty while none was prepared).
pub fn r128_line() -> String {
    let [n, real] = R128_IMAGES.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
    if n == 0 {
        return String::new();
    }
    format!("    images from 128-bit T#s (r128): {n} preparations, {real} naming an image\n")
}

/// Whether a formatted access's V# names no gfx10 format (see `ODD_FORMATS`).
pub fn odd_format(v: &Vsharp) -> bool {
    (78..=127).contains(&v.format) || (v.format == 0 && (v.base != 0 || v.num_records != 0))
}

fn note_odd_format(stage: Stage, addr: u64, code: u64, res: usize, v: &Vsharp, from: &dyn std::fmt::Debug) {
    if !odd_format(v) {
        return;
    }
    let n = {
        let mut g = ODD_FORMATS.lock();
        let e = g.get_or_insert_with(Default::default).entry(v.format).or_insert(0);
        *e += 1;
        *e
    };
    if n <= 3 {
        crate::warn!(
            "odd buffer format {}: {stage:?} shader {addr:#x} (code {code:016x}) resource {res}: V# {:08x?} (base {:#x}, stride {}, records {}, dst_sel {:#05x}, oob {}) read from {from:?}",
            v.format,
            v.raw,
            v.base,
            v.stride,
            v.num_records,
            v.dst_sel,
            v.oob_select
        );
    }
}

/// The status line of `ODD_FORMATS` (empty while none was seen).
pub fn odd_format_line() -> String {
    let g = ODD_FORMATS.lock();
    let Some(m) = g.as_ref().filter(|m| !m.is_empty()) else { return String::new() };
    let parts: Vec<String> = m.iter().map(|(f, n)| format!("{f} x{n}")).collect();
    format!("    buffer formats naming no gfx10 format (formatted accesses, preparations): {}\n", parts.join(", "))
}

pub fn prep_parts_line() -> String {
    let hz = super::threadcpu::tsc_hz();
    let mut s = lean::status() + &tmpl_census_line();
    s.push_str(&table_laps_line());
    s.push_str(&dim0_table_line());
    if cube_tables() {
        s.push_str(&format!("    cube tables: {} preparations held textures and no cube\n", CUBE_TABLES_FLAT.load(std::sync::atomic::Ordering::Relaxed)));
    }
    for (k, name) in ["vertex", "pixel", "compute", "compute, indirect dispatches", "pixel with image tables (from the plan on)"].iter().enumerate() {
        let v: Vec<u64> = PREP_PARTS[k].iter().map(|c| c.load(std::sync::atomic::Ordering::Relaxed)).collect();
        let n = v[PREP_PARTS_N];
        if n == 0 {
            continue;
        }
        let ns = |c: u64| c as f64 * 1e9 / hz / n as f64;
        let total: u64 = v[..PREP_PARTS_N].iter().sum();
        let parts: Vec<String> = PREP_PART_NAMES.iter().zip(v.iter()).map(|(p, &c)| format!("{p} {:.0}", ns(c))).collect();
        let full = n.max(1) as f64;
        s.push_str(&format!(
            "    stage preparation by part, {name} ({n} preparations; {:.0} ns each): {}; one read {:.1} words in {:.1} ranges, {:.1} pointers, {:.1} resources\n",
            ns(total),
            parts.join(", "),
            v[PREP_PARTS_N + 2] as f64 / full,
            v[PREP_PARTS_N + 3] as f64 / full,
            v[PREP_PARTS_N + 4] as f64 / full,
            v[PREP_PARTS_N + 5] as f64 / full
        ));
    }
    s
}

pub fn prepare_compute<R: RegRead + ?Sized>(cp: &R, wave64: bool) -> Result<Prepared, String> {
    ordinary_after_refusal(prepare_compute_budget_inner(cp, wave64)?)
}

fn prepare_compute_budget_inner<R: RegRead + ?Sized>(cp: &R, wave64: bool) -> Result<Prepared, String> {
    if super::tune::r2() && matches!(super::tune::gpu_chains(), 0 | 3) && !PROBE_ON.load(std::sync::atomic::Ordering::Relaxed) && FORCE_BATCHED.with(|f| f.get()) == 0 && tess_pass() == 0 {
        return prepare_compute_r2(cp, wave64);
    }
    prep_warm(|| prepare_compute(cp, wave64));
    prep_lap_begin(if prep_laps_on() && PREP_INDIRECT.with(|c| c.get()) { 3 } else { 2 });
    let sh = |i: u32| cp.sh(i);
    let addr = ((sh(CS_PGM_LO) as u64) | ((sh(CS_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8;
    let rsrc2 = sh(CS_RSRC2);
    // (A tessellated draw's hull pass, a merged stage: USER_DATA_ADDR_HS after the 32 user
    // words, `rdna::analysis::USER_ADDR`.)
    let hs_pass = rdna::translate::tess::Tess::unpack(tess_pass()).is_some_and(|t| t.mode == rdna::translate::tess::MODE_HS);
    // (Its user words from the hull stage's own 32 registers when its parameters are appended
    // (`Tess::appended`): the compute registers hold 16.)
    let hs_full = hs_pass && rdna::translate::tess::Tess::unpack(tess_pass()).is_some_and(|t| t.appended);
    let user: [u32; 34] = std::array::from_fn(|i| match i {
        0..32 if hs_full => sh(HS_USER_DATA + i as u32),
        0..16 => sh(CS_USER_DATA + i as u32),
        32 | 33 if hs_pass => sh(USER_DATA_ADDR_HS + i as u32 - 32),
        _ => 0,
    });
    let local = [sh(CS_NUM_THREAD) & 0xFFFF, sh(CS_NUM_THREAD + 1) & 0xFFFF, sh(CS_NUM_THREAD + 2) & 0xFFFF];
    prep_lap(0);
    let (insts, code_hash) = program_local(addr)?;
    // A tessellated draw's hull pass: the merged LS-HS program, the HS back half (HS_PGM_LO/HI)
    // linked after the LS front half.
    let (insts, code_hash, back) = if rdna::translate::tess::Tess::unpack(tess_pass()).is_some_and(|t| t.mode == rdna::translate::tess::MODE_HS) {
        let hs = ((sh(HS_PGM_LO) as u64) | ((sh(HS_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8;
        link_fused(Some(hs).filter(|&b| b != 0 && b != addr), addr, insts, code_hash)
    } else {
        (insts, code_hash, 0)
    };
    prep_lap(1);
    let mut spec = cs_spec(addr, rsrc2, local, wave64, code_hash, holes_now(addr, code_hash));
    spec.fused_back = back;
    tess_spec(&mut spec);
    prep_lap(2);
    let r = prepare(addr, insts, code_hash, &user, &mut spec, 0);
    spec_vecs_back(spec);
    r
}

/// `DS_R2_CHECK=1` (diagnosis): R2's templates checked at every hit against
/// the spec built anew (`r2_check_spec`; mismatches logged, the first 40,
/// and counted in `R2_CHECKS`).
pub fn r2_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_R2_CHECK").ok().as_deref() == Some("1"))
}

/// `DS_R2_ARMED_CENSUS=1` (diagnosis): the ranges stage preparations read,
/// by whether front end 2 and the host have their pages armed now (a CPU
/// write faults first): [vertex, pixel, compute] x [descriptors, scalar
/// loads] x [ranges, of them armed, bytes, of them armed].
pub fn armed_census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_R2_ARMED_CENSUS").ok().as_deref() == Some("1"))
}

pub static ARMED_CENSUS: [[[std::sync::atomic::AtomicU64; 4]; 2]; 3] = [const { [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; 2] }; 3];

/// Counts a preparation's reads (`ARMED_CENSUS`): the first `res` were the
/// resources' descriptors, the rest its scalar loads.
fn armed_census(stage: Stage, reads: &[(u64, u64)], res: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let st = match stage {
        Stage::Vertex => 0,
        Stage::Fragment => 1,
        Stage::Compute => 2,
    };
    for (k, &(a, n)) in reads.iter().enumerate() {
        let c = &ARMED_CENSUS[st][if k < res { 0 } else { 1 }];
        let armed = super::fe2::range_armed(a, n);
        c[0].fetch_add(1, Relaxed);
        c[2].fetch_add(n, Relaxed);
        if armed {
            c[1].fetch_add(1, Relaxed);
            c[3].fetch_add(n, Relaxed);
        }
    }
}

/// [template hits checked, mismatches] (`DS_R2_CHECK=1`).
pub static R2_CHECKS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Compares a template's spec (`got`, its pixel inputs filled, no
/// resources) with the one built anew (`fresh`), whose vectors go back to
/// the pool.
fn r2_check_spec(kind: &str, addr: u64, got: &Spec, fresh: Spec) {
    use std::sync::atomic::Ordering;
    R2_CHECKS[0].fetch_add(1, Ordering::Relaxed);
    let mut a = got.clone();
    a.resources.clear();
    let same = a == fresh;
    if !same {
        let n = R2_CHECKS[1].fetch_add(1, Ordering::Relaxed);
        if n < 40 {
            crate::info!("r2 check: {kind} {addr:#x}: the template's spec differs from the spec built now: template {a:?}; now {fresh:?}");
        }
    }
    spec_vecs_back(fresh);
}

/// R2 (`tune r2`): a compute stage's program and specialization template
/// (`cs_spec` without resources), kept per thread by what they derive from:
/// the program's address and registers, the shader registrations, the
/// switches' generation, the batchable programs' generation and the LOD
/// measuring flag (probes, forced batching and GPU-resolved chains take the
/// full path). The spec is then cloned instead of built (~25 switch reads,
/// two 64-entry batchable scans and four program-list scans a stage).
struct CsTmpl {
    id: u64,
    /// The specialization's content key for the lean lane (`tmpl_key`).
    tkey: u64,
    addr: u64,
    rsrc2: u32,
    local: [u32; 3],
    wave64: bool,
    lod_measure: bool,
    tune_gen: u64,
    /// The hole bits its specialization was made with and the notes count they hold at
    /// (`holes_seen`, `holes_hold`).
    holes: (u64, std::cell::Cell<u64>),
    batch_gen: u64,
    regs: u64,
    insts: Option<Arc<Local<Vec<rdna::Inst>>>>,
    code_hash: u64,
    spec: Option<Box<Spec>>,
    /// `tmpl_tick` at its last use (`tmpl_way`).
    used: std::cell::Cell<u32>,
}

const CS_TMPL_SLOTS: usize = 2048;

thread_local! {
    static CS_TMPLS: std::cell::RefCell<Vec<CsTmpl>> = std::cell::RefCell::new(Vec::new());
}

/// Entries per set of the stage template tables (`CsTmpl`, `PsTmpl`, `NggTmpl`): a program's
/// set by its address, the least recently used entry replaced. (Direct-mapped tables of 256-512
/// slots missed ~1,260 times a flip at Castlewall turning against ~1,700 programs, 84% of the
/// stage preparations left to the full path at ~4.4 us each: FINDINGS.md 2026-11-16 afternoon.)
const TMPL_WAYS: usize = 4;

thread_local! {
    /// This thread's template use counter (`tmpl_way`).
    static TMPL_TICK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The next use tick of this thread's templates.
fn tmpl_tick() -> u32 {
    TMPL_TICK.with(|c| {
        let v = c.get().wrapping_add(1);
        c.set(v);
        v
    })
}

/// The entry of set `set` holding program `addr`, else the one to replace (an empty one or the
/// least recently used), in a table of `len` entries (`at(i)`: entry i's program and last use);
/// an empty table's first entry of the set (filled when the table is made).
fn tmpl_way(len: usize, at: impl Fn(usize) -> (u64, u32), addr: u64, set: usize) -> usize {
    let base = set * TMPL_WAYS;
    if base + TMPL_WAYS > len {
        return base;
    }
    let now = TMPL_TICK.with(|c| c.get());
    let (mut victim, mut age) = (base, 0u32);
    for i in base..base + TMPL_WAYS {
        let (a, used) = at(i);
        if a == addr {
            return i;
        }
        let ag = if a == 0 { u32::MAX } else { now.wrapping_sub(used) };
        if ag >= age {
            (victim, age) = (i, ag);
        }
    }
    victim
}

/// Bumped when a program is marked batchable (`mark_now`): R2's compute
/// templates made before are made again (`CsTmpl`).
static BATCH_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn prepare_compute_r2<R: RegRead + ?Sized>(cp: &R, wave64: bool) -> Result<Prepared, String> {
    use std::sync::atomic::Ordering;
    prep_warm(|| prepare_compute(cp, wave64));
    prep_lap_begin(if prep_laps_on() && PREP_INDIRECT.with(|c| c.get()) { 3 } else { 2 });
    let sh = |i: u32| cp.sh(i);
    let addr = ((sh(CS_PGM_LO) as u64) | ((sh(CS_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8;
    let rsrc2 = sh(CS_RSRC2);
    let user: [u32; 16] = std::array::from_fn(|i| sh(CS_USER_DATA + i as u32));
    let local = [sh(CS_NUM_THREAD) & 0xFFFF, sh(CS_NUM_THREAD + 1) & 0xFFFF, sh(CS_NUM_THREAD + 2) & 0xFFFF];
    prep_lap(0);
    let lod_measure = LOD_MEASURE.with(|c| c.get());
    let tune_gen = super::tune::generation();
    let batch_gen = BATCH_GEN.load(Ordering::Acquire);
    let regs = crate::hle::libs::agc::shader_registrations();
    let set = ((addr >> 8) ^ (addr >> 19)) as usize & (CS_TMPL_SLOTS / TMPL_WAYS - 1);
    let slot = CS_TMPLS.with(|t| {
        let t = t.borrow();
        tmpl_way(t.len(), |i| (t[i].addr, t[i].used.get()), addr, set)
    });
    // The lean lane first, from the template without cloning its specialization.
    if lean_now() {
        let t = CS_TMPLS.with(|t| {
            let t = t.borrow();
            let e = t.get(slot)?;
            let s = e.spec.as_ref()?;
            (e.addr == addr && e.rsrc2 == rsrc2 && e.local == local && e.wave64 == wave64 && e.lod_measure == lod_measure && e.tune_gen == tune_gen && holes_hold(&e.holes, addr, e.code_hash) && e.batch_gen == batch_gen && e.regs == regs && e.tkey != 0).then(|| {
                e.used.set(tmpl_tick());
                (e.insts.clone(), e.code_hash, e.tkey, s.user_sgprs, s.user_base)
            })
        });
        if let Some((Some(insts), code_hash, tkey, us, ub)) = t {
            if let Some(r) = lean::prepare(addr, &insts, code_hash, &user, Stage::Compute, us, ub, tkey) {
                prep_lap_end();
                return r;
            }
        }
    }
    let hit = CS_TMPLS.with(|t| {
        let t = t.borrow();
        let Some(e) = t.get(slot) else {
            tmpl_census(2, 1);
            return None;
        };
        tmpl_census(2, if e.spec.is_none() { 1 } else if e.addr != addr { 2 } else if e.regs != regs { 3 } else if e.rsrc2 == rsrc2 && e.local == local && e.wave64 == wave64 && e.lod_measure == lod_measure && e.tune_gen == tune_gen && holes_hold(&e.holes, addr, e.code_hash) && e.batch_gen == batch_gen { 0 } else { 4 });
        if e.addr == addr && e.rsrc2 == rsrc2 && e.local == local && e.wave64 == wave64 && e.lod_measure == lod_measure && e.tune_gen == tune_gen && holes_hold(&e.holes, addr, e.code_hash) && e.batch_gen == batch_gen && e.regs == regs {
            e.used.set(tmpl_tick());
            Some((e.insts.clone()?, e.code_hash, (**e.spec.as_ref()?).clone(), (e.id, e.tkey)))
        } else {
            None
        }
    });
    let (insts, code_hash, mut spec, (id, tkey)) = match hit {
        Some((insts, code_hash, mut spec, id)) => {
            prep_lap(1);
            if r2_check() {
                r2_check_spec("cs", addr, &spec, cs_spec(addr, rsrc2, local, wave64, code_hash, holes_now(addr, code_hash)));
            }
            let (ps_inputs, resources) = spec_vecs();
            spec.ps_inputs = ps_inputs;
            spec.resources = resources;
            (insts, code_hash, spec, id)
        }
        None => {
            let (insts, code_hash) = program_local(addr)?;
            prep_lap(1);
            let holes = holes_seen(addr, code_hash);
            let spec = cs_spec(addr, rsrc2, local, wave64, code_hash, holes.0);
            let id = next_tmpl_id();
            let tkey = if LOCAL_PROGRAMS.with(|c| c.borrow().contains_key(&addr)) { tmpl_key(&spec) } else { 0 };
            // (The template: the switches, batchable programs and shader
            // registrations as they were before the spec read them. Only for
            // a program from a shader object, which `program_local` keeps
            // until another registration: others are checked by hashing
            // their code at every preparation.)
            let registered = LOCAL_PROGRAMS.with(|c| c.borrow().contains_key(&addr));
            CS_TMPLS.with(|t| {
                if !registered {
                    return;
                }
                let mut t = t.borrow_mut();
                if t.is_empty() {
                    t.resize_with(CS_TMPL_SLOTS, || CsTmpl { id: 0, tkey: 0, addr: 0, rsrc2: 0, local: [0; 3], wave64: false, lod_measure: false, tune_gen: 0, holes: (0, std::cell::Cell::new(u64::MAX)), batch_gen: 0, regs: 0, insts: None, code_hash: 0, spec: None, used: std::cell::Cell::new(0) });
                }
                let mut tmpl = spec.clone();
                tmpl.ps_inputs = Vec::new();
                tmpl.resources = Vec::new();
                t[slot] = CsTmpl { id, tkey, addr, rsrc2, local, wave64, lod_measure, tune_gen, holes, batch_gen, regs, insts: Some(insts.clone()), code_hash, spec: Some(Box::new(tmpl)), used: std::cell::Cell::new(tmpl_tick()) };
            });
            (insts, code_hash, spec, (id, tkey))
        }
    };
    prep_lap(2);
    let r = prepare_stage(addr, insts, code_hash, &user, &mut spec, id, tkey);
    spec_vecs_back(spec);
    r
}

/// Whether a compute program with registers `rsrc2` holds its LDS in device memory
/// (`Spec::lds_device`): what it asks for (LDS_SIZE, 512-byte units), plus a margin for the
/// translation's own workgroup memory, is over the device's limit (Apple GPUs: 32 KiB; the
/// console: 64 KiB).
pub(crate) fn lds_in_device_memory(rsrc2: u32) -> bool {
    let bytes = ((rsrc2 >> 15) & 0x1FF) as u64 * 512;
    bytes > 0 && bytes + 1024 > super::hal::caps().max_workgroup_bytes
}

#[cfg(test)]
#[test]
fn a_spec_difference_is_named_by_its_field() {
    let a = cs_spec(0x1000, 0, [64, 1, 1], false, 1, 0);
    let mut b = a.clone();
    assert_eq!(super::exec::spec_diff(&a, &b), "specs equal");
    // (One of the fields the old list left out: it read "code_base only".)
    b.gpu_loads ^= 4;
    b.code_base = 0x2000;
    let d = super::exec::spec_diff(&a, &b);
    assert!(d.contains("gpu_loads") && d.contains("code_base 4096 -> 8192"), "{d}");
}

/// `DS_WATCHDOG_REGS=<cs hex>[,...]` (diagnosis): the loop watchdog's record of these compute
/// programs keeps the stopped invocation's registers (`tr_set::WATCHDOG_REGS`).
fn watchdog_regs(addr: u64) -> u32 {
    static L: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let list = L.get_or_init(|| {
        let v = std::env::var("DS_WATCHDOG_REGS").unwrap_or_default();
        v.split([',', ';']).filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect()
    });
    if list.contains(&addr) { rdna::translate::tr_set::WATCHDOG_REGS } else { 0 }
}

/// The specialization of compute program `addr` (code hash `code_hash`)
/// for its registers, before its resources (`prepare` adds them).
fn cs_spec(addr: u64, rsrc2: u32, local: [u32; 3], wave64: bool, code_hash: u64, holes: u64) -> Spec {
    let user_sgprs = ((rsrc2 >> 1) & 0x1F).min(16) as u16;
    let (ps_inputs, resources) = spec_vecs();
    let batched = cs_batch_enabled(super::tune::batch_cs() && batchable(addr), code_hash, unbatch_tess_morph_interior());
    let mut spec = Spec {
        stage: Stage::Compute,
        user_sgprs,
        user_base: 0,
        code_base: addr,
        wave64,
        ps_input_addr: 0,
        ps_inputs,
        barycentric: false,
        bary_gs: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: local,
        cs_rsrc2: rsrc2,
        resources,
        binding_base: 0,
        probe: probe_for(addr),
        dump: dump_for(addr),
        force_dispatcher: super::tune::block_chain() == 0,
        dispatcher_for_loops: super::tune::block_chain() == 2,
        dom_nest: super::tune::block_chain() == 3,
        reg_vars: super::tune::reg_vars(),
        lane_guards: true,
        mip_views: super::tune::mip_views(),
        lod_stats: matches!(super::tune::lod_stats(), 3 | 4),
        lod_lean: super::tune::lod_stats() == 4,
        learn: translate::Learn::No,
        early_tests: false,
        early_ok: false,
        depth_side: Default::default(),
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        tr_set: tr_set_in_force() | watchdog_regs(addr),
        sg_waves: false,
        sg_appends: false,
        known_active: true,
        hw_bounds: super::tune::hw_bounds_on(),
        bvh_miss: false,
        bvh_hw: false,
        base_instance_sgpr: None,
        sgpr_pc: super::tune::sgpr_pc().then_some(translate::sgpr_pc_offset(Stage::Compute)),
        addresses: batched,
        batched,
        write_marks: marks_wanted(),
        marks_untouched: !super::tune::mark_touch(),
        touch_test: touch_test_wanted(),
        mark_twice: marks_wanted() && super::tune::tr_ballast() & 1 != 0,
        touch_twice: marks_wanted() && super::tune::tr_ballast() & 4 != 0,
        part_twice: marks_wanted() && super::tune::tr_ballast() & 8 != 0,
        dep_loads: super::tune::tr_ballast() & 2 != 0,
        marks_part: marks_part_wanted(),
        marks_held: marks_held_wanted(),
        marks_lean: marks_lean_wanted(),
        sgpr_ubo: super::tune::sgpr_ubo(),
        gpu_loads: 0,
        gpu_res: 0,
        pt_linear: false,
        lds_device: false,
        pops_interlock: false,
        ms_real: super::images::ms_real(),
        wave_sg64: false,
        pair_waves: false,
        partial: false,
        outlier: None,
        pos_xform: 0,
        ngg_mesh: false,
        fused_back: 0,
        tess: 0,
    };
    spec.lds_device = lds_in_device_memory(rsrc2);
    apply_modes(&mut spec, code_hash);
    if thread_sized(addr) {
        make_partial(&mut spec);
    }
    if lockstep_hashes_log() {
        static SEEN: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
        if SEEN.lock().get_or_insert_with(Default::default).insert((code_hash, addr)) {
            crate::info!("lockstep hashes: program {code_hash:016x} at {addr:#x}");
        }
    }
    // LOD statistics in rotation (`tune lod_cs` >= 2): a dispatch measures
    // only when prepared within `with_lod_stats` (`lodstats::rotate`);
    // batched dispatches keep them (their textures are not all known to the
    // CPU).
    if spec.lod_stats && !spec.batched && cs_lod_rotation() && !LOD_MEASURE.with(|c| c.get()) {
        spec.lod_stats = false;
        spec.lod_lean = false;
    }
    // GPU-resolved per-item chains (`gpures`, `tune gpu_chains`; batched
    // programs, whose translations use device addresses).
    if spec.batched && matches!(super::tune::gpu_chains(), 1 | 2) && super::pagetable::address() != 0 && !NO_GPU_CHAINS.with(|c| c.get()) {
        if let Some(d) = super::gpures::decided(addr) {
            spec.gpu_loads = d.gpu_loads;
            spec.gpu_res = d.gpu_res;
            // Front end 2: its buffers and scalar loads from the mirror at guest offsets.
            spec.pt_linear = super::fe2::on();
        }
    }
    // Buffers that go on past a hole in the guest's mappings (`holes`, `holes_seen`): read through
    // the page table, not front end 2's mirror, which doesn't span them (R2: through it they'd read 0).
    if holes != 0 {
        spec.gpu_res |= holes;
        spec.pt_linear = false;
        super::holes::HOLES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    spec
}

/// Compute programs translated per lane (`Spec::per_lane`), by FNV-1a of
/// their words up to the first s_endpgm, each checked by reading its code:
/// its cross-lane operations only scalarize per-lane work (FINDINGS.md
/// 2026-10-13: their translations then take 128 registers instead of 168
/// and run 35-40% faster); and whether its EXEC branches are decided per
/// subgroup (`Spec::lane_votes`).
const PER_LANE_PROGRAMS: &[(u64, &str, bool)] = &[
    // Tiled lighting passes (~40k workgroups of one wave64): per-cluster
    // light masks OR-reduced across the wave (DPP, v_permlanex16,
    // v_readlane of lanes 31 and 63) and walked with s_ff1; light data read
    // with scalar loads, per-lane tests inside.
    (0xb65e_e39a_31c6_fa92, "tiled pass cs 0x10088ab600", false),
    (0xbf04_60d4_7979_f8d3, "tiled pass cs 0x10088b8200", false),
    // The froxel fog (the same light-mask walks, two waterfall loops, LDS
    // slots per lane): per lane in half the time. Its light-mask unions
    // enable all lanes and read the ones EXEC had masked off as zero; with
    // EXEC branches decided per invocation such lanes had left the region
    // and the reads found no value: a haze band along the right screen edge
    // (the volume is 214 froxels wide in 27 groups of 8; lanes past it read
    // no depth). Its EXEC branches are decided per 32-lane subgroup
    // (`Spec::lane_votes`; the tiled passes' would cost them ~20%).
    (0xcb83_739f_ea04_1817, "froxel fog cs 0x100892b200", true),
    // Two more passes of the tiled kind in the deferred lighting batch (cs
    // 0x1008a08e00, 0x1008a0f200 at InsideL Village and the swamp, lockstep
    // until 2026-11-12 night): two cluster masks each OR-reduced across the
    // wave (DPP rows, v_permlanex16, v_readlane of lanes 31 and 63) and
    // walked with s_ff1, no LDS; their two first-lane reads take uniform
    // values (an SGPR's reciprocal, a load at a fixed index). Per lane: the
    // swamp x1.011, GPU busy 12.7 -> 11.7 ms a frame (FINDINGS.md).
    (0x61c6_38df_4c69_edb5, "tiled pass cs 0x1008a08e00", false),
    (0xa91a_ab21_188b_3a2a, "tiled pass cs 0x1008a0f200", false),
    // The tiled passes of the deferred lighting batch at the Outpost Passage
    // (cs 0x70088e0900 and 0x70088eec00 from runtimelight; ~6 ms a frame each
    // on Metal, 2026-12-08): the same per-cluster light masks, OR-reduced
    // (row DPP, v_permlanex16, v_readlane of lanes 31 and 63, masked-off
    // lanes zeroed by v_cndmask on the saved EXEC) and walked with s_ff1;
    // their v_writelane / v_readlane pairs are SGPR spills (constant lanes,
    // `lane_slots`), and 0x70088eec00's LDS is per-lane slots
    // (ds_write/read_addtid).
    (0xc079_054f_73db_58b5, "tiled pass cs 0x70088e0900", false),
    (0x8925_dcd0_d51f_cd2d, "tiled pass cs 0x70088eec00", false),
];


/// Compute programs translated without lockstep mode (`Spec::lockstep_off`),
/// by FNV-1a of their words up to the first s_endpgm (as PER_LANE_PROGRAMS),
/// each checked by reading its code (its divergent cross-lane reads are
/// waterfall loops and OR-reduced light masks, its DPP within quads and
/// rows, no LDS) and by shots of one view against lockstep (FINDINGS.md
/// 2026-11-03 early morning).
const NO_LOCKSTEP_PROGRAMS: &[(u64, &str)] = &[
    // The GI probe update (from giupda; one 8x8 workgroup per probe tile):
    // screen-space differences by DPP (quad_perm, row_ror), a waterfall
    // loop of v_readfirstlane, the light-mask walk of the tiled passes.
    // 881 -> 408-448 us a frame at 1-1's vista, on a compute queue beside
    // the graphics work: frames level on the RTX 4090 (in-run A/B).
    (0x7761_ec89_6045_ec47, "GI probe update cs 0x1008a05b00"),
];

/// Compute programs translated as subgroup waves (`Spec::sg_waves`), by
/// FNV-1a of their words up to the first s_endpgm (as PER_LANE_PROGRAMS),
/// each checked by reading its code: a wave of 32 lanes gives what one of
/// 64 gives (its lane-0 elections, appends and reductions per wave, no lane
/// index as data, no LDS), and by the interpreter check (`emucheck`).
const SG_WAVE_PROGRAMS: &[(u64, &str)] = &[
    // The GI sweep (giubertree_sweep; one wave64 per group, 64 entries):
    // per-entry tests and loads, two OR reductions and an add reduction
    // (DPP rows, v_permlanex16 and v_readlane of lanes 31 and 63), an
    // append (a ballot tested by halves, v_bcnt, lane 0 elected by its
    // compare's bit 0 and its result read from lane 0, v_mbcnt ranks), lane
    // 0's atomic subtract of the overflow's sum. Its arrival spikes about
    // halve (wave-mask mode ~6.3 ms an arrival; FINDINGS.md 2026-11-04
    // morning, later).
    (0xb406_602d_7ad8_fe58, "GI sweep cs 0x10089f3f00"),
    // The GI reinsert (one wave64 per group of 64 entries): per-entry tests
    // and loads, two appends of that form (halves tested by scalar
    // compares, lane 0's atomic add or subtract of the count, its result
    // read from lane 0, v_mbcnt ranks), per-lane atomic ands.
    (0x7f89_1d6a_4856_4598, "GI reinsert cs 0x10089f4d00"),
];

/// The programs that test rays against a tree (`image_bvh*_intersect_ray`), by code hash.
static TRACING: Mutex<Option<HashMap<u64, bool>>> = Mutex::new(None);

thread_local! {
    /// `TRACING` as this thread has seen it: every full preparation asks.
    static LOCAL_TRACING: std::cell::RefCell<super::fx::Map<u64, bool>> = std::cell::RefCell::new(super::fx::Map::default());
}

/// Whether a program tests rays against a tree; noted for `apply_modes`.
pub(crate) fn traces(code_hash: u64, insts: &[rdna::Inst]) -> bool {
    LOCAL_TRACING.with(|c| {
        *c.borrow_mut().entry(code_hash).or_insert_with(|| {
            *TRACING.lock().get_or_insert_with(HashMap::default).entry(code_hash).or_insert_with(|| insts.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh"))))
        })
    })
}

/// Whether a program is known to test rays (`traces` was asked before, on any thread).
fn known_to_trace(code_hash: u64) -> bool {
    LOCAL_TRACING.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(&t) = c.get(&code_hash) {
            return t;
        }
        let t = TRACING.lock().as_ref().and_then(|m| m.get(&code_hash).copied());
        if let Some(t) = t {
            c.insert(code_hash, t);
        }
        t == Some(true)
    })
}

/// Whether ray tests run as the device's instruction (`Spec::bvh_hw`): the device offers it
/// (`Translation::bvh_intersect_ray`; `DS_RT_HW=0` keeps the arithmetic).
pub(crate) fn bvh_hw() -> bool {
    crate::gpu::hal::translation().bvh_intersect_ray && super::tune::rt_hw()
}

/// A compute program's translation modes as this device takes them (`plain_modes`): per lane
/// (with its lane votes), without lockstep, as subgroup waves, with per-subgroup appends. Also for
/// the specs earlier sessions kept (`precompile::exact_work`): a preparation on a device whose modes
/// changed then makes the variants its dispatches look up (the review of 2026-11-23 night).
pub(crate) fn apply_modes(spec: &mut rdna::translate::Spec, code_hash: u64) {
    spec.tr_set = table_policy_set(spec.tr_set, table_dim_keys());
    spec.per_lane = false;
    spec.lane_votes = false;
    if super::tune::per_lane() != 0 && per_lane_program(code_hash) && !plain_modes() {
        let votes = lane_votes_program(code_hash);
        spec.per_lane = super::tune::per_lane() == 1 || !votes;
        spec.lane_votes = spec.per_lane && votes;
    }
    spec.lockstep_off = no_lockstep_program(code_hash) && !plain_modes();
    if lockstep_free().is_some_and(|f| f.contains(&code_hash)) {
        // (Diagnosis: the listed programs without lockstep.)
        spec.lockstep_off = true;
    }
    spec.sg_waves = sg_wave_program(code_hash) && !plain_modes();
    spec.sg_appends = append_program(code_hash) && !plain_modes();
    // Where the device's subgroups can be a program's waves, programs that would need lockstep
    // run each wave as one (the translator decides per program).
    // (A primitive shader made a mesh stage is a compute translation: the same, for its wrapped lane
    // reads alone, review C34; `rdna::translate::translate`.)
    spec.wave_sg64 = (spec.stage == rdna::translate::Stage::Compute || spec.ngg_mesh) && crate::gpu::hal::translation().wave64_compute;
    // Without them, where the device's compute subgroups are exactly 32: a wave64 needing whole
    // masks as a pair of them (the translator decides per program, `Spec::pair_waves`).
    // Asked for on Metal by default, on Vulkan only with `DS_PAIR_WAVES=1` where they would run
    // (`pair_waves_here`); the choice is the spec's own, so stored translations made under the
    // other one aren't read.
    let t = crate::gpu::hal::translation();
    let exact32 = spec.stage == rdna::translate::Stage::Compute && !spec.wave64 && t.compute_subgroups32;
    spec.tr_set = (spec.tr_set & !rdna::translate::tr_set::EXACT_WAVE32)
        | if exact32 { rdna::translate::tr_set::EXACT_WAVE32 } else { 0 };
    spec.pair_waves = spec.stage == rdna::translate::Stage::Compute && !spec.ngg_mesh && pair_waves_here(t.compute_subgroups32, t.wave64_compute);
    spec.pops_interlock = spec.stage == rdna::translate::Stage::Fragment && crate::gpu::hal::translation().pixel_interlock;
    ray_modes(spec, known_to_trace(code_hash));
}

/// `Spec::pair_waves` for a mesh stage whose program needs its waves whole.
pub(crate) fn mesh_pair_waves() -> bool {
    let t = crate::gpu::hal::translation();
    pair_waves_here(t.compute_subgroups32, t.wave64_compute)
}

/// `Spec::pair_waves` on a device whose compute subgroups can be exactly 32 lanes
/// (`hal::Translation::compute_subgroups32`; our AMD cards too), as `pair_waves_wanted` decides.
/// Off on Vulkan by default even where compute has 64-lane subgroups (`wave64_compute`), where the
/// translator never pairs (`rdna::translate::real_waves_refusal`): the bit is in the spec's hash,
/// and builds before pair waves never set it, so their stored translations keep their keys (R3).
/// Said once where a Vulkan device would pair and goes without.
fn pair_waves_here(subgroups32: bool, wave64_compute: bool) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    subgroups32
        && *ON.get_or_init(|| {
            let on = pair_waves_wanted(cfg!(gpu_metal), std::env::var("DS_PAIR_WAVES").ok().as_deref());
            if !on && !cfg!(gpu_metal) && !wave64_compute {
                crate::info!("shaders: compute subgroups are 32 lanes and none of 64: pair waves would serve wave64 programs that need whole masks, off on Vulkan until shown on such a card (DS_PAIR_WAVES=1 asks for them)");
            }
            on
        })
}

/// Pair waves (`rdna::translate::Spec::pair_waves`) by backend and `DS_PAIR_WAVES`: on Metal unless
/// `=0`; on Vulkan only with `=1`. (Vulkan's 32-lane-only cards, NVIDIA's and Intel's, are not ones
/// we run: there wave64 programs keep today's per-lane masks until the path is shown on one.)
fn pair_waves_wanted(metal: bool, switch: Option<&str>) -> bool {
    match switch {
        Some("0") => false,
        Some("1") => true,
        _ => metal,
    }
}

#[cfg(test)]
mod pair_waves_tests {
    /// Pair waves: off on Vulkan unless asked for, on on Metal unless refused, never on a device
    /// without 32-lane compute subgroups.
    #[test]
    fn pair_waves_are_asked_for_on_metal_and_only_by_the_switch_on_vulkan() {
        use super::pair_waves_wanted as w;
        assert!(!w(false, None) && !w(false, Some("")) && !w(false, Some("0")) && w(false, Some("1")));
        assert!(w(true, None) && w(true, Some("")) && !w(true, Some("0")) && w(true, Some("1")));
        // (No 32-lane compute subgroups: never, whatever the switch.)
        assert!(!super::pair_waves_here(false, false) && !super::pair_waves_here(false, true));
    }
}

/// Whether every compute program runs in the mode the translator picks from its code alone, the
/// portable one: none translated per lane, without lockstep, as subgroup waves or with
/// per-subgroup appends (the lists above and `append_program`). Those modes rely on how a subgroup
/// treats lanes that are off (reads of them, votes) and on its lanes coming back together, which
/// Vulkan leaves to the driver; they were checked on NVIDIA's RTX 40 series only. On an RTX 5090
/// and an RTX 5080 players saw the tunnel at the game's start drawn black, the deferred lighting
/// and the froxel fog (both in these modes) the likely part (issue #4, 2026-11-23): on a design
/// they were not checked on (`vk::subgroup_modes_checked`: the RTX 50 series, AMD, Intel) the
/// portable mode is the default since then. `DS_PLAIN_MODES=1` / `0` forces it on or off (an
/// A/B: the stored specs are keyed with the modes, so their programs then compile at their first
/// dispatch).
pub(crate) fn plain_modes() -> bool {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let forced = *FORCED.get_or_init(|| match std::env::var("DS_PLAIN_MODES").ok().as_deref() {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    });
    forced.unwrap_or_else(|| !crate::gpu::hal::translation().subgroup_modes_checked)
}

/// Program hashes found in SG_WAVE_PROGRAMS.
static SG_WAVE_HASHES: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

fn sg_wave_program(code_hash: u64) -> bool {
    code_hash != 0 && SG_WAVE_HASHES.iter().any(|h| h.load(std::sync::atomic::Ordering::Relaxed) == code_hash)
}

/// Diagnosis: `DS_LOCKSTEP_FREE=<hex program hash>[,;...]`: the listed compute programs
/// translated without lockstep mode (`Spec::lockstep_off`, part of the translation's key), to find
/// which can do without it. Programs are named by code hash: some load at other addresses in
/// other runs.
fn lockstep_free() -> Option<&'static std::collections::HashSet<u64>> {
    static FREE: std::sync::OnceLock<Option<std::collections::HashSet<u64>>> = std::sync::OnceLock::new();
    FREE.get_or_init(|| {
        let v = std::env::var("DS_LOCKSTEP_FREE").ok()?;
        Some(v.split([',', ';']).filter_map(|h| u64::from_str_radix(h.trim().trim_start_matches("0x"), 16).ok()).collect())
    })
    .as_ref()
}

/// `DS_LOCKSTEP_HASHES=1`: logs each compute program's code hash and address once.
fn lockstep_hashes_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LOCKSTEP_HASHES").is_ok_and(|v| v == "1"))
}

/// Program hashes found in NO_LOCKSTEP_PROGRAMS.
static NO_LOCKSTEP_HASHES: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

fn no_lockstep_program(code_hash: u64) -> bool {
    code_hash != 0 && NO_LOCKSTEP_HASHES.iter().any(|h| h.load(std::sync::atomic::Ordering::Relaxed) == code_hash)
}

/// Program hashes (`hash_words`) found in PER_LANE_PROGRAMS (read without a
/// lock by every compute preparation).
static PER_LANE_HASHES: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

fn per_lane_program(code_hash: u64) -> bool {
    code_hash != 0 && PER_LANE_HASHES.iter().any(|h| h.load(std::sync::atomic::Ordering::Relaxed) == code_hash)
}

/// Program hashes of PER_LANE_PROGRAMS entries with subgroup-decided EXEC
/// branches.
static LANE_VOTE_HASHES: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

fn lane_votes_program(code_hash: u64) -> bool {
    code_hash != 0 && LANE_VOTE_HASHES.iter().any(|h| h.load(std::sync::atomic::Ordering::Relaxed) == code_hash)
}

/// FNV-1a of a program's bytes up to and including its first s_endpgm.
fn program_id(words: &[u32]) -> u64 {
    let n = words.iter().position(|&w| w == 0xBF81_0000).map_or(words.len(), |i| i + 1);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &w in &words[..n] {
        for b in w.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Hashes of programs with a wave-aggregated append (`translate::has_append`,
/// noted at decode): their specs ask for appends done per subgroup
/// (`Spec::sg_appends`; FINDINGS.md 2026-11-03 afternoon), which the
/// translator takes when all of the program's are of that form. Other
/// programs' specs and keys stay as they were.
static APPEND_HASHES: [std::sync::atomic::AtomicU64; 64] = [const { std::sync::atomic::AtomicU64::new(0) }; 64];

fn append_program(code_hash: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    code_hash != 0 && sg_appends_wanted() && APPEND_HASHES.iter().take_while(|h| h.load(Relaxed) != 0).any(|h| h.load(Relaxed) == code_hash)
}

/// `DS_SG_APPENDS=0` (diagnosis, boot; a spec field, so translations are
/// keyed apart): wave-aggregated appends translated in wave-mask mode as
/// before 2026-11-03 (the mirror audit's lasting pages by store path).
fn sg_appends_wanted() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| std::env::var("DS_SG_APPENDS").ok().as_deref() == Some("0"))
}

fn note_append(addr: u64, insts: &[rdna::Inst], hash: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if hash == 0 || append_program(hash) || !rdna::translate::has_append(insts) {
        return;
    }
    for slot in &APPEND_HASHES {
        match slot.compare_exchange(0, hash, Relaxed, Relaxed) {
            Ok(_) => {
                crate::info!("shader {addr:#x}: a wave-aggregated append (done per subgroup where the translator can)");
                return;
            }
            Err(h) if h == hash => return,
            Err(_) => {}
        }
    }
}

/// A program known by its code alone (the preparation's shader files, the learned store's kept
/// code): noted in the program lists as the title's own loads note theirs (`program_checked`),
/// so the specs made for it (per lane, subgroup waves, without lockstep, appends) are the ones
/// its dispatches key. Until 2026-11-15 night the preparation's guesses for those programs (the
/// fog scatter per lane, the GI reinsert as subgroup waves: the largest, 1-5 s compiles) never
/// matched a dispatch.
pub(crate) fn note_program(code: &[u32], insts: &[rdna::Inst], hash: u64) {
    traces(hash, insts);
    note_per_lane(0, code, hash);
    note_append(0, insts, hash);
}

/// Notes a decoded program found in PER_LANE_PROGRAMS, NO_LOCKSTEP_PROGRAMS
/// or SG_WAVE_PROGRAMS (by its hash).
fn note_per_lane(addr: u64, words: &[u32], hash: u64) {
    let id = program_id(words);
    if let Some(&(_, what)) = SG_WAVE_PROGRAMS.iter().find(|p| p.0 == id) {
        if !sg_wave_program(hash) {
            for slot in &SG_WAVE_HASHES {
                if slot.compare_exchange(0, hash, std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed).is_ok() {
                    crate::info!("shader {addr:#x}: translated as subgroup waves ({what})");
                    break;
                }
            }
        }
    }
    if let Some(&(_, what)) = NO_LOCKSTEP_PROGRAMS.iter().find(|p| p.0 == id) {
        if !no_lockstep_program(hash) {
            for slot in &NO_LOCKSTEP_HASHES {
                if slot.compare_exchange(0, hash, std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed).is_ok() {
                    crate::info!("shader {addr:#x}: translated without lockstep ({what})");
                    break;
                }
            }
        }
    }
    let Some(&(_, what, votes)) = PER_LANE_PROGRAMS.iter().find(|p| p.0 == id) else { return };
    if per_lane_program(hash) {
        return;
    }
    // (The vote list first: a preparation that finds the program per lane
    // finds its votes too.)
    if votes {
        for slot in &LANE_VOTE_HASHES {
            if slot.compare_exchange(0, hash, std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed).is_ok() {
                break;
            }
        }
    }
    for slot in &PER_LANE_HASHES {
        if slot.compare_exchange(0, hash, std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed).is_ok() {
            crate::info!("shader {addr:#x}: translated per lane ({what}{})", if votes { "; EXEC branches per subgroup" } else { "" });
            return;
        }
    }
}

/// User-data dword count of a graphics stage: RSRC2 USER_SGPR[5:1] and USER_SGPR_MSB[27].
fn user_count(rsrc2: u32) -> u16 {
    (((rsrc2 >> 1) & 0x1F) | (((rsrc2 >> 27) & 1) << 5)).min(32) as u16
}

/// Pixel-shader registers (SH dword indices) and context registers (byte addresses).
const PS_PGM_LO: u32 = 0x08;
const PS_RSRC2: u32 = 0x0B;
const PS_USER_DATA: u32 = 0x0C;
const SPI_PS_INPUT_CNTL_0: u32 = 0x28644;
const SPI_PS_INPUT_ADDR: u32 = 0x286D0;
/// SPI_BARYC_CNTL: FRONT_FACE_ALL_BITS (bit 24) changes what the front-face input reads
/// (`translate::PS_FRONT_FACE_ALL_BITS`). (0x286E0; 0x2878C is CB_BLEND3_CONTROL.)
const SPI_BARYC_CNTL: u32 = 0x286E0;
const SPI_PS_IN_CONTROL: u32 = 0x286D8;
/// DB_SHADER_CONTROL (bit 12 DEPTH_BEFORE_SHADER: `Spec::early_tests`;
/// bits 0-2 depth and stencil exports, 6 KILL_ENABLE, 7-8 coverage
/// exports: `Spec::early_ok`; bits 13-14: `Spec::depth_side`).
const DB_SHADER_CONTROL: u32 = 0x2880C;
/// Depth and stencil state (`Spec::early_ok`): DB_DEPTH_CONTROL (bit 0
/// stencil test, 1 depth test, 2 depth writes), DB_STENCIL_CONTROL (the
/// stencil operations), DB_STENCILREFMASK and its back-face twin (bits
/// 16-23 the write mask), DB_ALPHA_TO_MASK (bit 0 enable).
const DB_DEPTH_CONTROL: u32 = 0x28800;
const DB_STENCIL_CONTROL: u32 = 0x2842C;
const DB_STENCILREFMASK: u32 = 0x28430;
const DB_STENCILREFMASK_BF: u32 = 0x28434;
const DB_ALPHA_TO_MASK: u32 = 0x28B70;
const SPI_SHADER_COL_FORMAT: u32 = 0x28714;
const CB_COLOR0_INFO: u32 = 0x28C70;
const CB_BLEND0_CONTROL: u32 = 0x28780;

/// Dual-source blending translated (`MrtSpec::apply_dual_source`): the hardware's meaning of a
/// blend with a SRC1 factor (MRT1 is target 0's second source). On by default on every backend:
/// a title's haze pass then blends right (its inputs read sane, the scene comes through it);
/// before, it blended with an undefined value and turned whole frames white on Vulkan. Metal's
/// flat grey with it (Madden 27, 2026-12-23) came while the far views had no sunlight
/// (`v_pack_b32_f16`, #18); since that fix the haze reads right there too. `DS_DUAL_SOURCE=0` or
/// `1` sets it either way. Off, such passes are left out (`exec::draw::source1_untranslated`).
pub(super) fn dual_source_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| dual_source_default(std::env::var("DS_DUAL_SOURCE").ok().as_deref()))
}

fn dual_source_default(env: Option<&str>) -> bool {
    env != Some("0")
}

#[cfg(test)]
#[test]
fn dual_source_is_on_by_default() {
    assert!(dual_source_default(None));
    assert!(!dual_source_default(Some("0")));
    assert!(dual_source_default(Some("1")));
}

/// Whether the draw's state lets the depth and stencil tests run before a
/// pixel program that writes no memory (`Spec::early_ok`): it exports no
/// depth, stencil or coverage, and it cannot kill (KILL_ENABLE clear, no
/// alpha to coverage) or the draw writes neither depth nor stencil (the
/// tests as the draw sets them up: `exec::draw`).
fn early_ok(ctx: &dyn Fn(u32) -> u32) -> bool {
    let dsc = ctx(DB_SHADER_CONTROL);
    let dctl = ctx(DB_DEPTH_CONTROL);
    let z_write = dctl & 6 == 6;
    let s_write = dctl & 1 != 0 && (ctx(DB_STENCILREFMASK) | ctx(DB_STENCILREFMASK_BF)) & 0x00FF_0000 != 0 && ctx(DB_STENCIL_CONTROL) & 0xFF_FFFF != 0;
    let exports = dsc & (0x7 | 0x3 << 7) != 0;
    let may_kill = dsc & (1 << 6) != 0 || ctx(DB_ALPHA_TO_MASK) & 1 != 0;
    super::tune::early_auto() && !exports && (!may_kill || !(z_write || s_write))
}

/// What the title promises of the depth a pixel program exports (`Spec::depth_side`:
/// DB_SHADER_CONTROL bit 0 Z_EXPORT_ENABLE, bits 13-14 CONSERVATIVE_Z_EXPORT).
/// `DS_DEPTH_SIDE=0`: nothing, as before it was passed on.
fn depth_side(ctx: &dyn Fn(u32) -> u32) -> translate::DepthSide {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let dsc = ctx(DB_SHADER_CONTROL);
    if dsc & 1 == 0 || !*ON.get_or_init(|| std::env::var("DS_DEPTH_SIDE").ok().as_deref() != Some("0")) {
        return translate::DepthSide::Any;
    }
    translate::DepthSide::of(dsc >> 13 & 3)
}

/// Translations mark the dwords their stores write for front end 2's
/// write-back (and the mirror's); `tune write_marks 0` (timing only):
/// unmarked, so GPU writes never reach guest memory.
fn marks_wanted() -> bool {
    (super::resident::mirror_wanted() || super::fe2::wanted()) && super::tune::write_marks()
}
// (`tune mark_touch 0`, timing only: `Spec::marks_untouched`.)

/// Marks combined over the lanes that write the same map word through NVIDIA's
/// partitioned subgroups (`Spec::marks_part`) where the device has them;
/// `DS_MARKS_PART=0` (diagnosis, boot; a spec field, so translations are
/// keyed apart): the ballot form for every store (the mirror audit's
/// lasting pages by store path).
fn marks_part_wanted() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    marks_wanted() && crate::gpu::hal::translation().subgroup_partitioned && !*OFF.get_or_init(|| std::env::var("DS_MARKS_PART").ok().as_deref() == Some("0"))
}

/// C5: stores into pages front end 4 holds set no marks (`Spec::marks_held`,
/// with C4; `DS_C5=0` off, a spec field, so translations are keyed apart).
fn marks_held_wanted() -> bool {
    marks_wanted() && super::fe2::c5_wanted()
}

/// The translation switches specs are made with (`tune tr_set`, `Spec::tr_set`): what was asked
/// for less the retired bit (`tr_set::RETIRED`, once the fixed addresses), so that no key differs
/// by it. (Scalar reads stand on their own, in a given set too: `rdna::translate::scalar_reads`.)
/// Each new pair is logged once, so a comparison's log says what its two sides were.
fn tr_set_in_force() -> u32 {
    use rdna::translate::tr_set as bit;
    let asked = super::tune::tr_set();
    let set = ray_walk_set(table_policy_set(set_in_force(asked), table_dim_keys()), 0);
    if set == 0 {
        return 0;
    }
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    let pair = (asked as u64) << 32 | set as u64;
    if SAID.swap(pair, std::sync::atomic::Ordering::Relaxed) != pair {
        let floats = if rdna::translate::native_float_session() == 0 {
            "no native float parts in this session"
        } else if set & bit::NATIVE_FLOAT != 0 {
            "all native float parts"
        } else {
            "the default native float parts"
        };
        crate::info!("translation set: tr_set {asked} asked for, {set} in force ({floats}{})", if asked & bit::RETIRED != 0 { "; bit 128 (once the fixed addresses) means nothing now" } else { "" });
    }
    set
}

fn table_policy_set(set: u32, on: bool) -> u32 {
    let bit = rdna::translate::tr_set::TABLE_DIM_KEYS;
    (set & !bit) | if on { bit } else { 0 }
}

/// [`tr_set_in_force`]'s rule: a set without its `GIVEN` bit is none, a given one loses the retired
/// bit and nothing else (scalar reads included).
fn set_in_force(asked: u32) -> u32 {
    use rdna::translate::tr_set as bit;
    if asked & bit::GIVEN == 0 { 0 } else { asked & !bit::RETIRED }
}

/// How a program tests rays, for those that do (`tracing`): as the device's instruction, or in
/// arithmetic with the walk of `tune ray_walk`. Every other program's spec stays without either, so
/// its key and its stored translation do too. (For a day, 2026-12-30, the walk's bits were in
/// every spec, and so every key was new for the sake of GTA VI's 14 programs that test rays.)
pub(crate) fn ray_modes(spec: &mut rdna::translate::Spec, tracing: bool) {
    ray_modes_as(spec, tracing, bvh_hw(), super::tune::ray_walk());
}

fn ray_modes_as(spec: &mut rdna::translate::Spec, tracing: bool, hw: bool, walk: u32) {
    let tests = tracing && !spec.bvh_miss;
    spec.bvh_hw = tests && hw;
    spec.tr_set = ray_walk_set(spec.tr_set, if tests && !hw { walk } else { 0 });
}

/// `set` with the ray walk's two bits as `walk` has them, whatever was asked for in them.
fn ray_walk_set(set: u32, walk: u32) -> u32 {
    use rdna::translate::tr_set as bit;
    let on = |n: u32, b: u32| if walk & n != 0 { b } else { 0 };
    set & !(bit::WALK_PATHS | bit::WHOLE_NODES) | on(1, bit::WALK_PATHS) | on(2, bit::WHOLE_NODES)
}

#[cfg(test)]
mod set_in_force_tests {
    use rdna::translate::tr_set as bit;

    #[test]
    fn the_ray_walk_has_its_own_switch() {
        use super::ray_walk_set as f;
        let both = bit::WALK_PATHS | bit::WHOLE_NODES;
        assert_eq!([0, 1, 2, 3].map(|w| f(0, w)), [0, bit::WALK_PATHS, bit::WHOLE_NODES, both]);
        assert_eq!(f(bit::GIVEN | bit::SEVEN | both, 0), bit::GIVEN | bit::SEVEN, "the rest stays");
    }

    /// No program but those that test rays in arithmetic gets another key by the ray walk.
    #[test]
    fn the_ray_walk_renews_only_programs_that_test_rays_in_arithmetic() {
        use std::hash::{Hash, Hasher};
        let key = |s: &rdna::translate::Spec| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        // (As the command processor makes a dispatch's.)
        let base = super::cs_spec(0x1000, 0, [32, 1, 1], false, 1, 0);
        assert_eq!(base.tr_set & (bit::WALK_PATHS | bit::WHOLE_NODES), 0, "no program known to trace: neither bit");
        let made = |tracing, miss, hw, walk| {
            let mut s = rdna::translate::Spec { bvh_miss: miss, ..base.clone() };
            super::ray_modes_as(&mut s, tracing, hw, walk);
            s
        };
        for walk in 0..4 {
            for hw in [false, true] {
                assert_eq!(key(&made(false, false, hw, walk)), key(&base), "tests no rays");
                assert_eq!(key(&made(true, false, true, walk)), key(&made(true, false, true, 0)), "the device's instruction");
                assert_eq!(key(&made(true, true, hw, walk)), key(&made(true, true, false, 0)), "nothing is hit");
            }
        }
        let keys: std::collections::HashSet<u64> = (0..4).map(|w| key(&made(true, false, false, w))).collect();
        assert_eq!(keys.len(), 4, "in arithmetic: each walk its own");
        let mut s = made(true, false, false, 3);
        super::ray_modes_as(&mut s, false, false, 3);
        assert_eq!(key(&s), key(&base), "a spec made before for one that does: taken out again");
    }

    /// The bit the fixed addresses had is taken out of every given set and nothing else is: the
    /// measured seven keep their scalar reads.
    #[test]
    fn a_given_set_loses_the_retired_bit_alone() {
        use super::set_in_force as f;
        assert_eq!(f(0), 0);
        assert_eq!(f(bit::SEVEN), 0, "no GIVEN bit: none");
        assert_eq!(f(bit::GIVEN | bit::SEVEN), bit::GIVEN | (bit::SEVEN & !bit::RETIRED));
        assert_ne!(f(bit::GIVEN | bit::SCALAR_READS) & bit::SCALAR_READS, 0);
        assert_eq!(f(bit::GIVEN | bit::RETIRED), bit::GIVEN);
    }
}

/// Each lane marks for itself (`Spec::marks_lean`, `tune marks_lean`).
fn marks_lean_wanted() -> bool {
    marks_wanted() && super::tune::marks_lean()
}

/// Front end 2's stores test their pages' touched bits before setting them
/// and touch a page once a store (`Spec::touch_test`; in-run A/B: FINDINGS.md
/// 2026-11-03 morning).
fn touch_test_wanted() -> bool {
    marks_wanted() && super::fe2::wanted()
}

/// `DS_PROFILE_PS_TESTS=1` with `DS_PROFILE_GPU=1` (diagnosis): when each draw's depth tests run
/// (`exec::note_ps_tests`). Its pixel stages are prepared the long way, under one lock: a profile
/// with it says nothing of what preparing them takes.
fn ps_tests_census() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::exec::profiling_on() && std::env::var("DS_PROFILE_PS_TESTS").ok().as_deref() == Some("1"))
}

/// `DS_MRTZ_CENSUS=1` (diagnosis; `prepare_ps`).
fn mrtz_census() -> bool {
    static MRTZ_CENSUS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MRTZ_CENSUS.get_or_init(|| std::env::var("DS_MRTZ_CENSUS").ok().as_deref() == Some("1"))
}

/// What a pixel stage's preparation gives up with when its plan takes values from the vertex
/// program (`Plan::flats`) that `vertex_words` did not know of yet.
const VERTEX_WORDS_MISSING: &str = "needs values of the vertex program that were not at hand";

/// The plans with `Plan::flats` by plan key, and how many there are (none in most titles: then
/// nothing is looked up).
static FLAT_PLANS: Mutex<Option<HashMap<u64, Arc<Plan>>>> = Mutex::new(None);
static FLAT_PLANS_N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A vertex program (its code's hash, its number of user-data words) under a pixel program's plan.
type VertexUse = (u64, u16, u64);

/// Where the bits of a plan's `flats` lie in the vertex program's user data, for one way the pixel
/// inputs were mapped to its parameters.
struct FlatPlaces {
    params: Vec<Option<u8>>,
    places: Vec<Option<rdna::flat::UserField>>,
}

thread_local! {
    /// The plan whose vertex values are in the user data of the preparation under way (0: none).
    static VERTEX_WORDS_OF: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// This thread's copy of `FLAT_PLANS`, None for a program without; as of that many of them.
    static LOCAL_FLAT_PLANS: std::cell::RefCell<(u32, HashMap<u64, Option<Arc<Plan>>>)> = std::cell::RefCell::new((0, HashMap::new()));
    static FLAT_PLACES: std::cell::RefCell<HashMap<VertexUse, FlatPlaces>> = std::cell::RefCell::new(HashMap::new());
}

/// Puts the values that pixel program `code_hash` takes from the vertex program of this draw
/// (`Plan::flats`) behind its own `user_sgprs` words in `user`, and returns how many words of `user`
/// hold: up to the first value the vertex program does not say. What needs that one is then not
/// known, and a draw that comes to need it is left out.
///
/// They are user data to everything after this, so whatever compares a stage's user data to use
/// a preparation again compares them too.
fn vertex_words<R: RegRead + ?Sized>(cp: &R, code_hash: u64, user_sgprs: u16, user: &mut [u32; 32]) -> usize {
    let made = FLAT_PLANS_N.load(std::sync::atomic::Ordering::Acquire);
    if made == 0 {
        return user.len();
    }
    let key = code_hash ^ (user_sgprs as u64) << 48 ^ plan_mode(code_hash);
    let plan = LOCAL_FLAT_PLANS.with(|m| {
        let (seen, plans) = &mut *m.borrow_mut();
        // (Another such plan since: a program that had none may have one now.)
        if *seen != made {
            *seen = made;
            plans.clear();
        }
        plans.entry(key).or_insert_with(|| FLAT_PLANS.lock().as_ref().and_then(|g| g.get(&key).cloned())).clone()
    });
    let Some(plan) = plan else { return user.len() };
    VERTEX_WORDS_OF.with(|c| c.set(key));
    let first = user_sgprs as usize;
    let addr = ngg_addr_of(cp);
    let Ok((insts, vs_hash)) = program_local(addr) else { return first };
    let vs_users = user_count(cp.sh(GS_RSRC2));
    // (SPI_PS_INPUT_CNTL: the parameter in bits 4:0, or bit 5: a constant instead.)
    let param = |attr: u8| Some(cp.ctx(SPI_PS_INPUT_CNTL_0 + 4 * attr as u32)).filter(|c| c & 0x20 == 0).map(|c| (c & 0x1F) as u8);
    let params: Vec<Option<u8>> = plan.flats.iter().map(|f| param(f.attr)).collect();
    FLAT_PLACES.with(|m| {
        let mut m = m.borrow_mut();
        let e = m.entry((vs_hash, vs_users, key)).or_insert_with(|| FlatPlaces { params: Vec::new(), places: Vec::new() });
        if e.params != params {
            // (The user data of an NGG program starts at SGPR 8, `ngg_spec`.)
            e.places = plan.flats.iter().zip(&params).map(|(f, p)| rdna::flat::exported(&insts, vs_users, 8, (*p)?, *f)).collect();
            e.params = params;
        }
        for (i, (f, place)) in plan.flats.iter().zip(&e.places).enumerate() {
            let (Some(at), Some(w)) = (place, user.get_mut(first + i)) else { return first + i };
            *w = (cp.sh(GS_USER_DATA + at.word as u32) >> at.shift) & (u32::MAX >> (32 - f.width as u32));
        }
        first + plan.flats.len()
    })
}

/// Resolves and translates the pixel shader bound on `cp`.
pub fn prepare_ps<R: RegRead + ?Sized>(cp: &R) -> Result<Prepared, String> {
    ordinary_after_refusal(prepare_ps_budget_inner(cp)?)
}

fn prepare_ps_budget_inner<R: RegRead + ?Sized>(cp: &R) -> Result<Prepared, String> {
    VERTEX_WORDS_OF.with(|c| c.set(0));
    match prepare_ps_once(cp) {
        // (Its plan was made just now: `vertex_words` knows it from here on.)
        Err(e) if e == VERTEX_WORDS_MISSING => prepare_ps_once(cp),
        r => r,
    }
}

fn prepare_ps_once<R: RegRead + ?Sized>(cp: &R) -> Result<Prepared, String> {
    if super::tune::r2() && !PROBE_ON.load(std::sync::atomic::Ordering::Relaxed) && !ps_tests_census() && !mrtz_census() && GPU_DRAW_MASKS.with(|c| c.get()).is_none() {
        return prepare_ps_r2(cp);
    }
    prep_warm(|| prepare_ps_once(cp));
    prep_lap_begin(1);
    let sh = |i: u32| cp.sh(i);
    let ctx = |a: u32| cp.ctx(a);
    let addr = ((sh(PS_PGM_LO) as u64) | ((sh(PS_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8;
    let rsrc2 = sh(PS_RSRC2);
    let mut user: [u32; 32] = std::array::from_fn(|i| sh(PS_USER_DATA + i as u32));
    prep_lap(0);
    let (insts, code_hash) = program_local(addr)?;
    prep_lap(1);
    // `DS_MRTZ_CENSUS=1` (diagnosis): pixel programs exporting stencil, a sample mask or alpha
    // through MRTZ, channels the translator leaves out, each logged once with the draw's state.
    if mrtz_census() {
        let mz = insts.iter().filter(|i| i.enc == rdna::Enc::Exp && i.exp_target() == 8).fold(0, |m, i| m | i.exp_en());
        static SEEN: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
        if mz & 0xE != 0 && SEEN.lock().get_or_insert_with(Default::default).insert(addr) {
            crate::info!(
                "mrtz census: ps {addr:#x} exports channels {mz:#x} (1 depth, 2 stencil, 4 sample mask, 8 alpha); DB_SHADER_CONTROL {:#x}, DB_ALPHA_TO_MASK {:#x}, DB_DEPTH_CONTROL {:#x}, SPI_SHADER_Z_FORMAT {:#x}, PA_SC_AA_CONFIG {:#x}, color formats {:#x}",
                ctx(DB_SHADER_CONTROL),
                ctx(DB_ALPHA_TO_MASK),
                ctx(DB_DEPTH_CONTROL),
                ctx(0x28710),
                ctx(0x28BE0),
                ctx(SPI_SHADER_COL_FORMAT)
            );
            let _ = super::capture::save_program(addr);
        }
    }
    let mut spec = ps_spec(addr, rsrc2, &ctx, holes_now(addr, code_hash));
    // `DS_PROFILE_PS_TESTS=1` (profiles): when the draw's depth tests run.
    if ps_tests_census() {
        let class = if spec.early_tests {
            0
        } else if translate::writes_memory(&insts) {
            3
        } else if spec.early_ok {
            1
        } else if spec.lod_stats {
            // After the shader with the LOD statistics' atomics: no early
            // rejection either (the driver runs it for every fragment).
            4
        } else {
            2
        };
        super::exec::note_ps_tests(addr, class);
    }
    prep_lap(2);
    let n = vertex_words(cp, code_hash, spec.user_sgprs, &mut user);
    let r = prepare(addr, insts, code_hash, &user[..n], &mut spec, 0);
    spec_vecs_back(spec);
    r
}

/// The pixel stage's registers its specialization depends on (`ps_spec`), in
/// a fixed order (R2's template key): SPI_PS_IN_CONTROL, its inputs'
/// SPI_PS_INPUT_CNTL_n, SPI_SHADER_COL_FORMAT, where its outputs go, the CB_COLORn_INFO formats,
/// number types and component swaps, SPI_PS_INPUT_ADDR, `early_ok`'s depth and stencil state
/// and whether target 0's blend reads source 1.
const PS_KEY_MAX: usize = 56;

fn ps_key<R: RegRead + ?Sized>(cp: &R, k: &mut [u32; PS_KEY_MAX]) -> usize {
    let in_control = cp.ctx(SPI_PS_IN_CONTROL);
    k[0] = in_control;
    let ni = (in_control & 0x3F).min(32) as usize;
    for i in 0..ni {
        k[1 + i] = cp.ctx(SPI_PS_INPUT_CNTL_0 + 4 * i as u32);
    }
    let mut n = 1 + ni;
    k[n] = cp.ctx(SPI_SHADER_COL_FORMAT);
    n += 1;
    // (Not CB_SHADER_MASK itself: masks that move no output share a template.)
    let to = MrtSpec::targets(cp.ctx(SPI_SHADER_COL_FORMAT), cp.ctx(CB_SHADER_MASK));
    k[n] = targets_key(&to);
    n += 1;
    for m in 0..8u32 {
        // FORMAT, NUMBER_TYPE and COMP_SWAP: the class and the channel order of its exports
        // (`MrtSpec::swizzle`, `images::cb_perm`). (Checked: with the number type alone, GTA VI's
        // interface programs drawing both to its RGBA layer and to an R8 clip mask with ALT_REV
        // reused the layer's order, the mask took red instead of alpha, and every clipped list
        // in the settings menus was blank.)
        k[n] = cp.ctx(CB_COLOR0_INFO + 0x3C * m) & (0x1F << 2 | 7 << 8 | 3 << 11);
        n += 1;
    }
    // (SPI_PS_INPUT_ADDR as the spec takes it, with SPI_BARYC_CNTL's front-face form.)
    k[n] = ps_input_addr(&|a| cp.ctx(a));
    n += 1;
    for a in [DB_SHADER_CONTROL, DB_DEPTH_CONTROL, DB_STENCILREFMASK, DB_STENCILREFMASK_BF, DB_STENCIL_CONTROL, DB_ALPHA_TO_MASK] {
        k[n] = cp.ctx(a);
        n += 1;
    }
    // Whether target 0's blend reads source 1 (`ps_spec`'s MRT1 export, `dual_source_on`): a
    // program first drawn with a plain blend otherwise served a source-1 draw its plain
    // template, MRT1 at location 1 (R3, 2026-12-23). The one bit, not the register, so blend
    // states that leave source 1 alone share a template.
    k[n] = source1_key(cp.ctx(CB_BLEND0_CONTROL), dual_source_on() && to[0] == Some(0));
    n += 1;
    // (`the_longest_pixel_key_fits`: a new word needs PS_KEY_MAX raised with it.)
    debug_assert!(n <= PS_KEY_MAX);
    n
}

/// `ps_key`'s word for the targets the outputs go to: 0 where none is moved (`MrtSpec::targets`).
fn targets_key(to: &[Option<u8>; 8]) -> u32 {
    to.iter().enumerate().fold(0, |a, (n, t)| a | t.map_or(8, |t| t as u32 ^ n as u32) << (4 * n))
}

/// `ps_key`'s word for target 0's blend: 1 where it reads source 1 and that is translated.
fn source1_key(cb_blend0_control: u32, on: bool) -> u32 {
    (on && MrtSpec::blend_reads_source1(cb_blend0_control)) as u32
}

#[cfg(test)]
#[test]
fn the_longest_pixel_key_fits() {
    // Every register all ones: 32 inputs, the most a program has.
    struct Ones;
    impl RegRead for Ones {
        fn sh(&self, _: u32) -> u32 {
            0
        }
        fn ctx(&self, _: u32) -> u32 {
            !0
        }
    }
    let n = ps_key(&Ones, &mut [0u32; PS_KEY_MAX]);
    assert!(n > 32 && n <= PS_KEY_MAX, "{n} words");
}

#[cfg(test)]
#[test]
fn a_source1_blend_keys_the_pixel_template_apart() {
    struct Regs(u32);
    impl RegRead for Regs {
        fn sh(&self, _: u32) -> u32 {
            0
        }
        fn ctx(&self, a: u32) -> u32 {
            if a == CB_BLEND0_CONTROL { self.0 } else { 0 }
        }
    }
    // Blending on (bit 30), DST SRC1_ALPHA (17 at [12:8]), as a title's haze; and a plain
    // SRC_ALPHA / ONE_MINUS_SRC_ALPHA blend (4, 5), and the same with blending off.
    let (source1, plain, off) = (1 << 30 | 17 << 8 | 1, 1 << 30 | 5 << 8 | 4, 17 << 8 | 1);
    let key = |b: u32| {
        let mut k = [0u32; PS_KEY_MAX];
        let n = ps_key(&Regs(b), &mut k);
        k[..n].to_vec()
    };
    assert_eq!(source1_key(source1, true), 1);
    assert_eq!(source1_key(source1, false), 0, "untranslated: no reason to part");
    assert_eq!(source1_key(plain, true), 0);
    assert_eq!(source1_key(off, true), 0);
    if dual_source_on() {
        assert_ne!(key(source1), key(plain));
    }
    assert_eq!(key(plain), key(off), "blend states without source 1 share a template");
}

/// R2: a pixel stage's program and specialization template (`ps_spec`, its
/// inputs included, no resources), kept per thread by the program's
/// address and RSRC2, the registers `ps_key` lists, the switches'
/// generation, the shader registrations and the batched and LOD-measuring
/// flags (probes, profiles, the MRTZ census and GPU-resolved draws take the
/// full path).
struct PsTmpl {
    id: u64,
    /// The specialization's content key for the lean lane (`tmpl_key`).
    tkey: u64,
    addr: u64,
    rsrc2: u32,
    n: u8,
    batched: bool,
    lod_measure: bool,
    key: [u32; PS_KEY_MAX],
    tune_gen: u64,
    /// The hole bits its specialization was made with and the notes count they hold at
    /// (`holes_seen`, `holes_hold`).
    holes: (u64, std::cell::Cell<u64>),
    regs: u64,
    insts: Option<Arc<Local<Vec<rdna::Inst>>>>,
    code_hash: u64,
    /// The spec's pixel inputs (the template spec's vectors stay empty).
    inputs: Vec<PsInput>,
    spec: Option<Box<Spec>>,
    /// `tmpl_tick` at its last use (`tmpl_way`).
    used: std::cell::Cell<u32>,
}

const PS_TMPL_SLOTS: usize = 2048;

thread_local! {
    static PS_TMPLS: std::cell::RefCell<Vec<PsTmpl>> = std::cell::RefCell::new(Vec::new());
}

fn prepare_ps_r2<R: RegRead + ?Sized>(cp: &R) -> Result<Prepared, String> {
    prep_warm(|| prepare_ps_once(cp));
    prep_lap_begin(1);
    let sh = |i: u32| cp.sh(i);
    let addr = ((sh(PS_PGM_LO) as u64) | ((sh(PS_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8;
    let rsrc2 = sh(PS_RSRC2);
    let mut user: [u32; 32] = std::array::from_fn(|i| sh(PS_USER_DATA + i as u32));
    prep_lap(0);
    let mut key = [0u32; PS_KEY_MAX];
    let n = ps_key(cp, &mut key);
    let batched = batched_draw_now();
    let lod_measure = LOD_MEASURE.with(|c| c.get());
    let tune_gen = super::tune::generation();
    let regs = crate::hle::libs::agc::shader_registrations();
    let set = ((addr >> 8) ^ (addr >> 19)) as usize & (PS_TMPL_SLOTS / TMPL_WAYS - 1);
    let slot = PS_TMPLS.with(|t| {
        let t = t.borrow();
        tmpl_way(t.len(), |i| (t[i].addr, t[i].used.get()), addr, set)
    });
    // The lean lane first, from the template without cloning its specialization.
    if lean_now() {
        let t = PS_TMPLS.with(|t| {
            let t = t.borrow();
            let e = t.get(slot)?;
            let s = e.spec.as_ref()?;
            (e.addr == addr && e.rsrc2 == rsrc2 && e.n as usize == n && e.batched == batched && e.lod_measure == lod_measure && e.tune_gen == tune_gen && holes_hold(&e.holes, addr, e.code_hash) && e.regs == regs && e.key[..n] == key[..n] && e.tkey != 0).then(|| {
                e.used.set(tmpl_tick());
                (e.insts.clone(), e.code_hash, e.tkey, s.user_sgprs, s.user_base)
            })
        });
        if let Some((Some(insts), code_hash, tkey, us, ub)) = t {
            let n = vertex_words(cp, code_hash, us, &mut user);
            if let Some(r) = lean::prepare(addr, &insts, code_hash, &user[..n], Stage::Fragment, us, ub, tkey) {
                prep_lap_end();
                return r;
            }
        }
    }
    let hit = PS_TMPLS.with(|t| {
        let t = t.borrow();
        let Some(e) = t.get(slot) else {
            tmpl_census(1, 1);
            return None;
        };
        tmpl_census(1, if e.spec.is_none() { 1 } else if e.addr != addr { 2 } else if e.regs != regs { 3 } else if e.rsrc2 == rsrc2 && e.n as usize == n && e.batched == batched && e.lod_measure == lod_measure && e.tune_gen == tune_gen && holes_hold(&e.holes, addr, e.code_hash) && e.key[..n] == key[..n] { 0 } else { 4 });
        if e.addr == addr && e.rsrc2 == rsrc2 && e.n as usize == n && e.batched == batched && e.lod_measure == lod_measure && e.tune_gen == tune_gen && holes_hold(&e.holes, addr, e.code_hash) && e.regs == regs && e.key[..n] == key[..n] {
            // (The template's vectors are empty: its clone allocates nothing.)
            e.used.set(tmpl_tick());
            let mut spec = (**e.spec.as_ref()?).clone();
            let (mut ps_inputs, resources) = spec_vecs();
            ps_inputs.extend_from_slice(&e.inputs);
            spec.ps_inputs = ps_inputs;
            spec.resources = resources;
            Some((e.insts.clone()?, e.code_hash, spec, (e.id, e.tkey)))
        } else {
            None
        }
    });
    let (insts, code_hash, mut spec, (id, tkey)) = match hit {
        Some(h) => {
            prep_lap(1);
            if r2_check() {
                r2_check_spec("ps", addr, &h.2, ps_spec(addr, rsrc2, &|a: u32| cp.ctx(a), holes_now(addr, h.1)));
            }
            h
        }
        None => {
            let (insts, code_hash) = program_local(addr)?;
            prep_lap(1);
            let holes = holes_seen(addr, code_hash);
            let spec = ps_spec(addr, rsrc2, &|a: u32| cp.ctx(a), holes.0);
            let id = next_tmpl_id();
            let registered = LOCAL_PROGRAMS.with(|c| c.borrow().contains_key(&addr));
            let tkey = if registered { tmpl_key(&spec) } else { 0 };
            if registered {
                PS_TMPLS.with(|t| {
                    let mut t = t.borrow_mut();
                    if t.is_empty() {
                        t.resize_with(PS_TMPL_SLOTS, || PsTmpl { id: 0, tkey: 0, addr: 0, rsrc2: 0, n: 0, batched: false, lod_measure: false, key: [0; PS_KEY_MAX], tune_gen: 0, holes: (0, std::cell::Cell::new(u64::MAX)), regs: 0, insts: None, code_hash: 0, inputs: Vec::new(), spec: None, used: std::cell::Cell::new(0) });
                    }
                    let mut tmpl = spec.clone();
                    let inputs = std::mem::take(&mut tmpl.ps_inputs);
                    tmpl.resources = Vec::new();
                    t[slot] = PsTmpl { id, tkey, addr, rsrc2, n: n as u8, batched, lod_measure, key, tune_gen, holes, regs, insts: Some(insts.clone()), code_hash, inputs, spec: Some(Box::new(tmpl)), used: std::cell::Cell::new(tmpl_tick()) };
                });
            }
            (insts, code_hash, spec, (id, tkey))
        }
    };
    prep_lap(2);
    let n = vertex_words(cp, code_hash, spec.user_sgprs, &mut user);
    let r = prepare_stage(addr, insts, code_hash, &user[..n], &mut spec, id, tkey);
    spec_vecs_back(spec);
    r
}

/// Custom-interpolated inputs (bit n: SPI_PS_INPUT_CNTL_n's input) of each pixel program by
/// its code address, from its input semantics when the title builds its interpolant mapping
/// (`hle::libs::agc`): not a register field, see `rdna::translate::PsInput::custom`.
static PS_CUSTOM_INPUTS: std::sync::LazyLock<parking_lot::RwLock<HashMap<u64, u32>>> = std::sync::LazyLock::new(Default::default);

/// Records pixel program `code`'s custom-interpolated inputs (`PS_CUSTOM_INPUTS`).
pub fn note_custom_inputs(code: u64, mask: u32) {
    if PS_CUSTOM_INPUTS.read().get(&code) != Some(&mask) {
        let n = {
            let mut m = PS_CUSTOM_INPUTS.write();
            m.insert(code, mask);
            m.len()
        };
        if n <= 4 && mask != 0 {
            crate::info!("pixel program {code:#x}: custom-interpolated inputs {mask:#x} (from its semantics)");
        }
    }
}

/// The specialization of pixel program `addr` for the draw's registers
/// (`ctx` by byte address), before its resources (`prepare` adds them).
fn ps_spec(addr: u64, rsrc2: u32, ctx: &dyn Fn(u32) -> u32, holes: u64) -> Spec {
    let user_sgprs = user_count(rsrc2);
    let in_control = ctx(SPI_PS_IN_CONTROL);
    let (mut ps_inputs, resources) = spec_vecs();
    let custom = PS_CUSTOM_INPUTS.read().get(&addr).copied().unwrap_or(0);
    if custom != 0 {
        static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            crate::info!("pixel program {addr:#x}: custom-interpolated inputs {custom:#x} in its spec");
        }
    }
    for n in 0..(in_control & 0x3F).min(32) {
        let c = ctx(SPI_PS_INPUT_CNTL_0 + 4 * n);
        let off = c & 0x3F;
        let custom = (custom >> n) & 1 != 0;
        ps_inputs.push(PsInput { param: (off & 0x1F) as u8, flat: (c >> 10) & 1 != 0 && !custom, default: (off & 0x20 != 0).then_some(((c >> 8) & 3) as u8), custom });
    }
    let col = ctx(SPI_SHADER_COL_FORMAT);
    // (Each output in the number type and channel order of the target it goes to.)
    let to = MrtSpec::targets(col, ctx(CB_SHADER_MASK));
    let mut mrt = [MrtSpec::default(); 8];
    for (m, slot) in mrt.iter_mut().enumerate() {
        let info = ctx(CB_COLOR0_INFO + 0x3C * to[m].map_or(m as u32, |t| t as u32));
        let class = match (info >> 8) & 7 {
            4 => 2,
            5 => 1,
            _ => 0,
        };
        // (The target's channel order: COMP_SWAP and the host format's, `images::cb_layout`.)
        *slot = MrtSpec { export_format: ((col >> (4 * m)) & 0xF) as u8, class, swizzle: MrtSpec::pack_perm(super::images::cb_perm(info)) }.with_target(m as u8, to[m]);
    }
    // Dual-source blending (target 0's blend reads source 1, the MRT1 export): see
    // `MrtSpec::apply_dual_source`. Target 1 is then not bound (`Output::mrt_mask`).
    // (Where `dual_source_on` is: on by default on Vulkan, off on Metal.)
    // (Only while output 0 goes to target 0: otherwise its blend state is another draw's.)
    if dual_source_on() && to[0] == Some(0) {
        MrtSpec::apply_dual_source(&mut mrt, ctx(CB_BLEND0_CONTROL));
    }
    // A batched draw's pixel stage takes its SGPR data offset at the
    // `BATCH_VARYING` location: not batched when one of its own inputs is
    // there (the draw path then refuses the pair, "not translated batched").
    let batched = batched_draw_now() && !ps_inputs.iter().any(|i| i.default.is_none() && i.param as u32 == translate::BATCH_VARYING);
    let mut spec = Spec {
        stage: Stage::Fragment,
        user_sgprs,
        user_base: 0,
        code_base: addr,
        wave64: (in_control >> 15) & 1 == 0,
        ps_input_addr: with_layer(ps_input_addr(ctx)),
        barycentric: super::hal::caps().barycentric,
        bary_gs: super::hal::caps().bary_gs,
        ps_inputs,
        mrt,
        cs_local_size: [1, 1, 1],
        cs_rsrc2: 0,
        resources,
        binding_base: PS_BINDING_BASE,
        probe: probe_for(addr),
        dump: None,
        force_dispatcher: super::tune::block_chain() == 0,
        dispatcher_for_loops: super::tune::block_chain() == 2,
        dom_nest: super::tune::block_chain() == 3,
        reg_vars: super::tune::reg_vars(),
        lane_guards: true,
        mip_views: super::tune::mip_views(),
        lod_stats: matches!(super::tune::lod_stats(), 3 | 4),
        lod_lean: super::tune::lod_stats() == 4,
        learn: translate::Learn::No,
        early_tests: ctx(DB_SHADER_CONTROL) & (1 << 12) != 0,
        early_ok: early_ok(ctx),
        depth_side: depth_side(ctx),
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        tr_set: tr_set_in_force(),
        sg_waves: false,
        sg_appends: false,
        known_active: true,
        hw_bounds: super::tune::hw_bounds_on(),
        bvh_miss: false,
        bvh_hw: false,
        base_instance_sgpr: None,
        sgpr_pc: super::tune::sgpr_pc().then_some(translate::sgpr_pc_offset(Stage::Fragment)),
        addresses: batched,
        batched,
        write_marks: marks_wanted(),
        marks_untouched: !super::tune::mark_touch(),
        touch_test: touch_test_wanted(),
        mark_twice: marks_wanted() && super::tune::tr_ballast() & 1 != 0,
        touch_twice: marks_wanted() && super::tune::tr_ballast() & 4 != 0,
        part_twice: marks_wanted() && super::tune::tr_ballast() & 8 != 0,
        dep_loads: super::tune::tr_ballast() & 2 != 0,
        marks_part: marks_part_wanted(),
        marks_held: marks_held_wanted(),
        marks_lean: marks_lean_wanted(),
        sgpr_ubo: super::tune::sgpr_ubo(),
        gpu_loads: 0,
        gpu_res: 0,
        pt_linear: false,
        lds_device: false,
        // (The device's pixel interlock: a pixel program with POPS waits runs ordered. apply_modes,
        // which sets it too, runs for compute programs only.)
        pops_interlock: crate::gpu::hal::translation().pixel_interlock,
        ms_real: super::images::ms_real(),
        wave_sg64: false,
        pair_waves: false,
        partial: false,
        outlier: None,
        pos_xform: 0,
        ngg_mesh: false,
        fused_back: 0,
        tess: 0,
    };
    if spec.batched {
        if let Some((l, r)) = gpu_draw_masks_now(1) {
            spec.gpu_loads = l;
            spec.gpu_res = r;
            spec.pt_linear = super::fe2::on();
        }
    }
    // LOD statistics where the depth tests stay after the shader (`tune
    // lod_late`): in rotation only for a draw measuring (`with_lod_stats`)
    // or batched; none at 0 (diagnosis).
    if spec.lod_stats && !spec.early_tests && !spec.early_ok && !late_stats(spec.batched || LOD_MEASURE.with(|c| c.get())) {
        spec.lod_stats = false;
        spec.lod_lean = false;
    }
    // Buffers that go on past a hole in the guest's mappings (`holes`, `holes_seen`): read through
    // the page table, not front end 2's mirror, which doesn't span them (R2: through it they'd read 0).
    if holes != 0 {
        spec.gpu_res |= holes;
        spec.pt_linear = false;
        super::holes::HOLES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    spec
}

#[cfg(test)]
mod ps_interlock_tests {
    /// A pixel program's spec takes the device's pixel interlock (800bf5fab set it only in
    /// apply_modes, which pixel programs never pass: every POPS program ran unordered).
    #[test]
    fn a_pixel_programs_spec_takes_the_devices_pixel_interlock() {
        let s = super::ps_spec(0, 0, &|_| 0, 0);
        assert_eq!(s.stage, rdna::translate::Stage::Fragment);
        assert_eq!(s.pops_interlock, crate::gpu::hal::translation().pixel_interlock);
    }
}

/// `DS_PROBE=<shader address>:<pc>:<vgpr>` (hex address and pc, decimal
/// VGPR) or the `probe` control command: that pixel shader exports the
/// VGPR's value after the instruction at pc as its color (float targets) or
/// its raw bits (integer targets), or that compute shader stores it as the
/// data of its image stores (debugging). An optional fourth field `:<n>`
/// starts probing in the n-th frame (0-based) that uses the shader, e.g. to
/// keep a reference frame intact.
pub(crate) fn probe_for(addr: u64) -> Option<(u32, u32)> {
    static USES: std::sync::Mutex<(u64, u32)> = std::sync::Mutex::new((u64::MAX, 0));
    // Every stage preparation asks: the shared lock only while a probe is
    // set (it was ~1% of the recording threads' busy samples).
    PROBE_FROM_ENV.call_once(|| {
        let mut g = PROBE.lock();
        let p = *g.get_or_insert_with(|| std::env::var("DS_PROBE").ok().and_then(|v| parse_probe(&v)));
        PROBE_ON.store(p.is_some(), std::sync::atomic::Ordering::Relaxed);
    });
    if !PROBE_ON.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let p = *PROBE.lock().get_or_insert_with(|| std::env::var("DS_PROBE").ok().and_then(|v| parse_probe(&v)));
    let (a, pc, vg, from) = p?;
    if a != addr {
        return None;
    }
    let mut u = USES.lock().unwrap();
    let flip = super::capture::flips();
    if u.0 != flip {
        *u = (flip, u.1 + 1);
    }
    (u.1 > from).then_some((pc, vg))
}

/// Probe setting (see `probe_for`): None until read from `DS_PROBE`.
static PROBE: parking_lot::Mutex<Option<Option<(u64, u32, u32, u32)>>> = parking_lot::Mutex::new(None);
/// A probe is set (PROBE holds one); `DS_PROBE` read once.
static PROBE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PROBE_FROM_ENV: std::sync::Once = std::sync::Once::new();

/// `<shader>:<pc>:<register>[:<n>]`; the register is `v<k>` (or `<k>`) or
/// `s<k>`, with a suffix `u` / `i` to show an unsigned / signed integer as
/// a float.
fn parse_probe(v: &str) -> Option<(u64, u32, u32, u32)> {
    use rdna::translate::{PROBE_SGPR, PROBE_SINT, PROBE_UINT};
    let mut it = v.split(':');
    let a = u64::from_str_radix(it.next()?.trim().trim_start_matches("0x"), 16).ok()?;
    let pc = u32::from_str_radix(it.next()?.trim().trim_start_matches("0x"), 16).ok()?;
    let r = it.next()?.trim();
    let (r, conv) = match r.strip_suffix('u') {
        Some(x) => (x, PROBE_UINT),
        None => match r.strip_suffix('i') {
            Some(x) => (x, PROBE_SINT),
            None => (r, 0),
        },
    };
    let (r, file) = match r.strip_prefix('s') {
        Some(x) => (x, PROBE_SGPR),
        None => (r.strip_prefix('v').unwrap_or(r), 0),
    };
    let n: u32 = r.parse().ok()?;
    if n >= if file != 0 { 128 } else { 256 } {
        return None;
    }
    let vg = n | file | conv;
    let from = it.next().and_then(|x| x.trim().parse().ok()).unwrap_or(0);
    Some((a, pc, vg, from))
}

/// `probe <shader>:<pc>:<vgpr>[:<n>]` / `probe off` (control command).
pub fn set_probe(v: &str) -> Result<(), String> {
    let p = if v.trim() == "off" { None } else { Some(parse_probe(v).ok_or("usage: probe <hex shader>:<hex pc>:<v<k>|s<k>>[u|i][:<frames>] | off")?) };
    // The environment's setting is replaced (read first so that it cannot
    // come back).
    PROBE_FROM_ENV.call_once(|| {});
    *PROBE.lock() = Some(p);
    PROBE_ON.store(p.is_some(), std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Diagnosis (`DS_VS_OUTLIER=<threshold>`, 2026-11-19): every vertex program counts the vertices
/// it exports with |x|, |y| or |w| of the clip position above the threshold, in its census slot
/// (`rdna::translate::OUTLIER_SLOTS`; `exec::outlier_note` writes the counts that moved each
/// frame to outliers.txt in the run directory). The f32 bits.
pub fn vs_outlier() -> Option<u32> {
    static T: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("DS_VS_OUTLIER").ok().and_then(|v| v.trim().parse::<f32>().ok()).filter(|t| *t > 0.0).map(f32::to_bits))
}

/// `DS_VS_OUTLIER_LOW=<hex code hash>:<threshold>[;...]`: those programs' census thresholds
/// (2D programs whose positions stay within a few units).
fn outlier_low(h: u64) -> Option<u32> {
    static L: std::sync::OnceLock<Vec<(u64, u32)>> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        std::env::var("DS_VS_OUTLIER_LOW").map_or(Vec::new(), |v| {
            v.split(';')
                .filter_map(|e| {
                    let (a, t) = e.split_once(':')?;
                    Some((u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()?, t.trim().parse::<f32>().ok()?.to_bits()))
                })
                .collect()
        })
    })
    .iter()
    .find(|e| e.0 == h)
    .map(|e| e.1)
}

/// The census's code hash `h`, its program's address logged at its first use (outliers.txt
/// names programs by hash).
fn outlier_named(h: u64, addr: u64) -> u64 {
    static SEEN: parking_lot::Mutex<Option<std::collections::HashSet<u64>>> = parking_lot::Mutex::new(None);
    if SEEN.lock().get_or_insert_with(std::collections::HashSet::new).insert(h) {
        crate::info!("vertex outlier census: program {h:#018x} at {addr:#x}");
    }
    h
}

/// `DS_DUMP=<shader>:<pc>:<x>,<y>,<z>` (hex shader address, `ordered` or `=<hex>`, the hash of
/// the program's start as `emucheck` takes it, and pc; decimal
/// workgroup id): that compute shader's workgroup dumps its registers after
/// the instruction at pc (`DS_EMU_CHECK` compares them with the interpreter).
pub(crate) fn dump_for(addr: u64) -> Option<(u32, [u32; 3])> {
    static D: std::sync::OnceLock<Option<(u64, u64, u32, [u32; 3])>> = std::sync::OnceLock::new();
    let d = D.get_or_init(|| {
        let v = std::env::var("DS_DUMP").ok()?;
        let mut it = v.split(':');
        // (`ordered`: every program using ds_ordered_count, `uses_ordered_count`; address 0.)
        let a = it.next()?;
        let code = match a.strip_prefix('=') {
            Some(h) => u64::from_str_radix(h, 16).ok()?,
            None => 0,
        };
        let a = if a == "ordered" || code != 0 { 0 } else { u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()? };
        let pc = u32::from_str_radix(it.next()?.trim_start_matches("0x"), 16).ok()?;
        // ('.' too: the run scripts split variables at commas.)
        let g: Vec<u32> = it.next()?.split([',', '.']).filter_map(|x| x.parse().ok()).collect();
        Some((a, code, pc, [g.first().copied().unwrap_or(0), g.get(1).copied().unwrap_or(0), g.get(2).copied().unwrap_or(0)]))
    });
    d.and_then(|(a, code, pc, g)| {
        let this = if code != 0 { super::emucheck::starts_with_code(addr, &[code]) } else { a == addr || (a == 0 && uses_ordered_count(addr)) };
        this.then_some((pc, g))
    })
}

/// Binding numbers of the pixel stage start here (vertex stage from 0). Both stages share one
/// set, a binding per resource: the base lies above what a vertex stage needs (32 until
/// 2026-12-16: one with 34 buffers and images read the pixel stage's texture descriptors as
/// its own buffers', and the device was lost). `exec::draw::shared_binding` checks each pair.
pub const PS_BINDING_BASE: u32 = 128;

/// NGG primitive shader: program in the ES registers, resources and user
/// data in the GS ones (gfx10.3 register database).
pub const ES_PGM_LO: u32 = 0xC8;
/// The geometry stage's program address: a fused pair's back half (`fused_back`).
const GS_PGM_LO: u32 = 0x88;
const GS_RSRC2: u32 = 0x8B;
const GS_USER_DATA: u32 = 0x8C;
const VGT_SHADER_STAGES_EN: u32 = 0x28B54;

/// The pass of a tessellated draw being prepared (`Spec::tess`, 0: none).
pub fn tess_pass() -> u64 {
    TESS_PASS.with(|c| c.get())
}

/// Runs `f` with the stages it prepares made for pass `tess` of a tessellated draw
/// (`rdna::translate::tess`), with `params` its parameters (the first `Tess::params`, appended to
/// the data of a pass with `Tess::appended`; the others have theirs in registers).
pub fn with_tess_pass<T>(tess: u64, params: [u32; 8], f: impl FnOnce() -> T) -> T {
    let old = TESS_PASS.with(|c| c.replace(tess));
    let old_params = TESS_PARAMS.with(|c| c.replace(params));
    let r = f();
    TESS_PASS.with(|c| c.set(old));
    TESS_PARAMS.with(|c| c.set(old_params));
    r
}

/// The parameters a pass appends to its data (`Tess::appended`) and how many: none for other
/// stages.
fn tess_appended(spec: &Spec) -> ([u32; 8], usize) {
    let n = (translate::tess_appended_dwords(spec) as usize).min(8);
    (if n == 0 { [0; 8] } else { TESS_PARAMS.with(|c| c.get()) }, n)
}
/// A spec made for the pass of a tessellated draw being prepared (`with_tess_pass`): its
/// parameter SGPRs follow the program's user SGPRs, at s8 on (the merged stages' user data);
/// never batched, and a mesh stage only where it is one in other draws too: a domain program with
/// its geometry stage ([`tess_geometry`]).
fn tess_spec(spec: &mut Spec) {
    let v = tess_pass();
    let Some(t) = rdna::translate::tess::Tess::unpack(v) else { return };
    spec.tess = v;
    spec.user_base = 8;
    // (Appended parameters: `param_sgpr` is the first SGPR after the stage's own user SGPRs.)
    spec.user_sgprs = if t.appended { (t.param_sgpr - 8) as u16 } else { (t.param_sgpr - 8 + t.params()) as u16 };
    spec.batched = false;
    spec.ngg_mesh &= t.mode == rdna::translate::tess::MODE_DS && spec.fused_back != 0 && tess_geometry();
}

/// A tessellated draw with a geometry stage runs its domain pass as a mesh stage, both halves with
/// their LDS (`DS_TESS_GS=0`: not). Without it the geometry half runs for single vertices of a
/// vertex stage and finds neither its triangles nor what the domain half left it: Black Flag's
/// terrain gave its ray trees 124,416 triangles of leftovers a tile instead of 3,096 to 9,678 of
/// its own, and the frames took 340 to 410 ms (2027-01-01).
pub fn tess_geometry() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TESS_GS").map_or(true, |v| v != "0"))
}

/// The triangles of a mesh stage's subgroup of `most` for a draw that is the domain pass of a
/// tessellated one: none lies in two patches (`Tess::subgroup`).
pub fn tess_mesh_group(most: u32) -> u32 {
    match rdna::translate::tess::Tess::unpack(tess_pass()) {
        Some(t) if t.mode == rdna::translate::tess::MODE_DS && tess_geometry() => t.subgroup(most),
        _ => most,
    }
}

/// Resolves and translates the NGG (vertex) shader bound on `cp`.
pub fn prepare_ngg<R: RegRead + ?Sized>(cp: &R) -> Result<Prepared, String> {
    ordinary_after_refusal(prepare_ngg_budget_inner(cp)?)
}

fn prepare_ngg_budget_inner<R: RegRead + ?Sized>(cp: &R) -> Result<Prepared, String> {
    // (A fused pair takes the full path: its program is two halves.)
    if super::tune::r2() && GPU_DRAW_MASKS.with(|c| c.get()).is_none() && fused_back_addr(cp).is_none() && !MERGED_LINES.with(|c| c.get()) && tess_pass() == 0 {
        let addr = ngg_addr_of(cp);
        if super::capture::vs_dump_for(addr).is_none() {
            return prepare_ngg_r2(cp);
        }
    }
    prep_warm(|| prepare_ngg(cp));
    prep_lap_begin(0);
    let sh = |i: u32| cp.sh(i);
    let stages = cp.ctx(VGT_SHADER_STAGES_EN);
    let addr = ((sh(ES_PGM_LO) as u64) | ((sh(ES_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8;
    let rsrc2 = sh(GS_RSRC2);
    // (USER_DATA_ADDR_GS after the 32 user words: `rdna::analysis::USER_ADDR`.)
    let user: [u32; 34] = std::array::from_fn(|i| if i < 32 { sh(GS_USER_DATA + i as u32) } else { sh(USER_DATA_ADDR_GS + i as u32 - 32) });
    prep_lap(0);
    let (insts, code_hash) = program_local(addr)?;
    let (insts, code_hash, back) = link_fused(fused_back_addr(cp), addr, insts, code_hash);
    prep_lap(1);
    let pos_xform = vertex_xform(cp);
    let mut spec = ngg_spec(addr, rsrc2, stages, (&insts, code_hash), pos_xform, holes_now(addr, code_hash));
    if back != 0 {
        spec.fused_back = back;
    }
    if spec.fused_back != 0 && spec.ngg_mesh && translate::layer_bits(cp.ctx(PA_CL_VS_OUT_CNTL)) != 0 {
        let layered = targets_layered(&|a| cp.ctx(a));
        note_layer_choice(addr, layered);
        if layered {
            spec.pos_xform |= translate::layer_bits(cp.ctx(PA_CL_VS_OUT_CNTL));
        }
    }
    tess_spec(&mut spec);
    prep_lap(2);
    let r = prepare(addr, insts, code_hash, &user, &mut spec, 0);
    spec_vecs_back(spec);
    r
}

/// A fused pair's back half (sceAgcFuseShaderHalves, `hle::libs::agc`): with the geometry stage
/// on (VGT_SHADER_STAGES_EN.GS_EN), the program at GS_PGM_LO/HI when it is another than the
/// front half's at ES_PGM_LO/HI and within 2 GiB of it.
fn fused_back_addr<R: RegRead + ?Sized>(cp: &R) -> Option<u64> {
    if NO_MESH.with(|c| c.get()) || !geometry_stage(cp.ctx(VGT_SHADER_STAGES_EN)) {
        return None;
    }
    fused_pair(cp)
}

/// Whether draws with VGT_SHADER_STAGES_EN `stages` run a geometry stage that is joined with its
/// front half (`link_fused`): GS_EN set, and [`gs_mesh_on`].
pub fn geometry_stage(stages: u32) -> bool {
    stages & 1 << 5 != 0 && gs_mesh_on()
}

/// `tune gs_mesh`, on a card with mesh shaders.
pub fn gs_mesh_on() -> bool {
    super::tune::gs_mesh() && crate::gpu::hal::ready() && crate::gpu::hal::caps().mesh_shader
}

/// SPI_PS_INPUT_ADDR with the mark that the ancillary input carries the layer
/// (`translate::PS_LAYER`), where geometry stages choose one ([`gs_mesh_on`]).
fn with_layer(ps_input_addr: u32) -> u32 {
    if ps_input_addr & 1 << 13 != 0 && gs_mesh_on() { ps_input_addr | translate::PS_LAYER } else { ps_input_addr }
}

/// Whether the draw's program is a fused pair that is joined ([`geometry_stage`]) and that a
/// mesh stage can run: instanced geometry stages (VGT_GS_INSTANCE_CNT) are not supported.
pub fn draws_fused<R: RegRead + ?Sized>(cp: &R) -> bool {
    geometry_stage(cp.ctx(VGT_SHADER_STAGES_EN)) && cp.ctx(0x28B90) & 1 == 0 && fused_pair(cp).is_some()
}

fn fused_pair<R: RegRead + ?Sized>(cp: &R) -> Option<u64> {
    let front = ngg_addr_of(cp);
    let back = ((cp.sh(GS_PGM_LO) as u64) | ((cp.sh(GS_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8;
    let off = back.wrapping_sub(front) as i64;
    (back != 0 && off != 0 && (i32::MIN as i64..=i32::MAX as i64).contains(&off)).then_some(back)
}

/// The front half `insts` (at `addr`) with a fused pair's back half linked in at its offset
/// (`rdna::pcflow::link`), when the front half jumps to it (`s_setpc_b64 s[6:7]`): the
/// program, its hash (covering both halves and the offset) and `Spec::fused_back`. Otherwise
/// unchanged, offset 0. (Translated alone, the front half of a fused export and geometry pair
/// draws nothing.)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FusedCode {
    pub front: u64,
    pub back: u64,
    pub offset: u64,
}

impl FusedCode {
    pub(crate) fn hash(self) -> u64 {
        self.front.rotate_left(11) ^ self.back.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ self.offset.wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ 0x4252_414E_4348_0004
    }
}

// Addresses are used only to take verified copies when a pipeline records its recipe.
static FUSED_CODE: Mutex<Option<HashMap<(u64, u64), (FusedCode, u64)>>> = Mutex::new(None);

pub(crate) fn fused_code(addr: u64, hash: u64) -> Option<(FusedCode, u64)> {
    FUSED_CODE.lock().as_ref().and_then(|m| m.get(&(addr, hash)).copied())
}

/// A cached link may run at another address. Record that identity once per thread,
/// without taking the global metadata lock for every draw of the same pair.
pub(super) fn remember_fused(addr: u64, hash: u64, back: u64, source: FusedCode) -> bool {
    use std::cell::RefCell;
    thread_local! {
        static SEEN: RefCell<std::collections::HashSet<(u64, u64, u64)>> = RefCell::new(Default::default());
    }
    let first = SEEN.with(|s| {
        let mut s = s.borrow_mut();
        let key = (addr, hash, back);
        if s.contains(&key) { return false; }
        if s.len() >= 4096 { s.clear(); }
        s.insert(key)
    });
    if first { FUSED_CODE.lock().get_or_insert_with(HashMap::new).insert((addr, hash), (source, back)); }
    first
}

#[test]
fn a_fused_link_records_new_addresses_without_relocking_each_draw() {
    let source = FusedCode { front: 0x1234, back: 0x5678, offset: 0x100 };
    let hash = source.hash();
    assert!(remember_fused(0x5000, hash, 0x5100, source));
    for _ in 0..1000 { assert!(!remember_fused(0x5000, hash, 0x5100, source)); }
    assert!(remember_fused(0x6000, hash, 0x6100, source));
    assert_eq!(fused_code(0x5000, hash), Some((source, 0x5100)));
    assert_eq!(fused_code(0x6000, hash), Some((source, 0x6100)));
}

fn link_fused(back: Option<u64>, addr: u64, insts: Arc<Local<Vec<rdna::Inst>>>, code_hash: u64) -> (Arc<Local<Vec<rdna::Inst>>>, u64, u32) {
    use std::cell::RefCell;
    thread_local! {
        static LINKED: RefCell<HashMap<(u64, u64, u64), Arc<Vec<rdna::Inst>>>> = RefCell::new(HashMap::new());
    }
    static NOTED: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
    let Some(back) = back else { return (insts, code_hash, 0) };
    if !insts.iter().any(|i| i.name() == Some("s_setpc_b64") && i.ssrc0() == 6) {
        return (insts, code_hash, 0);
    }
    let (back_insts, back_hash) = match program_local(back) {
        Ok(p) => p,
        Err(e) => {
            if NOTED.lock().get_or_insert_with(Default::default).insert((addr, back)) {
                crate::warn!("fused shader {addr:#x}: back half {back:#x} not read: {e}");
            }
            return (insts, code_hash, 0);
        }
    };
    // (The front half's own code only: what lies behind its jump is not, `rdna::pcflow::front_half`.)
    let front = rdna::pcflow::front_half(&insts);
    let off = fused_offset(front, &back_insts, back.wrapping_sub(addr));
    let key = (code_hash, back_hash, off);
    // (Salted: the jump is a branch, `branch_to_back_half`, and the back half's user SGPRs come from memory,
    // `USER_ADDR`; translations stored before stay unused.)
    let source = FusedCode { front: code_hash, back: back_hash, offset: off };
    let hash = source.hash();
    remember_fused(addr, hash, back, source);
    if let Some(v) = LINKED.with(|m| m.borrow().get(&key).cloned()) {
        return (Arc::new(Local(v)), hash, off as u32);
    }
    match rdna::pcflow::link_decoded(front, &[(off as i64, &back_insts[..])]) {
        Ok(mut v) => {
            // (The jump as a branch: a structured program, which real waves need.)
            rdna::pcflow::branch_to_back_half(&mut v, off as u32);
            if NOTED.lock().get_or_insert_with(Default::default).insert((addr, back)) {
                crate::info!("fused shader {addr:#x}: back half {back:#x} ({} instructions) linked at +{off:#x}", back_insts.len());
                let _ = super::capture::save_program(addr);
                let _ = super::capture::save_program(back);
            }
            let v = Arc::new(v);
            LINKED.with(|m| {
                let mut m = m.borrow_mut();
                if m.len() >= 4096 {
                    m.clear();
                }
                m.insert(key, v.clone());
            });
            (Arc::new(Local(v)), hash, off as u32)
        }
        Err(e) => {
            if NOTED.lock().get_or_insert_with(Default::default).insert((addr, back)) {
                crate::warn!("fused shader {addr:#x}: back half {back:#x} not linked: {}", e.0);
            }
            (insts, code_hash, 0)
        }
    }
}

/// Where the back half is linked, from the front half's start: its own offset `real` when the
/// front's jump reaches it as an `s_branch` (±128 KiB, `pcflow::branch_to_back_half`), else the first 256-byte
/// boundary past the front half (back halves can lie megabytes away), unless the
/// back half reads its own address (`s_getpc_b64`), which only its real place keeps.
fn fused_offset(front: &[rdna::Inst], back: &[rdna::Inst], real: u64) -> u64 {
    let end = front.last().map_or(0, |i| i.pc as u64 + i.len as u64 * 4);
    let reach = (real as i64 - end as i64).abs() < (1 << 17) - 64;
    if reach || back.iter().any(|i| i.name() == Some("s_getpc_b64") || rdna::pcflow::is_pc_op(i) && i.name() != Some("s_setpc_b64")) {
        return real;
    }
    (end + 255) & !255
}

/// R2: a vertex (NGG) stage's program and specialization template
/// (`ngg_spec` without resources), kept per thread by the program's address,
/// RSRC2, VGT_SHADER_STAGES_EN's wave size, the start-instance slot, the
/// batched flag, the switches' generation and the shader registrations
/// (GPU-resolved draws and vertex dumps take the full path).
struct NggTmpl {
    id: u64,
    /// The specialization's content key for the lean lane (`tmpl_key`).
    tkey: u64,
    addr: u64,
    rsrc2: u32,
    wave: u32,
    base_instance: Option<u16>,
    batched: bool,
    tune_gen: u64,
    /// The hole bits its specialization was made with and the notes count they hold at
    /// (`holes_seen`, `holes_hold`).
    holes: (u64, std::cell::Cell<u64>),
    regs: u64,
    /// `Spec::pos_xform` of the draw it was made for.
    pos_xform: u32,
    insts: Option<Arc<Local<Vec<rdna::Inst>>>>,
    code_hash: u64,
    spec: Option<Box<Spec>>,
    /// `tmpl_tick` at its last use (`tmpl_way`).
    used: std::cell::Cell<u32>,
}

const NGG_TMPL_SLOTS: usize = 2048;

thread_local! {
    static NGG_TMPLS: std::cell::RefCell<Vec<NggTmpl>> = std::cell::RefCell::new(Vec::new());
}

fn prepare_ngg_r2<R: RegRead + ?Sized>(cp: &R) -> Result<Prepared, String> {
    prep_warm(|| prepare_ngg(cp));
    prep_lap_begin(0);
    let sh = |i: u32| cp.sh(i);
    let stages = cp.ctx(VGT_SHADER_STAGES_EN);
    let addr = ((sh(ES_PGM_LO) as u64) | ((sh(ES_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8;
    let rsrc2 = sh(GS_RSRC2);
    let user: [u32; 32] = std::array::from_fn(|i| sh(GS_USER_DATA + i as u32));
    prep_lap(0);
    // (Bit 1: prepared `without_mesh`, a different specialization.)
    // (Bit 2: `with_triangles`, another.)
    let wave = (stages >> 22) & 1 | (NO_MESH.with(|c| c.get()) as u32) << 1 | (TRI_MESH.with(|c| c.get()) as u32) << 2;
    let base_instance = BASE_INSTANCE.with(|c| c.get());
    let batched = batched_draw_now();
    let tune_gen = super::tune::generation();
    let regs = crate::hle::libs::agc::shader_registrations();
    // (The window transform's part the stage applies: PA_CL_VTE_CNTL, PA_CL_CLIP_CNTL, the
    // viewport's X scale.)
    let pos_xform = vertex_xform(cp);
    let set = ((addr >> 8) ^ (addr >> 19)) as usize & (NGG_TMPL_SLOTS / TMPL_WAYS - 1);
    let slot = NGG_TMPLS.with(|t| {
        let t = t.borrow();
        tmpl_way(t.len(), |i| (t[i].addr, t[i].used.get()), addr, set)
    });
    // The lean lane first, from the template without cloning its specialization.
    if lean_now() {
        let t = NGG_TMPLS.with(|t| {
            let t = t.borrow();
            let e = t.get(slot)?;
            let s = e.spec.as_ref()?;
            (e.addr == addr && e.rsrc2 == rsrc2 && e.wave == wave && e.base_instance == base_instance && e.batched == batched && e.tune_gen == tune_gen && holes_hold(&e.holes, addr, e.code_hash) && e.regs == regs && e.pos_xform == pos_xform && e.tkey != 0).then(|| {
                e.used.set(tmpl_tick());
                (e.insts.clone(), e.code_hash, e.tkey, s.user_sgprs, s.user_base)
            })
        });
        if let Some((Some(insts), code_hash, tkey, us, ub)) = t {
            if let Some(r) = lean::prepare(addr, &insts, code_hash, &user, Stage::Vertex, us, ub, tkey) {
                prep_lap_end();
                return r;
            }
        }
    }
    let hit = NGG_TMPLS.with(|t| {
        let t = t.borrow();
        let Some(e) = t.get(slot) else {
            tmpl_census(0, 1);
            return None;
        };
        tmpl_census(0, if e.spec.is_none() { 1 } else if e.addr != addr { 2 } else if e.regs != regs { 3 } else if e.rsrc2 == rsrc2 && e.wave == wave && e.base_instance == base_instance && e.batched == batched && e.tune_gen == tune_gen && holes_hold(&e.holes, addr, e.code_hash) && e.pos_xform == pos_xform { 0 } else { 4 });
        if e.addr == addr && e.rsrc2 == rsrc2 && e.wave == wave && e.base_instance == base_instance && e.batched == batched && e.tune_gen == tune_gen && holes_hold(&e.holes, addr, e.code_hash) && e.regs == regs && e.pos_xform == pos_xform {
            e.used.set(tmpl_tick());
            let mut spec = (**e.spec.as_ref()?).clone();
            let (ps_inputs, resources) = spec_vecs();
            spec.ps_inputs = ps_inputs;
            spec.resources = resources;
            Some((e.insts.clone()?, e.code_hash, spec, (e.id, e.tkey)))
        } else {
            None
        }
    });
    let (insts, code_hash, mut spec, (id, tkey)) = match hit {
        Some(h) => {
            prep_lap(1);
            if r2_check() {
                r2_check_spec("vs", addr, &h.2, ngg_spec(addr, rsrc2, stages, (&h.0, h.1), pos_xform, holes_now(addr, h.1)));
            }
            h
        }
        None => {
            let (insts, code_hash) = program_local(addr)?;
            prep_lap(1);
            let holes = holes_seen(addr, code_hash);
            let spec = ngg_spec(addr, rsrc2, stages, (&insts, code_hash), pos_xform, holes.0);
            let id = next_tmpl_id();
            let registered = LOCAL_PROGRAMS.with(|c| c.borrow().contains_key(&addr));
            let tkey = if registered { tmpl_key(&spec) } else { 0 };
            if registered {
                NGG_TMPLS.with(|t| {
                    let mut t = t.borrow_mut();
                    if t.is_empty() {
                        t.resize_with(NGG_TMPL_SLOTS, || NggTmpl { id: 0, tkey: 0, addr: 0, rsrc2: 0, wave: 0, base_instance: None, batched: false, tune_gen: 0, holes: (0, std::cell::Cell::new(u64::MAX)), regs: 0, pos_xform: 0, insts: None, code_hash: 0, spec: None, used: std::cell::Cell::new(0) });
                    }
                    let mut tmpl = spec.clone();
                    tmpl.ps_inputs = Vec::new();
                    tmpl.resources = Vec::new();
                    t[slot] = NggTmpl { id, tkey, addr, rsrc2, wave, base_instance, batched, tune_gen, holes, regs, pos_xform, insts: Some(insts.clone()), code_hash, spec: Some(Box::new(tmpl)), used: std::cell::Cell::new(tmpl_tick()) };
                });
            }
            (insts, code_hash, spec, (id, tkey))
        }
    };
    prep_lap(2);
    let r = prepare_stage(addr, insts, code_hash, &user, &mut spec, id, tkey);
    spec_vecs_back(spec);
    r
}

/// A sampler's part of the key by the first word of its S#: FORCE_UNNORMALIZED (bit 15) makes its
/// instructions' coordinates texels.
fn sampler_spec(w0: u32) -> ResSpec {
    if w0 >> 15 & 1 == 0 {
        return ResSpec::Sampler;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| crate::info!("gpu: a sampler takes coordinates in texels (S# {w0:08x}, FORCE_UNNORMALIZED): divided by the image's size in its programs"));
    ResSpec::TexelSampler
}

/// The specialization of vertex (NGG) program `addr` for the draw's
/// registers, before its resources (`prepare` adds them).
/// `DS_MESH_DUMP=<pc hex>:<workgroup>:<instructions>` (diagnosis): the mesh stage of the
/// primitive shader of that many instructions (0: any) dumps the registers of that workgroup's
/// invocations after the instruction at pc (`exec::mesh_dump_report`).
pub fn mesh_dump() -> Option<(u32, u32, usize)> {
    static V: std::sync::OnceLock<Option<(u32, u32, usize)>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let s = std::env::var("DS_MESH_DUMP").ok()?;
        let mut it = s.split(':');
        let pc = u32::from_str_radix(it.next()?.trim().trim_start_matches("0x"), 16).ok()?;
        let g = it.next()?.trim().parse().ok()?;
        let n = it.next()?.trim().parse().ok()?;
        Some((pc, g, n))
    })
}

/// Whether the primitive shader at `addr` (`n` instructions) runs as a mesh stage: all of them,
/// or `DS_MESH_ONLY`'s (instruction counts, comma-separated; diagnosis). Each is logged once.
fn mesh_wanted(addr: u64, n: usize) -> bool {
    static ONLY: std::sync::OnceLock<Option<Vec<usize>>> = std::sync::OnceLock::new();
    static SEEN: Mutex<std::collections::BTreeSet<usize>> = Mutex::new(std::collections::BTreeSet::new());
    let only = ONLY.get_or_init(|| std::env::var("DS_MESH_ONLY").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()));
    let on = only.as_ref().is_none_or(|l| l.contains(&n));
    if SEEN.lock().insert(n) {
        crate::info!("primitive shader {addr:#x} ({n} instructions) makes its own primitives: {}", if on { "a mesh stage" } else { "a vertex stage (DS_MESH_ONLY)" });
    }
    on
}

/// The vertices' exports beside the position: point size, layer, distances.
const PA_CL_VS_OUT_CNTL: u32 = 0x2881C;

/// CB_TARGET_MASK and CB_SHADER_MASK: four bits a colour target, the draw writes target n when
/// both have some of its bits.
const CB_TARGET_MASK: u32 = 0x28238;
const CB_SHADER_MASK: u32 = 0x2823C;
/// CB_COLOR0_VIEW (SLICE_START [12:0], SLICE_MAX [25:13]); target n's is 0x3C bytes on.
const CB_COLOR0_VIEW: u32 = 0x28C6C;

/// What a vertex stage's register snapshot (`reg_lists`) holds besides, where stages can be
/// merged (`joined`): the user-data address its back half starts with. Without the switches none,
/// so that a stage prepared ahead is not missed over a register it never reads.
fn merged_sh(joined: bool) -> Vec<u32> {
    if joined { vec![USER_DATA_ADDR_GS, USER_DATA_ADDR_GS + 1] } else { Vec::new() }
}

/// The same for the context registers: the targets' masks and views that `targets_layered` reads.
fn joined_ctx(joined: bool) -> Vec<u32> {
    if !joined {
        return Vec::new();
    }
    [CB_TARGET_MASK, CB_SHADER_MASK, DB_DEPTH_VIEW, DB_Z_INFO, DB_STENCIL_INFO].into_iter().chain((0..8).map(|n| CB_COLOR0_VIEW + 0x3C * n)).collect()
}

/// Whether a draw's vertices can choose among layers: one of the colour targets it writes is a
/// view of more than one slice. Into a single slice every primitive is drawn whatever layer it
/// names: the console clamps the index to the view (as D3D draws an out-of-range one into slice
/// 0), where Vulkan drops it. (Text drawn by a joined geometry stage into the picture itself may
/// name a layer in its miscellaneous vector all the same; a 3D target's slices are chosen.)
/// The depth target counts too: a layered depth with single-slice colour still wants the layer.
fn targets_layered(ctx: &dyn Fn(u32) -> u32) -> bool {
    let written = ctx(CB_TARGET_MASK) & ctx(CB_SHADER_MASK);
    let colour = (0..8).any(|n| written >> (4 * n) & 0xF != 0 && {
        let view = ctx(CB_COLOR0_VIEW + 0x3C * n);
        (view >> 13 & 0x1FFF).saturating_sub(view & 0x1FFF) > 0
    });
    // DB_DEPTH_VIEW: SLICE_START [10:0] with [12:11] above it, SLICE_MAX [23:13] with [31:30], as
    // `exec::draw` reads it; a depth or stencil plane is bound (Z_INFO FORMAT, STENCIL_INFO FORMAT).
    let depth = (ctx(DB_Z_INFO) & 3 != 0 || ctx(DB_STENCIL_INFO) & 1 != 0) && {
        let view = ctx(DB_DEPTH_VIEW);
        let start = (view & 0x7FF) | (view >> 11 & 3) << 11;
        let max = (view >> 13 & 0x7FF) | (view >> 30 & 3) << 11;
        max > start
    };
    colour || depth
}

/// DB_DEPTH_VIEW, DB_Z_INFO, DB_STENCIL_INFO.
const DB_DEPTH_VIEW: u32 = 0x28008;
const DB_Z_INFO: u32 = 0x28040;
const DB_STENCIL_INFO: u32 = 0x28044;

/// Each joined geometry stage's layer choice, once per program and choice (a program drawn
/// both ways is translated twice, and the log counts them).
fn note_layer_choice(addr: u64, layered: bool) {
    static SEEN: Mutex<Option<std::collections::HashSet<(u64, bool)>>> = Mutex::new(None);
    let mut g = SEEN.lock();
    let set = g.get_or_insert_with(Default::default);
    if set.len() < 256 && set.insert((addr, layered)) {
        let both = set.contains(&(addr, !layered));
        crate::info!("joined geometry stage {addr:#x}: {} ({} choices noted{})", if layered { "its vertices choose the layer (a target of several slices)" } else { "layer 0 (its targets have one slice each)" }, set.len(), if both { "; drawn both ways: two translations" } else { "" });
    }
}

/// `Spec::pos_xform` for the state of `cp`: the window transform's part, and the distances that
/// clip or cull (`translate::clip_bits`) where the device takes them (cull distances as clip
/// distances where it has clip distances alone, `CULL_AS_CLIP`).
fn vertex_xform<R: RegRead + ?Sized>(cp: &R) -> u32 {
    use std::sync::atomic::Ordering::Relaxed;
    let x = super::exec::draw::pos_xform(cp.ctx(0x28818), cp.ctx(0x28810), cp.ctx(0x2843C));
    let clip = translate::clip_bits(cp.ctx(PA_CL_VS_OUT_CNTL));
    if clip == 0 || !CLIP_DISTANCES.load(Relaxed) {
        return x;
    }
    x | if CULL_AS_CLIP.load(Relaxed) { translate::cull_as_clip(clip) } else { clip }
}

/// Whether the device takes clip and cull distances (set when it is made; `DS_CLIP_DISTANCES=0`:
/// off).
pub static CLIP_DISTANCES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Whether the device has clip distances but no cull distances (Metal), so the ones that cull are
/// written as ones that clip (`translate::cull_as_clip`).
pub static CULL_AS_CLIP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn ngg_spec(addr: u64, rsrc2: u32, stages: u32, (insts, code_hash): (&[rdna::Inst], u64), pos_xform: u32, holes: u64) -> Spec {
    let user_sgprs = user_count(rsrc2);
    // (The distances only for a program that exports more than its position.)
    let more = insts.iter().any(|i| i.enc == rdna::Enc::Exp && matches!(i.exp_target(), 13..=15));
    let pos_xform = if more { pos_xform } else { pos_xform & 0xFF };
    let (ps_inputs, resources) = spec_vecs();
    let mut spec = Spec {
        stage: Stage::Vertex,
        user_sgprs,
        user_base: 8,
        code_base: addr,
        wave64: (stages >> 22) & 1 == 0,
        ps_input_addr: 0,
        ps_inputs,
        barycentric: false,
        bary_gs: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: [1, 1, 1],
        cs_rsrc2: 0,
        resources,
        binding_base: 0,
        probe: None,
        dump: super::capture::vs_dump_for(addr).and_then(|(first, inst, count)| {
            let at = super::capture::vs_dump_pc().filter(|pc| insts.iter().any(|i| i.pc == *pc));
            at.or_else(|| pos_export(insts).map(|i| i.pc)).map(|pc| (pc, [first, inst, count]))
        }),
        force_dispatcher: super::tune::block_chain() == 0,
        dispatcher_for_loops: super::tune::block_chain() == 2,
        dom_nest: super::tune::block_chain() == 3,
        reg_vars: super::tune::reg_vars(),
        lane_guards: true,
        mip_views: super::tune::mip_views(),
        lod_stats: matches!(super::tune::lod_stats(), 3 | 4),
        lod_lean: super::tune::lod_stats() == 4,
        learn: translate::Learn::No,
        early_tests: false,
        early_ok: false,
        depth_side: Default::default(),
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        tr_set: tr_set_in_force(),
        sg_waves: false,
        sg_appends: false,
        known_active: true,
        hw_bounds: super::tune::hw_bounds_on(),
        bvh_miss: false,
        bvh_hw: false,
        base_instance_sgpr: BASE_INSTANCE.with(|c| c.get()).map(|k| 8 + k),
        sgpr_pc: super::tune::sgpr_pc().then_some(translate::sgpr_pc_offset(Stage::Vertex)),
        addresses: batched_draw_now(),
        batched: batched_draw_now(),
        write_marks: marks_wanted(),
        marks_untouched: !super::tune::mark_touch(),
        touch_test: touch_test_wanted(),
        mark_twice: marks_wanted() && super::tune::tr_ballast() & 1 != 0,
        touch_twice: marks_wanted() && super::tune::tr_ballast() & 4 != 0,
        part_twice: marks_wanted() && super::tune::tr_ballast() & 8 != 0,
        dep_loads: super::tune::tr_ballast() & 2 != 0,
        marks_part: marks_part_wanted(),
        marks_held: marks_held_wanted(),
        marks_lean: marks_lean_wanted(),
        sgpr_ubo: super::tune::sgpr_ubo(),
        gpu_loads: 0,
        gpu_res: 0,
        pt_linear: false,
        lds_device: false,
        pops_interlock: false,
        ms_real: super::images::ms_real(),
        wave_sg64: false,
        pair_waves: false,
        partial: false,
        outlier: vs_outlier().and_then(|t| program_hash(addr).ok().map(|h| (outlier_low(h).unwrap_or(t), outlier_named(h, addr)))),
        pos_xform,
        ngg_mesh: false,
        fused_back: 0,
        tess: 0,
    };
    // A primitive shader making its own primitives (Nanite's raster): a mesh stage where the
    // device has them, a workgroup of the console's subgroup with its LDS (`Spec::ngg_mesh`).
    if crate::gpu::hal::caps().mesh_shader && !NO_MESH.with(|c| c.get()) && rdna::translate::mesh::makes_primitives(insts) && mesh_wanted(addr, insts.len()) {
        spec.ngg_mesh = true;
        if TRI_MESH.with(|c| c.get()) {
            spec.cs_local_size = [rdna::translate::mesh::NGG_TRI_THREADS, 1, 1];
        }
        // (Its wrapped lane reads in subgroups of 64 where the device gives a mesh stage them, as a
        // compute program's, review C34: a title's face programs.
        // A program that counts its output with ballots runs in real waves then, `rdna::translate`
        // masked_waves.)
        spec.wave_sg64 = crate::gpu::hal::translation().wave64_compute;
        spec.cs_rsrc2 = rdna::translate::mesh::ngg_rsrc2(rsrc2);
        let merged = MERGED_LINES.with(|c| c.get());
        if merged {
            spec.fused_back = translate::MERGED;
        }
        // (A geometry stage alone: other programs keep what their RSRC2 asks for.)
        if merged || rdna::pcflow::joined(insts) {
            spec.cs_rsrc2 = rdna::translate::mesh::ngg_lds_rsrc2(rsrc2, insts);
        }
        // (One that counts its output with ballots, where there are no subgroups of 64.)
        if merged || rdna::pcflow::joined(insts) || counts_lanes(insts, code_hash, spec.wave64) {
            spec.pair_waves = mesh_pair_waves();
        }
        spec.batched = false;
        spec.addresses = false;
        spec.dump = mesh_dump().filter(|d| d.2 == insts.len() || d.2 == 0).map(|d| (d.0, [d.1, 0, 0]));
    }
    if spec.batched {
        if let Some((l, r)) = gpu_draw_masks_now(0) {
            spec.gpu_loads = l;
            spec.gpu_res = r;
            spec.pt_linear = super::fe2::on();
        }
    }
    // Buffers that go on past a hole in the guest's mappings (`holes`, `holes_seen`): read through
    // the page table, not front end 2's mirror, which doesn't span them (R2: through it they'd read 0).
    if holes != 0 {
        spec.gpu_res |= holes;
        spec.pt_linear = false;
        super::holes::HOLES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    spec
}

/// Program address of the pixel shader in a register view.
pub fn ps_addr_of<R: RegRead + ?Sized>(r: &R) -> u64 {
    ((r.sh(PS_PGM_LO) as u64) | ((r.sh(PS_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8
}

/// Whether a draw with these registers runs its pixel stage: it writes a color (CB_TARGET_MASK,
/// CB_SHADER_MASK), or DB_SHADER_CONTROL says that the program exports depth, stencil or a sample
/// mask (bits 0-2, 8), can kill (6) or cover (7), or runs though nothing comes of it (9
/// EXEC_ON_HIER_FAIL, 10 EXEC_ON_NOOP: set for programs that write memory), or alpha makes the
/// coverage. Otherwise the hardware leaves the stage out, and the program registers may still hold
/// the pass before's: GTA VI marks a room's pixels in the stencil with no program of its own, and
/// where the one left over discarded, the room lost its lamps.
fn ps_runs(target_mask: u32, shader_mask: u32, db_shader: u32, alpha_to_mask: u32) -> bool {
    target_mask & shader_mask != 0 || db_shader & 0x7C7 != 0 || alpha_to_mask & 1 != 0
}

/// Program address of the pixel shader a draw with these registers runs (0: none, `ps_runs`).
pub fn ps_addr_run<R: RegRead + ?Sized>(r: &R) -> u64 {
    if super::tune::noop_ps() && !ps_runs(r.ctx(0x28238), r.ctx(0x2823C), r.ctx(DB_SHADER_CONTROL), r.ctx(DB_ALPHA_TO_MASK)) {
        return 0;
    }
    ps_addr_of(r)
}

#[cfg(test)]
mod layer_choice_tests {
    use super::*;

    fn regs(list: &[(u32, u32)]) -> impl Fn(u32) -> u32 + '_ {
        move |a| list.iter().find(|r| r.0 == a).map_or(0, |r| r.1)
    }

    /// Target 0 written, a view of one slice (0x0): no layer is chosen, so every
    /// primitive lands in the picture whatever its miscellaneous vector names.
    #[test]
    fn a_single_slice_target_takes_no_layer() {
        let r = [(CB_TARGET_MASK, 0xF), (CB_SHADER_MASK, 0xF), (CB_COLOR0_VIEW, 0)];
        assert!(!targets_layered(&regs(&r)));
        // (A view of slice 5 alone is one slice too.)
        let r = [(CB_TARGET_MASK, 0xF), (CB_SHADER_MASK, 0xF), (CB_COLOR0_VIEW, 5 | 5 << 13)];
        assert!(!targets_layered(&regs(&r)));
    }

    /// Target 0 a view of 32 slices: the vertices choose among them.
    #[test]
    fn a_layered_target_keeps_its_layers() {
        let r = [(CB_TARGET_MASK, 0xF), (CB_SHADER_MASK, 0xF), (CB_COLOR0_VIEW, 31 << 13)];
        assert!(targets_layered(&regs(&r)));
        // Target 2 layered, written through both masks.
        let r = [(CB_TARGET_MASK, 0xF00), (CB_SHADER_MASK, 0xF0F), (CB_COLOR0_VIEW + 0x3C * 2, 3 << 13)];
        assert!(targets_layered(&regs(&r)));
    }

    /// A layered depth target with a single-slice colour target keeps the layer; a depth view
    /// of one slice, or a layered view with no depth or stencil plane bound, doesn't.
    #[test]
    fn a_layered_depth_target_keeps_its_layers() {
        let one = [(CB_TARGET_MASK, 0xF), (CB_SHADER_MASK, 0xF), (CB_COLOR0_VIEW, 0)];
        let with = |extra: &[(u32, u32)]| one.iter().chain(extra).copied().collect::<Vec<_>>();
        let r = with(&[(DB_Z_INFO, 3), (DB_DEPTH_VIEW, 5 << 13)]);
        assert!(targets_layered(&regs(&r)));
        // (SLICE_MAX's high bits [31:30]: slices up to 2048 + .)
        let r = with(&[(DB_STENCIL_INFO, 1), (DB_DEPTH_VIEW, 1 << 30)]);
        assert!(targets_layered(&regs(&r)));
        let r = with(&[(DB_Z_INFO, 3), (DB_DEPTH_VIEW, 4 | 4 << 13)]);
        assert!(!targets_layered(&regs(&r)));
        let r = with(&[(DB_DEPTH_VIEW, 5 << 13)]);
        assert!(!targets_layered(&regs(&r)));
    }

    /// A layered view the draw doesn't write (either mask without its bits) doesn't count.
    #[test]
    fn an_unwritten_layered_target_does_not_count() {
        let r = [(CB_TARGET_MASK, 0x0F), (CB_SHADER_MASK, 0xFF), (CB_COLOR0_VIEW + 0x3C, 7 << 13)];
        assert!(!targets_layered(&regs(&r)));
        let r = [(CB_TARGET_MASK, 0xF0), (CB_SHADER_MASK, 0x0F), (CB_COLOR0_VIEW + 0x3C, 7 << 13)];
        assert!(!targets_layered(&regs(&r)));
    }

    /// The vertex stage's register snapshot holds what the choice reads, so a stage prepared ahead
    /// decides as its draw does; without joined stages it holds nothing more than before.
    #[test]
    fn the_vertex_snapshot_holds_the_targets() {
        let ctx = joined_ctx(true);
        for a in [CB_TARGET_MASK, CB_SHADER_MASK, DB_DEPTH_VIEW, DB_Z_INFO, DB_STENCIL_INFO].into_iter().chain((0..8).map(|n| CB_COLOR0_VIEW + 0x3C * n)) {
            assert!(ctx.contains(&a), "{a:#x}");
        }
        assert_eq!(merged_sh(true), [USER_DATA_ADDR_GS, USER_DATA_ADDR_GS + 1]);
        assert!(joined_ctx(false).is_empty() && merged_sh(false).is_empty());
    }
}

#[cfg(test)]
mod noop_ps_tests {
    /// The registers of GTA VI's draws: the room's stencil pass with a discarding program left
    /// over, the light binning that writes memory, a depth export, alpha-tested depth, color.
    #[test]
    fn a_draw_nothing_comes_of_runs_no_pixel_stage() {
        use super::ps_runs;
        assert!(!ps_runs(0, 0, 0, 0xAA00));
        assert!(!ps_runs(0xF, 0, 0x10, 0xAA00), "the order of the tests is no reason");
        assert!(ps_runs(0, 0, 0x20600, 0xAA00));
        assert!(ps_runs(0, 0, 0x1410, 0xAA00));
        assert!(ps_runs(0, 0, 1, 0xAA00));
        assert!(ps_runs(0, 0, 0x50, 0xAA00));
        assert!(ps_runs(0xF, 0xF, 0, 0xAA00));
        assert!(ps_runs(0, 0, 0, 0xAA01));
    }
}

/// Program address of the NGG (vertex) shader in a register view.
pub fn ngg_addr_of<R: RegRead + ?Sized>(r: &R) -> u64 {
    ((r.sh(ES_PGM_LO) as u64) | ((r.sh(ES_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8
}

/// Program address of the pixel shader bound on `cp`.
pub fn ps_addr(cp: &Cp) -> u64 {
    let sh = |i: u32| cp.reg(Space::Sh, i);
    ((sh(PS_PGM_LO) as u64) | ((sh(PS_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8
}

/// Program address of the NGG (vertex) shader bound on `cp`.
pub fn ngg_addr(cp: &Cp) -> u64 {
    let sh = |i: u32| cp.reg(Space::Sh, i);
    ((sh(ES_PGM_LO) as u64) | ((sh(ES_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8
}

/// The first position export (`exp pos0`) of a vertex program.
pub fn pos_export(insts: &[rdna::Inst]) -> Option<&rdna::Inst> {
    insts.iter().find(|i| i.enc == rdna::Enc::Exp && i.exp_target() == 12)
}

/// One line per resolved resource (frame captures).
/// Where a prepared stage's CPU-side reads come from (wait traces): each
/// scalar load and each descriptor read from memory, with its guest range.
/// The V# of resource `r` of `plan` for user data `user`, read from guest
/// memory now (GPU-resolved chains, `gpures`: the range such a resource
/// reaches, imported before the shader reads it). None: unreadable.
pub fn resource_vsharp(code_base: u64, plan: &Plan, r: usize, user: &[u32]) -> Option<Vsharp> {
    let res = plan.resources.get(r)?;
    let mut rd = Reader::new(code_base);
    let mut w = [0u32; 4];
    for (k, p) in res.dwords.iter().take(4).enumerate() {
        w[k] = rd.eval(p, user)?;
    }
    Some(Vsharp::decode(&w))
}

/// The guest range scalar load `k` of `plan` reads for user data `user`,
/// its pointer chain read from guest memory now (GPU-resolved loads,
/// `gpures`: imported before the shader reads it). None: unreadable.
pub fn load_range(code_base: u64, plan: &Plan, k: usize, user: &[u32]) -> Option<(u64, u64)> {
    let l = plan.loads.get(k)?;
    let mut rd = Reader::new(code_base);
    let base = rd.ptr(&l.ptr, user)?;
    Some((base.wrapping_add(l.offset as u64), 4 * l.dwords as u64))
}

/// Front end 2's GPU-resolved chains (stage F3, `exec::fe2_gpu_ranges`):
/// into `loads` the guest ranges the shader-resolved loads of `spec`
/// (`gpu_loads`) read, into `bufs` those its shader-resolved buffers
/// (`gpu_res`) reach (u64::MAX bytes: to the end of the mapping), for user
/// data `user`, their pointer chains and V#s read from guest memory now
/// (forwarded words as `Reader` reads them); into `reads` the words read for
/// that. Err(0): a chain is unreadable; Err(1): a formatted buffer's V# has
/// another format or swizzle than the translation's (its loads decode with
/// that one).
pub fn gpu_chain_ranges(code_base: u64, plan: &Plan, spec: &Spec, user: &[u32], loads: &mut Vec<(u64, u64)>, bufs: &mut Vec<(u64, u64)>, reads: &mut Vec<(u64, u64)>) -> Result<(), u8> {
    let mut rd = Reader::new(code_base);
    for (k, l) in plan.loads.iter().enumerate().take(64) {
        if spec.gpu_loads & (1u64 << k) == 0 {
            continue;
        }
        let base = rd.ptr(&l.ptr, user).ok_or(0u8)?;
        loads.push((base.wrapping_add(l.offset as u64), 4 * l.dwords as u64));
    }
    for (r, res) in plan.resources.iter().enumerate().take(64) {
        if spec.gpu_res & (1u64 << r) == 0 {
            continue;
        }
        let mut w = [0u32; 4];
        for (k, p) in res.dwords.iter().take(4).enumerate() {
            w[k] = rd.eval(p, user).ok_or(0u8)?;
        }
        let v = Vsharp::decode(&w);
        if res.formatted {
            if let Some(translate::ResSpec::Buffer { format, dst_sel }) = spec.resources.get(r) {
                if v.format != *format || v.dst_sel != *dst_sel {
                    return Err(1);
                }
            }
        }
        // Without range checks (OOB_SELECT 2) the shader reaches past the
        // records: to the end of the mapping, as the CPU path binds it
        // (u64::MAX here; `exec::fe2_gpu_ranges` clips it).
        let n = v.byte_size().unwrap_or(u64::MAX);
        if n > 0 && v.base != 0 {
            bufs.push((v.base, n));
        }
    }
    reads.extend_from_slice(&rd.reads);
    Ok(())
}

/// The records of buffer `i`, whose length the program of `p` reads itself (`Plan::lengths`), by the
/// words there now, and where those lie.
pub(crate) fn open_length(p: &Prepared, plan: &Plan, i: usize) -> Option<(u32, Vec<(u64, u64)>)> {
    open_length_at(p.addr, plan, i, &p.user)
}

/// `open_length` of the program at `addr` with the user data `user`.
fn open_length_at(addr: u64, plan: &Plan, i: usize, user: &[u32]) -> Option<(u32, Vec<(u64, u64)>)> {
    let lengths = plan.lengths.get(i).filter(|l| !l.is_empty())?;
    let mut rd = Reader::new(addr);
    let mut most = 0;
    for l in lengths {
        most = most.max(rd.eval(l, user)?);
    }
    Some((most, rd.reads))
}

/// What in `p`'s plan reads each of its words (diagnosis of read waits, `explain_wait`): the
/// sources of `read_sources`, plus the words its pointer chains and descriptor words go through
/// (a load's pointer read from memory, a count the shader computes from a table), and, as
/// "other", the reads of the preparation none of them names (lengths, counts, image tables).
/// The chains are followed again in memory as it is now, after the wait: a pointer the waited
/// work rewrote leads elsewhere than the preparation went. So each named range is cut to the
/// preparation's own reads (`Prepared::reads`), labelled "(followed again)"; what it read and no
/// label names stays "other".
pub fn read_origins(p: &Prepared) -> Vec<(String, u64, u64)> {
    let mut v = read_sources(p);
    let plan = &p.tr.plan;
    for (k, l) in plan.loads.iter().enumerate() {
        let mut rd = Reader::new(p.addr);
        if rd.ptr(&l.ptr, &p.user).is_some() {
            v.extend(rd.reads.iter().map(|&(a, n)| (format!("load {k} pointer {:?}", l.ptr), a, n)));
        }
    }
    for (i, r) in plan.resources.iter().enumerate() {
        let mut rd = Reader::new(p.addr);
        for d in &r.dwords {
            let _ = rd.eval(d, &p.user);
        }
        v.extend(rd.reads.iter().map(|&(a, n)| (format!("resource {i} {:?} words", r.kind), a, n)));
    }
    let mut out: Vec<(String, u64, u64)> = Vec::new();
    for (what, a, n) in v {
        out.extend(within(a, n, &p.reads).into_iter().map(|(b, m)| (format!("{what} (followed again)"), b, m)));
    }
    let named: Vec<(u64, u64)> = out.iter().map(|&(_, a, n)| (a, n)).collect();
    out.extend(uncovered(&p.reads, &named).into_iter().map(|(a, n)| ("other".to_string(), a, n)));
    out
}

/// The parts of [a, a+n) that lie within `reads`.
fn within(a: u64, n: u64, reads: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let end = a + n;
    let mut v: Vec<(u64, u64)> = reads.iter().filter(|&&(b, m)| b < end && a < b + m).map(|&(b, m)| (b.max(a), (b + m).min(end) - b.max(a))).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// The parts of `reads` that no range of `named` covers.
fn uncovered(reads: &[(u64, u64)], named: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut named = named.to_vec();
    named.sort_unstable();
    let mut out = Vec::new();
    for &(a, n) in reads {
        let (mut at, end) = (a, a + n);
        for &(b, m) in &named {
            if b + m <= at || m == 0 {
                continue;
            }
            if b >= end {
                break;
            }
            if b > at {
                out.push((at, b - at));
            }
            at = at.max(b + m);
            if at >= end {
                break;
            }
        }
        if at < end {
            out.push((at, end - at));
        }
    }
    out
}

#[cfg(test)]
mod origins_tests {
    use super::{uncovered, within};

    #[test]
    fn within_cuts_a_followed_range_to_what_was_read() {
        // A pointer rewritten after the preparation: the chain followed again reaches memory the
        // preparation never read, and is not named.
        assert_eq!(within(0x900, 8, &[(0x100, 0x10)]), vec![]);
        assert_eq!(within(0x104, 8, &[(0x100, 0x8)]), vec![(0x104, 4)]);
        assert_eq!(within(0xf8, 0x20, &[(0x100, 4), (0x110, 4)]), vec![(0x100, 4), (0x110, 4)]);
    }

    #[test]
    fn uncovered_leaves_what_no_range_names() {
        assert_eq!(uncovered(&[(0x100, 0x10)], &[(0x100, 0x10)]), vec![]);
        assert_eq!(uncovered(&[(0x100, 0x10)], &[]), vec![(0x100, 0x10)]);
        assert_eq!(uncovered(&[(0x100, 0x20)], &[(0x108, 4), (0x104, 4)]), vec![(0x100, 4), (0x10c, 0x14)]);
        assert_eq!(uncovered(&[(0x100, 0x10)], &[(0xf0, 0x14), (0x10c, 0x10)]), vec![(0x104, 8)]);
        assert_eq!(uncovered(&[(0x100, 8), (0x200, 4)], &[(0x200, 4)]), vec![(0x100, 8)]);
    }
}

pub fn read_sources(p: &Prepared) -> Vec<(String, u64, u64)> {
    let mut rd = Reader::new(p.addr);
    let mut v = Vec::new();
    for (k, l) in p.tr.plan.loads.iter().enumerate() {
        if let Some(b) = rd.ptr(&l.ptr, &p.user) {
            v.push((format!("load {k} {:?}+{:#x} x{}", l.ptr, l.offset, l.dwords), b + l.offset as u64, 4 * l.dwords as u64));
        }
    }
    for (i, a) in p.res_addrs.iter().enumerate() {
        if let Some(a) = a {
            let res = &p.tr.plan.resources[i];
            v.push((format!("resource {i} {:?} {:?}", res.kind, res.dwords.first()), *a, 4 * res.dwords.len() as u64));
        }
    }
    v
}

/// The engine allocator owning `a`, for captures (" ~<name>"; "" outside every known one).
fn owner_tag(a: u64) -> String {
    static NAMES: Mutex<Option<HashMap<u8, String>>> = Mutex::new(None);
    let id = crate::engine::owner(a);
    if id == 0 {
        return String::new();
    }
    let mut g = NAMES.lock();
    let m = g.get_or_insert_with(HashMap::new);
    if !m.contains_key(&id) {
        for al in crate::engine::allocators() {
            m.insert(al.id, format!("{} ({})", al.name, if al.mtype == 2 { "GPU" } else { "CPU" }));
        }
    }
    format!(" ~{}", m.get(&id).map_or("?", |s| s.as_str()))
}

/// The guest ranges a stage's preparation read, counted by the allocator owning them (captures).
pub fn describe_read_owners(p: &Prepared) -> String {
    let mut by: Vec<(String, u32)> = Vec::new();
    for &(a, _) in &p.found.reads {
        let t = owner_tag(a);
        let t = if t.is_empty() { "none".to_string() } else { t[2..].to_string() };
        match by.iter_mut().find(|x| x.0 == t) {
            Some(x) => x.1 += 1,
            None => by.push((t, 1)),
        }
    }
    format!("reads by owner: {}", by.iter().map(|(t, n)| format!("{t} {n}")).collect::<Vec<_>>().join(", "))
}

/// How image table `i` of a prepared stage was bound, and the offsets its entries lie at (as the
/// program's loads have them) where a list says: listed whole, picked by the draw's records,
/// picked by records a branch bounds plus a base (`BufLoad::by_branch`), learned from what the
/// program was seen to read, or in order from the table's start.
fn table_kind(p: &Prepared, i: usize) -> String {
    let plan = &p.tr.plan;
    let by_branch = plan.resources[i].table.and_then(|pc| plan.table_picks.get(&pc)).is_some_and(|l| l.by_branch());
    let offsets = |at: u32, len: u32| -> Vec<String> { p.sgpr_data.get(at as usize..).unwrap_or(&[]).iter().take(len as usize).take_while(|&&o| o != u32::MAX).map(|o| format!("{o:#x}")).collect() };
    // (The learning a list was written for: by the data's length, `learn_dwords`.)
    let base = translate::sgpr_data_dwords(plan) as usize;
    let learn = (0..=translate::Learn::MOST).flat_map(|g| [translate::Learn::Tables(g), translate::Learn::Pools(g)]).find(|&l| translate::learn_dwords(plan, l) > 0 && p.sgpr_data.len() == base + translate::learn_dwords(plan, l) as usize);
    if let Some((at, len)) = learn.filter(|&l| translate::learned_table(plan, i, l)).and_then(|l| Some((translate::learn_info_offset(plan, i, l)?, l.len()))) {
        let number = p.sgpr_data.get((at + len) as usize).copied().unwrap_or(0);
        let kind = match number {
            _ if by_branch && super::tablelearn::is_watched(number) => "picked by bounded records and a base",
            0 => "listed whole",
            _ => "learned",
        };
        return format!("{kind} (exact) at [{}]", offsets(at, len).join(" "));
    }
    match translate::pick_info_offset(plan, i) {
        Some(at) if plan.resources[i].table.is_some_and(|pc| plan.group_tables.contains_key(&pc)) => format!("one a workgroup at [{}]", offsets(at, translate::IMAGE_TABLE_LEN).join(" ")),
        Some(at) => format!("picked by records at [{}]", offsets(at, translate::IMAGE_TABLE_LEN).join(" ")),
        None if by_branch => "bounded records not picked (tune pick_base 0, or learning off): in order".to_string(),
        None => "in order".to_string(),
    }
}

pub fn describe_resources(p: &Prepared) -> Vec<String> {
    p.resources
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let used = &p.tr.plan.resources[i];
            let from = match p.res_addrs.get(i).copied().flatten() {
                Some(a) => format!(" @{a:#x}{}", owner_tag(a)),
                None => String::new(),
            };
            let rw = format!("{}{}{from}", if used.read { "r" } else { "" }, if used.written { "w" } else { "" });
            match r {
                Resolved::Buffer(v) => format!("{i}: V# {:#x}{} stride {} records {} format {} dst_sel {:#x} oob {} {rw}", v.base, owner_tag(v.base), v.stride, v.num_records, v.format, v.dst_sel, v.oob_select),
                Resolved::Global(a, n) => format!("{i}: global {a:#x}{} {rw}", n.map(|n| format!("+{n:#x}")).unwrap_or_default()),
                Resolved::ResidentTable { base, count, stride, class } => format!("resident table {base:#x}+{count}x{stride} class {class}"),
                Resolved::ImageTable(e) => {
                    let list: Vec<String> = e.iter().enumerate().filter_map(|(k, t)| t.map(|t| format!("{k}:{:#x} {}x{}x{} f{}", t.base, t.width, t.height, t.depth, t.format))).collect();
                    format!("{i}: image table of {} entries {rw}, {} [{}]", e.len(), table_kind(p, i), list.join(", "))
                }
                Resolved::Image(t) => format!(
                    "{i}: T# {:#x} format {} {}x{}x{} type {} sw_mode {} levels {}..{} base_array {} dst_sel {:#x} {rw} [{}]",
                    t.base,
                    t.format,
                    t.width,
                    t.height,
                    t.depth,
                    t.ty,
                    t.sw_mode,
                    t.base_level,
                    t.last_level,
                    t.base_array,
                    t.dst_sel,
                    t.raw.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" ")
                ),
                Resolved::Sampler(w) => format!("{i}: S# {:08x} {:08x} {:08x} {:08x} {rw}", w[0], w[1], w[2], w[3]),
            }
        })
        .collect()
}

/// One line per resolved scalar load: pointer provenance, offset and the
/// loaded dwords (hex, and as floats) (frame captures).
pub fn describe_loads(p: &Prepared) -> Vec<String> {
    let offs = translate::load_offsets(&p.tr.plan);
    p.tr
        .plan
        .loads
        .iter()
        .zip(offs)
        .map(|(l, o)| {
            let vals: Vec<String> = (0..l.dwords as usize)
                .map(|k| {
                    let w = p.sgpr_data.get(o as usize + k).copied().unwrap_or(0);
                    let f = f32::from_bits(w);
                    if f.is_finite() && f != 0.0 && (f.abs() < 1e6 && f.abs() > 1e-6) { format!("{w:08x}({f})") } else { format!("{w:08x}") }
                })
                .collect();
            format!("load {:?} + {:#x}: {}", l.ptr, l.offset, vals.join(" "))
        })
        .collect()
}

/// How often a stage's preparation repeats the previous one on its thread
/// (profile): [calls, same program / user data / register state, and the
/// same bytes read] per stage (vertex, pixel, compute).
pub static REPEATS: [[std::sync::atomic::AtomicU64; 3]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 4];
/// The same with only the user-data dwords that descriptors and scalar
/// loads depend on in the key: [same deps, also same bytes] per stage.
pub static REPEATS_DEPS: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];

thread_local! {
    static LAST_PREP: std::cell::RefCell<[(u64, u64); 4]> = const { std::cell::RefCell::new([(0, 0); 4]) };
    static LAST_DEPS: std::cell::RefCell<[(u64, u64); 4]> = const { std::cell::RefCell::new([(0, 0); 4]) };
    /// This thread is a compute queue's command processor (statistics).
    static COMPUTE_QUEUE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// User-data dwords that a plan's descriptors and scalar loads depend on.
fn user_deps(plan: &rdna::analysis::Plan) -> u32 {
    fn walk_ptr(p: &Ptr, m: &mut u32) {
        match p {
            Ptr::User(i) => *m |= 3 << (*i).min(30),
            Ptr::Pair(lo, hi, _) => *m |= 1 << (*lo).min(31) | 1 << (*hi).min(31),
            Ptr::Mem(inner, _) | Ptr::Base(inner, _) => walk_ptr(inner, m),
            Ptr::Pc(_) => {}
            Ptr::Words(w) => {
                walk(&w[0], m);
                walk(&w[1], m);
            }
        }
    }
    fn walk(p: &Prov, m: &mut u32) {
        match p {
            Prov::User(i) => *m |= 1 << (*i).min(31),
            Prov::Record(w) => {
                walk_ptr(&w.base, m);
                walk(&w.word1, m);
                walk(&w.records, m);
                walk(&w.from, m);
                walk(&w.first, m);
            }
            Prov::Mem(ptr, _) | Prov::PtrLo(ptr, _) | Prov::PtrHi(ptr, _) => walk_ptr(ptr, m),
            Prov::Expr(e) => e.visit(&mut |leaf, ptr| {
                if let Some(l) = leaf {
                    walk(l, m);
                }
                if let Some(p) = ptr {
                    walk_ptr(p, m);
                }
            }),
            _ => {}
        }
    }
    let mut m = 0u32;
    for r in &plan.resources {
        for d in &r.dwords {
            walk(d, &mut m);
        }
    }
    for l in &plan.loads {
        walk_ptr(&l.ptr, &mut m);
    }
    // (Where a learned texture table's entries count from, read as the draw is recorded.)
    for p in plan.table_bases.values() {
        walk(p, &mut m);
    }
    m
}

/// Preparations whose inputs and bytes read match one of the previous frame
/// (profile; how much a cache across frames could serve): per stage
/// [calls, same full inputs, same inputs counting only the user data the
/// descriptors depend on].
pub static CROSS_FRAME: [[std::sync::atomic::AtomicU64; 3]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 4];

/// Marks the calling thread as a compute queue's command processor: its
/// compute preparations are counted apart from the graphics queue's
/// (`repeats_line`).
pub fn set_compute_queue(on: bool) {
    COMPUTE_QUEUE.with(|c| c.set(on));
}

/// The repeat statistics' class of a stage: vertex, pixel, compute on the
/// graphics queue (and its workers), compute on a compute queue.
fn stat_slot(stage: Stage) -> usize {
    match stage {
        Stage::Vertex => 0,
        Stage::Fragment => 1,
        _ if COMPUTE_QUEUE.with(|c| c.get()) => 3,
        _ => 2,
    }
}

/// (frame, this frame's (kind, stage, key, bytes) set, the previous frame's).
type FrameSets = (u64, super::fx::Set<(u8, u8, u64, u64)>, super::fx::Set<(u8, u8, u64, u64)>);
static FRAME_SETS: parking_lot::Mutex<Option<FrameSets>> = parking_lot::Mutex::new(None);

/// Notes a preparation's (kind, key, bytes) for the cross-frame statistic;
/// true when the previous frame had the same.
fn seen_last_frame(kind: u8, stage: usize, key: u64, bytes: u64) -> bool {
    let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    let mut g = FRAME_SETS.lock();
    let st = g.get_or_insert_with(|| (frame, Default::default(), Default::default()));
    if st.0 != frame {
        st.2 = std::mem::take(&mut st.1);
        st.0 = frame;
    }
    let k = (kind, stage as u8, key, bytes);
    let hit = st.2.contains(&k);
    st.1.insert(k);
    hit
}

fn note_repeat_deps(stage: Stage, key: u64, bytes: u64) {
    use std::sync::atomic::Ordering;
    let s = stat_slot(stage);
    if seen_last_frame(1, s, key, bytes) {
        CROSS_FRAME[s][2].fetch_add(1, Ordering::Relaxed);
    }
    LAST_DEPS.with(|c| {
        let mut c = c.borrow_mut();
        if c[s].0 == key {
            REPEATS_DEPS[s][0].fetch_add(1, Ordering::Relaxed);
            if c[s].1 == bytes {
                REPEATS_DEPS[s][1].fetch_add(1, Ordering::Relaxed);
            }
        }
        c[s] = (key, bytes);
    });
}

fn note_repeat(stage: Stage, key: u64, reads: &[(u64, u64)]) -> u64 {
    use std::sync::atomic::Ordering;
    let s = stat_slot(stage);
    let mut h = super::fx::FxHasher::default();
    for &(a, n) in reads {
        h.write_u64(a);
        // One check per range: per-word checks made this profile-only
        // statistic most of the readable-range checks (~7.6 million per
        // second, run 20261011-115142) and inflated their profile share.
        if !super::cp::guest_readable(a, n) {
            continue;
        }
        let mut k = 0;
        while k + 4 <= n {
            h.write_u32(unsafe { std::ptr::read_volatile(::platform::guestspace::host(((a + k)) as u64) as *const u32) });
            k += 4;
        }
    }
    let bytes = h.finish();
    REPEATS[s][0].fetch_add(1, Ordering::Relaxed);
    CROSS_FRAME[s][0].fetch_add(1, Ordering::Relaxed);
    if seen_last_frame(0, s, key, bytes) {
        CROSS_FRAME[s][1].fetch_add(1, Ordering::Relaxed);
    }
    LAST_PREP.with(|c| {
        let mut c = c.borrow_mut();
        if c[s].0 == key {
            REPEATS[s][1].fetch_add(1, Ordering::Relaxed);
            if c[s].1 == bytes {
                REPEATS[s][2].fetch_add(1, Ordering::Relaxed);
            }
        }
        c[s] = (key, bytes);
    });
    bytes
}

/// One line on how often preparations repeat (profile report).
pub fn repeats_line() -> String {
    use std::sync::atomic::Ordering;
    let names = ["vertex", "pixel", "compute (graphics queue)", "compute (compute queues)"];
    let parts: Vec<String> = (0..4)
        .map(|s| {
            let r = &REPEATS[s];
            let n = r[0].load(Ordering::Relaxed).max(1);
            let d = &REPEATS_DEPS[s];
            format!(
                "{} {} ({}% same inputs, {}% also same bytes; with only the user data descriptors depend on {}%, {}%)",
                names[s],
                r[0].load(Ordering::Relaxed),
                r[1].load(Ordering::Relaxed) * 100 / n,
                r[2].load(Ordering::Relaxed) * 100 / n,
                d[0].load(Ordering::Relaxed) * 100 / n,
                d[1].load(Ordering::Relaxed) * 100 / n
            )
        })
        .collect();
    let cross: Vec<String> = (0..4)
        .map(|s| {
            let c = &CROSS_FRAME[s];
            let n = c[0].load(Ordering::Relaxed).max(1);
            format!("{} {}% ({}% with only the user data descriptors depend on)", names[s], c[1].load(Ordering::Relaxed) * 100 / n, c[2].load(Ordering::Relaxed) * 100 / n)
        })
        .collect();
    format!(
        "    preparations repeating the previous one: {}\n    preparations identical to one of the previous frame (inputs and bytes read): {}\n",
        parts.join(", "),
        cross.join(", ")
    )
}

pub fn reset_repeats() {
    for r in CROSS_FRAME.iter() {
        for c in r.iter() {
            c.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
    for r in REPEATS.iter() {
        for c in r.iter() {
            c.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
    for r in REPEATS_DEPS.iter() {
        for c in r.iter() {
            c.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

thread_local! {
    /// `format_resources` per plan.
    static LOCAL_FORMATS: std::cell::RefCell<super::fx::Map<u64, u64>> = std::cell::RefCell::new(super::fx::Map::default());
    /// `wide_formats` by plan key.
    static LOCAL_WIDE: std::cell::RefCell<super::fx::Map<u64, u64>> = std::cell::RefCell::new(super::fx::Map::default());
    /// `d3_resources` per plan.
    static LOCAL_DIM3: std::cell::RefCell<super::fx::Map<u64, u64>> = std::cell::RefCell::new(super::fx::Map::default());
    /// `d2_resources` per plan.
    static LOCAL_DIM2: std::cell::RefCell<super::fx::Map<u64, (u64, u64)>> = std::cell::RefCell::new(super::fx::Map::default());
}

/// The resources of `plan` whose V# format and swizzle the translation
/// reads (format loads and stores, typed buffer ones included; a bit per
/// resource, all past 64). Other buffers keep them out of their spec: one
/// translation whatever the title's descriptors hold there (and a spec a
/// shader object alone can give, `guess_compute_spec`).
///
/// (Until 2026-12-18 a program of more than 64 resources had every buffer marked. GTA VI's
/// deferred programs have 96 to 135: whatever the format bits of their raw buffers held, unwritten
/// tables' words included, keyed another 700k-word pipeline, up to 25 of one program in a run.)
fn format_resources(insts: &[rdna::Inst], plan: &Plan) -> u64 {
    let mut m = 0u64;
    for i in insts {
        let Some(n) = i.name() else { continue };
        let n = n.strip_prefix('t').unwrap_or(n);
        if n.starts_with("buffer_load_format_") || n.starts_with("buffer_store_format_") {
            if let Some(&(r, _)) = plan.inst_res.get(&i.pc) {
                m |= 1 << r.min(63);
            }
        }
    }
    m
}

/// Whether the format of buffer `i` is read, by `format_resources`' bits. Those past 62 share one:
/// of them the plan says which. (GTA VI's deferred programs read two of their resources past 100
/// so, and keyed every raw buffer past 62 by whatever its format bits held.)
fn reads_format(formats: u64, plan: &Plan, i: usize) -> bool {
    formats & (1 << i.min(63)) != 0 && (i < 63 || plan.resources.get(i).is_none_or(|r| r.formatted))
}

/// Learned resources keyed as a preparation keys them now (the store keeps
/// what dispatches had: typed buffers' formats, images' 2D or 3D): typed
/// buffers' formats of the table read at run time (`FORMAT_RT`; stored ones
/// too since 2026-11-18), and
/// 3D-addressed sampled images bound 2D or 3D `ImageDim::D3OrD2`. The
/// precompile, the compile bench and the guess report key them so.
pub(crate) fn key_learned(code: u64, insts: &[rdna::Inst], plan: &Plan, resources: &mut [ResSpec]) {
    key_learned_as(code, insts, plan, resources, formats_at_run_time(plan.resources.len(), odd_null()));
}

pub(crate) fn key_learned_spec(code: u64, insts: &[rdna::Inst], plan: &Plan, spec: &mut Spec) {
    key_learned(code, insts, plan, &mut spec.resources);
    let key = code ^ (spec.user_sgprs as u64) << 48 ^ (spec.user_base as u64) << 56 ^ plan_mode(code);
    key_table_spec(key, insts, plan, spec);
    if !image_dim_keys() { return; }
    for (r, resource) in spec.resources.iter_mut().enumerate() {
        if let ResSpec::Image { dim, .. } = resource {
            let Some(k) = image_binding_key(image_dim_key(key, insts, plan, r, spec.stage), Some(*dim)) else { continue; };
            *dim = image_key_dim(k, *dim);
        }
    }
}

pub(crate) fn table_policy_spec(spec: &mut Spec) {
    spec.tr_set = table_policy_set(spec.tr_set, table_dim_keys());
}

// The same normalization for exact graphics recipes; no compute-mode defaults or buffer
// format changes are applied to them.
fn key_table_spec(key: u64, insts: &[rdna::Inst], plan: &Plan, spec: &mut Spec) {
    table_policy_spec(spec);
    if dim_by_instructions() && table_dim_keys() {
        for (r, resource) in spec.resources.iter_mut().enumerate() {
            if plan.resources.get(r).is_some_and(|x| x.kind == ResKind::ImageTable && !x.written)
                && table_keyed(key, insts, plan, r).0 == Some(ImageDim::D2)
                && table_dim_kept(key, insts, plan, r) == ImageDim::D1
                && let ResSpec::Image { dim, .. } = resource {
                *dim = ImageDim::D2;
            }
        }
    }
    // (Versions learned from a table without a cube are led to the cubes' one.)
    if cube_tables() {
        for (r, resource) in spec.resources.iter_mut().enumerate() {
            if let ResSpec::Image { dim, .. } = resource
                && !matches!(dim, ImageDim::Cube | ImageDim::CubeArray)
                && plan.resources.get(r).is_some_and(|x| x.kind == ResKind::ImageTable && !x.written)
                && table_keyed(key, insts, plan, r).0 == Some(ImageDim::Cube) {
                *dim = ImageDim::Cube;
            }
        }
    }
}

/// `key_learned`; `many`: `formats_at_run_time`. Specs learned without it held whatever lay in the
/// slots: 1,320 of 1,898 of GTA VI's large programs (2026-12-27), whose pipelines were made again
/// in every run while its dispatches waited for a compile slot.
fn key_learned_as(code: u64, insts: &[rdna::Inst], plan: &Plan, resources: &mut [ResSpec], many: bool) {
    let d3 = d3_resources(insts, plan);
    let (only2d, only2da) = if dim_by_instructions() { d2_resources(insts, plan) } else { (0, 0) };
    let formats = format_resources(insts, plan);
    for (i, r) in resources.iter_mut().enumerate() {
        match *r {
            // (A raw buffer's format is not read: specs learned when it was kept.)
            ResSpec::Buffer { .. } if !reads_format(formats, plan, i) => *r = ResSpec::Buffer { format: 0, dst_sel: 0 },
            ResSpec::Buffer { format, .. } if many && decodes_at_run_time(format) => *r = ResSpec::Buffer { format: translate::FORMAT_RT, dst_sel: 0 },
            // (A program's one format kept, as preparations keep it:
            // `seed_formats` from its learned specs.)
            ResSpec::Buffer { format, dst_sel } if format != 0 && format != translate::FORMAT_RT && translate::rt_format_entry(format as u16) != 0 => {
                if !seeded_single(code, i, format, dst_sel) {
                    *r = ResSpec::Buffer { format: translate::FORMAT_RT, dst_sel: 0 };
                }
            }
            ResSpec::Image { dim: ImageDim::D2 | ImageDim::D3, class, depth, .. } if i < 64 && d3 & (1 << i) != 0 && plan.resources.get(i).is_some_and(|x| x.kind == ResKind::Image && !x.written) => {
                *r = ResSpec::Image { dim: ImageDim::D3OrD2, class, depth, order: 0 };
            }
            // (2D and 2D arrays by the instructions' dimension, `d2_resources`.)
            ResSpec::Image { dim: ImageDim::D2 | ImageDim::D2Array, class, depth, .. } if i < 64 && (only2d | only2da) & (1 << i) != 0 && plan.resources.get(i).is_some_and(|x| x.kind == ResKind::Image && !x.written) => {
                let dim = if only2da & (1 << i) != 0 { ImageDim::D2Array } else { ImageDim::D2 };
                *r = ResSpec::Image { dim, class, depth, order: 0 };
            }
            _ => {}
        }
    }
}

/// Whether a learned spec's images can be what the program's instructions address: a cube read by
/// cube or 2D-array instructions, 1D images by 1D ones. Stores written before 2026-12-17 hold specs
/// taken from reused descriptor tables (`compile::run_batched_rt`), and the driver's compiler
/// crashed on a program made for one.
///
/// Nor can a buffer whose format is read have one that does not exist: GTA VI's dispatches scanned
/// ahead of execution (`compile::run`) find their tables not written yet.
///
/// With `odd_null`, nor a sampled texture of a shape its instructions cannot address: preparations
/// bind none there.
pub(crate) fn learned_fits(insts: &[rdna::Inst], plan: &Plan, resources: &[ResSpec]) -> bool {
    if odd_null() && odd_image(insts, plan, resources).is_some_and(|(r, ..)| plan.resources.get(r).is_some_and(|x| !x.written)) {
        return false;
    }
    let formats = format_resources(insts, plan);
    let known = |f: u8| f == 0 || f == translate::FORMAT_RT || rdna::format::gfx10(f as u16).is_some();
    resources.iter().enumerate().all(|(i, r)| !matches!(r, ResSpec::Buffer { format, .. } if reads_format(formats, plan, i) && !known(*format))) && insts.iter().filter(|i| i.enc == rdna::Enc::Mimg).all(|i| {
        let Some(&(r, _)) = plan.inst_res.get(&i.pc) else { return true };
        match resources.get(r) {
            Some(ResSpec::Image { dim, .. }) if plan.resources.get(r).is_some_and(|x| x.kind == ResKind::Image) => dim_fits(i.mimg_dim(), *dim),
            _ => true,
        }
    })
}

/// Whether a graphics stage's buffers name a format that does not exist, or a swizzle without a
/// format or of reserved selectors: the bytes of a table nobody has written yet, read as V#s.
/// (Raw buffers are keyed without a format: `format_resources`.)
pub(crate) fn odd_formats(resources: &[ResSpec]) -> bool {
    resources.iter().any(|r| match *r {
        ResSpec::Buffer { format, .. } if format == translate::FORMAT_RT => false,
        ResSpec::Buffer { format: 0, dst_sel } => dst_sel != 0,
        ResSpec::Buffer { format, dst_sel } => rdna::format::gfx10(format as u16).is_none() || (0..4).any(|c| matches!(dst_sel >> (3 * c) & 7, 2 | 3)),
        _ => false,
    })
}

#[test]
fn unwritten_tables_name_odd_formats() {
    let b = |format, dst_sel| odd_formats(&[ResSpec::Buffer { format: 0, dst_sel: 0 }, ResSpec::Buffer { format, dst_sel }]);
    // Null V#s, formats and swizzles as titles bind them, and the format read at run time.
    assert!(!b(0, 0) && !b(77, 0xFAC) && !b(5, 516) && !b(64, 556) && !b(translate::FORMAT_RT, 0));
    // A swizzle without a format, a format past the table, a reserved selector.
    assert!(b(0, 32) && b(0, 2880) && b(127, 0xFAC) && b(77, 0o7624) && b(64, 193));
    assert!(!odd_formats(&[ResSpec::Global, ResSpec::Sampler]));
}

/// `learned_fits` of a compute stage prepared from registers scanned ahead.
pub(crate) fn scanned_fits(p: &Prepared, user_sgprs: u16) -> bool {
    stage_plan(p.addr, user_sgprs, 0).map_or(true, |(insts, plan, _)| {
        // (No format but a swizzle: no null V#, and none a title makes.)
        let odd = p.tr.spec.resources.iter().any(|r| matches!(r, ResSpec::Buffer { format: 0, dst_sel } if *dst_sel != 0));
        !odd && learned_fits(&insts, &plan, &p.tr.spec.resources)
    })
}

#[test]
fn scans_leave_formats_alone() {
    let code = 0x5CA4_0001;
    assert!(with_scanned(|| single_format(code, 0, 109, 568)), "nothing seen yet");
    assert!(single_format(code, 0, 20, 516), "the dispatch's is the first");
    assert!(!with_scanned(|| single_format(code, 0, 109, 568)));
    assert!(single_format(code, 0, 20, 516), "and stays the one");
    assert!(!single_format(code, 0, 5, 4) && !single_format(code, 0, 20, 516), "a dispatch's second one counts");
}

#[test]
fn raw_buffers_keep_no_format_past_64_resources() {
    use rdna::analysis::{analyze, Prov, Resource};
    // `buffer_load_dword` and `buffer_load_format_x` of two V#s in user data.
    let words = [0xe030_2000u32, 0x8000_0000, 0xe000_2000, 0x8001_0100, 0xbf81_0000];
    let insts = rdna::decode_program(&words).unwrap();
    let mut plan = analyze(&insts, 8, 0);
    assert!(plan.errors.is_empty() && plan.resources.len() == 2, "{:?}", plan.errors);
    assert_eq!(format_resources(&insts, &plan), 0b10);
    let more: Vec<Resource> = (0..70).map(|k| Resource { dwords: vec![Prov::Const(k)], ..plan.resources[0].clone() }).collect();
    plan.resources.extend(more);
    assert_eq!(format_resources(&insts, &plan), 0b10, "the same with 72 resources");
    let buffer = |format, dst_sel| ResSpec::Buffer { format, dst_sel };
    let mut keyed = vec![buffer(109, 568), buffer(0, 0)];
    key_learned(1, &insts, &plan, &mut keyed);
    assert_eq!(keyed, [buffer(0, 0), buffer(0, 0)]);
    // (Decoded at run time, whatever format it was learned with; the raw one still has none.)
    for (format, dst_sel) in [(20, 516), (0, 112), (112, 38), (translate::FORMAT_RT, 0)] {
        let mut keyed = vec![buffer(109, 568), buffer(format, dst_sel)];
        key_learned_as(1, &insts, &plan, &mut keyed, true);
        assert_eq!(keyed, [buffer(0, 0), buffer(translate::FORMAT_RT, 0)], "{format}");
    }
    assert!(learned_fits(&insts, &plan, &[buffer(109, 568), buffer(20, 516)]), "the raw one's is not read");
    assert!(!learned_fits(&insts, &plan, &[buffer(0, 0), buffer(109, 568)]), "no such format");
    assert_eq!((low_bit(63), low_bit(64), low_bit(120)), (1 << 63, 0, 0));
}

/// Reference switch for comparing the same captured frame with the unchanged path.
pub(crate) fn image_dim_keys() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_IMAGE_DIM_KEYS").ok().as_deref() != Some("0"))
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ImageDimKey {
    inst: u32,
    dim: ImageDim,
}

// One DIM for a slot is a view contract. Mixed-DIM, multisample and written slots keep
// their existing path; they cannot safely be reduced to one sampled view by this rule.
fn declared_image_dim(inst: u32, stage: Stage) -> Option<ImageDimKey> {
    let dim = match inst {
        0 => ImageDim::D1,
        1 => ImageDim::D2,
        2 if stage == Stage::Compute => ImageDim::D3OrD2,
        3 => ImageDim::Cube,
        4 => ImageDim::D1Array,
        5 => ImageDim::D2Array,
        _ => return None,
    };
    Some(ImageDimKey { inst, dim })
}

fn image_dim_masks(insts: &[rdna::Inst], plan: &Plan) -> Vec<u8> {
    let mut masks = vec![0u8; plan.resources.len()];
    let mut reads = vec![false; plan.resources.len()];
    for i in insts.iter().filter(|i| i.enc == rdna::Enc::Mimg) {
        if let Some(&(r, _)) = plan.inst_res.get(&i.pc) {
            if let Some(mask) = masks.get_mut(r) {
                *mask |= 1 << i.mimg_dim();
                let name = i.name().unwrap_or("");
                reads[r] |= name.starts_with("image_sample") || name.starts_with("image_gather") || name.starts_with("image_load");
            }
        }
    }
    for (mask, reads) in masks.iter_mut().zip(reads) {
        if !reads { *mask = 0; }
    }
    masks
}

pub(super) fn image_dim_key(key: u64, insts: &[rdna::Inst], plan: &Plan, r: usize, stage: Stage) -> Option<ImageDimKey> {
    if !(image_dim_keys() || image_dim_check()) || !dim_by_instructions() || plan.resources.get(r).is_none_or(|r| r.written || r.kind != ResKind::Image) { return None; }
    thread_local! {
        static DIMS: std::cell::RefCell<super::fx::Map<u64, Vec<u8>>> = std::cell::RefCell::new(Default::default());
    }
    let mask = DIMS.with(|d| {
        let mut d = d.borrow_mut();
        let masks = d.entry(key).or_insert_with(|| {
            image_dim_masks(insts, plan)
        });
        masks.get(r).copied().unwrap_or(0)
    });
    (mask.count_ones() == 1).then(|| mask.trailing_zeros()).and_then(|dim| declared_image_dim(dim, stage))
}

// Cube instructions can select a cube-array slice in the high face bits.
// Array instructions on a cube also retain cube filtering across face edges.
// Those are real distinctions; DIM alone cannot erase them.
pub(super) fn image_key_dim(key: ImageDimKey, bound: ImageDim) -> ImageDim {
    match (key.inst, bound) {
        (3, ImageDim::CubeArray) | (5, ImageDim::Cube | ImageDim::CubeArray) => bound,
        _ => key.dim,
    }
}

fn dim_fits_strict(inst: u32, dim: ImageDim) -> bool {
    use ImageDim::*;
    match dim {
        D1 | D1Array => matches!(inst, 0 | 4),
        D2 => matches!(inst, 1 | 2 | 5),
        D2Array => matches!(inst, 1 | 5),
        D3 | D3OrD2 => inst == 2,
        Cube | CubeArray => matches!(inst, 3 | 5),
        D2Msaa | D2MsaaArray => matches!(inst, 6 | 7),
    }
}

pub(super) fn image_null_shape(plan_key: u64, r: usize, inst: ImageDim, key: Option<ImageDimKey>, used: NumClass) -> Shape {
    let (dim, class) = null_shape(plan_key, r, inst, used);
    (key.map_or(dim, |k| k.dim), class)
}

pub(super) fn image_dim_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_IMAGE_DIM_CHECK").ok().as_deref() == Some("1"))
}

/// Kept only in a check build's prepared snapshot, never re-read from live guest memory.
#[derive(Clone)]
pub(super) struct ImageDimCheck {
    resource: usize,
    raw: Tsharp,
    inst: u32,
    was_bound: bool,
}

/// A descriptor previously admitted by the preparation, independently of the new DIM rule.
pub(super) fn legacy_image_bound(t: &Tsharp, facts: ImageFacts, picked: bool) -> bool {
    let Some(dim) = t.dim().filter(|_| t.has_address() && !t.is_fmask()) else { return false; };
    let format = super::images::vk_format(t.format).is_some();
    let shape = match facts.keyed {
        Some(_) => matches!(dim, ImageDim::D2 | ImageDim::D2Array),
        None => !no_texture_of(facts.dim, dim),
    };
    !(picked && !format || odd_null() && (!shape || !format))
}

// Unproved descriptor/instruction pairs retain their former binding and key.
// A DIM mismatch alone is no evidence that the program never samples the slot.
pub(super) fn image_binding_key(key: Option<ImageDimKey>, dim: Option<ImageDim>) -> Option<ImageDimKey> {
    key.filter(|k| image_dim_keys() && dim.is_none_or(|d| {
        // The full ODD_NULL path formerly rejected cubes under array DIM,
        // while lean preparations retained cube filtering. Keep each path's
        // former binding and key until this pair has its own output proof.
        dim_fits_strict(k.inst, d) && !(k.inst == 5 && matches!(d, ImageDim::Cube | ImageDim::CubeArray))
    }))
}

pub(super) fn keep_image_dim_check(checks: &mut Vec<ImageDimCheck>, resource: usize, raw: Tsharp, key: Option<ImageDimKey>, was_bound: bool) {
    if image_dim_check() {
        if let Some(key) = key { checks.push(ImageDimCheck { resource, raw, inst: key.inst, was_bound }); }
    }
}

/// On the actual dispatch path, including reused preparations. A zero count is only an
/// admission check; target pictures must separately match the reference path.
pub(crate) fn check_image_dims(p: &Prepared) {
    if !image_dim_check() { return; }
    let mut bad = 0;
    for c in &p.dim_checks {
        let none = matches!(p.resources.get(c.resource), Some(Resolved::Image(t)) if !t.has_address());
        let mismatch = c.raw.dim().is_some_and(|d| !dim_fits_strict(c.inst, d));
        if c.was_bound && mismatch {
            static SEEN: std::sync::OnceLock<parking_lot::Mutex<std::collections::HashSet<(u64, usize, u32, u32)>>> = std::sync::OnceLock::new();
            if SEEN.get_or_init(Default::default).lock().insert((p.code_hash, c.resource, c.inst, c.raw.ty)) {
                crate::warn!("image-dim check: program {:016x}, slot {}, DIM {}, T# type {}: had an address, was bound before, is none now = {}; proposed mismatch retained = {}", p.code_hash, c.resource, c.inst, c.raw.ty, none, !none);
            }
        }
        if c.was_bound && none {
            bad += 1;
            crate::warn!("image-dim check: cs {:#x}, slot {}, DIM {}, descriptor {:?}: bound before, now none (including descriptors rejected by DIM)", p.addr, c.resource, c.inst, c.raw.dim());
        }
    }
    crate::info!("image-dim check: cs {:#x}, code {:016x}, keyed {}, checked {}, bound as none although the DIM fits = {bad}", p.addr, p.code_hash, image_dim_keys(), p.dim_checks.len());
}

/// `learned_fits` for an instruction's DIM field.
fn dim_fits(inst: u32, dim: ImageDim) -> bool {
    dim_fits_legacy(inst, dim)
}

fn dim_fits_legacy(inst: u32, dim: ImageDim) -> bool {
    match dim {
        ImageDim::Cube | ImageDim::CubeArray => matches!(inst, 3 | 5),
        ImageDim::D2Msaa | ImageDim::D2MsaaArray => matches!(inst, 6 | 7),
        ImageDim::D1 | ImageDim::D1Array => matches!(inst, 0 | 4),
        _ => true,
    }
}

#[cfg(test)]
#[test]
fn declared_image_keys_cover_only_fitting_read_views() {
    use ImageDim::*;
    for (inst, key) in [(0, D1), (1, D2), (2, D3OrD2), (3, Cube), (4, D1Array), (5, D2Array)] {
        let declared = declared_image_dim(inst, Stage::Compute).unwrap();
        assert_eq!(declared.dim, key);
        assert!(dim_fits_strict(inst, declared.dim));
    }
    assert!(declared_image_dim(6, Stage::Compute).is_none());
    assert!(declared_image_dim(7, Stage::Compute).is_none());
    assert!(declared_image_dim(2, Stage::Fragment).is_none());
    for dim in [D1, D2, D3, D1Array, D2Array, D2Msaa, D2MsaaArray] {
        assert!(!dim_fits_strict(3, dim), "{dim:?} cannot serve cube coordinates");
    }
    assert!(dim_fits_strict(3, CubeArray));
    assert_eq!(image_key_dim(declared_image_dim(3, Stage::Compute).unwrap(), CubeArray), CubeArray);
    assert_eq!(image_key_dim(declared_image_dim(5, Stage::Compute).unwrap(), Cube), Cube);
    assert!(dim_fits_strict(5, Cube) && dim_fits_strict(5, CubeArray), "cube faces remain usable as an array");
    assert!(dim_fits_strict(0, D1Array) && dim_fits_strict(4, D1));
}

#[test]
fn unproved_dimension_pairs_retain_the_original_binding_key() {
    use ImageDim::*;
    for (inst, bound) in [(1, D3), (1, Cube), (0, D2), (3, D2Array)] {
        let key = declared_image_dim(inst, Stage::Compute).unwrap();
        assert!(!dim_fits_strict(inst, bound));
        assert!(image_binding_key(Some(key), Some(bound)).is_none(), "DIM {inst} with {bound:?} keeps its former path");
    }
    for bound in [Cube, CubeArray] {
        let array = declared_image_dim(5, Stage::Compute).unwrap();
        assert!(dim_fits_strict(5, bound), "a compatible pair still needs its former filtering");
        assert!(image_binding_key(Some(array), Some(bound)).is_none(), "DIM5 cube admission must keep its old full/lean path");
        let cube = declared_image_dim(3, Stage::Compute).unwrap();
        assert!(image_binding_key(Some(cube), Some(bound)).is_some());
        assert_eq!(image_key_dim(cube, bound), bound);
    }
    // Independently of DIM acceptance, the previous preparation admitted an addressed
    // 2D texture to a cube read. The audit must see it even though strict DIM rejects it.
    let mut t = Tsharp::decode(&[0; 8]);
    t.base = 0x10000;
    t.ty = 9;
    t.format = 77;
    let facts = ImageFacts { keyed: None, sampled: true, dim: Cube, mixed: false };
    assert!(legacy_image_bound(&t, facts, false));
    assert!(!dim_fits_strict(3, t.dim().unwrap()));
    t.base = 0;
    assert!(!legacy_image_bound(&t, facts, false));
}

#[test]
fn image_dim_masks_keep_high_slots_mixed_dims_and_queries_separate() {
    let code = [0xf09c_0108u32, 0x00c4_070c, 0xbf81_0000];
    let mut insts = rdna::decode_program(&code).unwrap();
    let mut plan = rdna::analysis::analyze(&insts, 28, 0);
    let resource = plan.inst_res[&0].0;
    let image = plan.resources[resource].clone();
    plan.resources.resize(72, image);
    plan.inst_res.insert(0, (70, None));
    let masks = image_dim_masks(&insts, &plan);
    assert_eq!(masks[70], 1 << 1);
    assert_eq!(masks[63], 0, "slots above 63 do not alias slot 63");
    let mut other = insts[0];
    other.pc = 12;
    other.w0 = (other.w0 & !(7 << 3)) | (3 << 3);
    insts.push(other);
    plan.inst_res.insert(12, (70, None));
    assert_eq!(image_dim_masks(&insts, &plan)[70], (1 << 1) | (1 << 3));
    insts.clear();
    assert!(image_dim_masks(&insts, &plan).iter().all(|&m| m == 0));
}

/// The first image bound as a kind its instructions cannot address sensibly (resource, DIM field,
/// kind): 2D instructions on a cube, 3D or 1D image, or 3D ones on anything but 3D and 2D.
fn odd_image(insts: &[rdna::Inst], plan: &Plan, resources: &[ResSpec]) -> Option<(usize, u32, ImageDim)> {
    insts.iter().filter(|i| i.enc == rdna::Enc::Mimg).find_map(|i| {
        let &(r, _) = plan.inst_res.get(&i.pc)?;
        let Some(ResSpec::Image { dim, .. }) = resources.get(r) else { return None };
        let inst = i.mimg_dim();
        let odd = match inst {
            1 | 5 => matches!(dim, ImageDim::D3 | ImageDim::D1 | ImageDim::D1Array) || inst == 1 && matches!(dim, ImageDim::Cube | ImageDim::CubeArray),
            2 => !matches!(dim, ImageDim::D3 | ImageDim::D2 | ImageDim::D3OrD2),
            _ => false,
        };
        odd.then_some((r, inst, *dim))
    })
}

#[test]
fn learned_images_fit_their_instructions() {
    assert!(dim_fits(3, ImageDim::Cube) && dim_fits(5, ImageDim::Cube), "a cube, and its faces as an array");
    assert!(!dim_fits(1, ImageDim::Cube), "2D coordinates name no face: the crash of 2026-12-17");
    assert!(!dim_fits(1, ImageDim::D1) && !dim_fits(2, ImageDim::D1Array));
    assert!(!dim_fits(1, ImageDim::CubeArray) && !dim_fits(1, ImageDim::D2MsaaArray) && dim_fits(7, ImageDim::D2MsaaArray));
    assert!(dim_fits(0, ImageDim::D1) && dim_fits(4, ImageDim::D1Array));
    assert!([ImageDim::D2, ImageDim::D2Array, ImageDim::D3].iter().all(|&d| (0..6).all(|i| dim_fits_legacy(i, d))), "unchanged reference path");
    assert!(!dim_fits_strict(3, ImageDim::D2) && !dim_fits_strict(3, ImageDim::D2Array));
    assert!(!dim_fits_strict(0, ImageDim::D2) && !dim_fits_strict(1, ImageDim::D3));
    assert!(dim_fits_strict(5, ImageDim::Cube) && dim_fits_strict(2, ImageDim::D2));
}

/// (The preparation's and the lean preparation's bit of resource `i` in these masks and
/// `d3_resources`'s: none past 64. They took resource 63's for all of those until 2026-12-18, so a
/// 2D array there was bound as its first layer wherever resource 63 was a 2D texture.)
fn low_bit(i: usize) -> u64 {
    if i < 64 { 1 << i } else { 0 }
}

/// The resources of `plan` its image instructions address only as 2D, and those they address
/// only as 2D arrays (their DIM fields; a bit per resource, none past 64). A program's
/// sampled or loaded image is keyed by that dimension whatever the T# binds of the two
/// (`dim_by_instructions`): the hardware reads a 2D texture's only slice for a 2D-array
/// address and an array's base slice for a 2D one, as a 1-layer array view and a 2D view of the
/// base slice do, so one translation serves both (2026-11-15 night: the fog scatter's resource
/// 11, 2D-array-addressed, came bound as 2D and as a 2D array: two keys, 1.1-2.0 s compiles). Every stage since
/// 2026-12-17: 103 pixel programs of Wolverine's first minutes differed from an earlier
/// translation in this alone.
pub(crate) fn d2_resources(insts: &[rdna::Inst], plan: &Plan) -> (u64, u64) {
    let (mut d2, mut d2a, mut other) = (0u64, 0u64, 0u64);
    for i in insts {
        if i.enc != rdna::Enc::Mimg {
            continue;
        }
        if let Some(&(r, _)) = plan.inst_res.get(&i.pc) {
            if r < 64 {
                match i.mimg_dim() {
                    1 => d2 |= 1 << r,
                    5 => d2a |= 1 << r,
                    _ => other |= 1 << r,
                }
            }
        }
    }
    (d2 & !d2a & !other, d2a & !d2 & !other)
}

/// Bytes bound from the base of a buffer whose length the GPU computes (`Resource::open`),
/// within the memory mapped there; accesses past them are dropped. DS_OPEN_BUFFER_KIB sets it.
fn open_bytes() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_OPEN_BUFFER_KIB").ok().and_then(|v| v.parse().ok()).unwrap_or(4096u32).clamp(4, 1 << 18) << 10)
}

/// Buffers whose length their program reads, longer than `open_bytes` by the words in memory:
/// [bound up to that length, of a length past `OPEN_MOST`] (status).
pub(crate) static OPEN_GROWN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The longest such buffer believed: memory not written yet may name any length.
const OPEN_MOST: u64 = 64 << 20;

/// The records buffer `i`, whose length the program reads itself (`Resource::open`), is bound with:
/// `open_bytes` of them, or its length by the words in memory now where that is more. GTA VI
/// refits trees of 5 and 6 MB: bound with 4 MiB, the end of their lists of triangles was never
/// written, and the program that walks those lists up to a mark on the last entry did not end.
/// (The words are no read of the stage's: work that still writes them is not waited for. They can
/// only make the binding longer.)
fn open_records(addr: u64, plan: &Plan, i: usize, user: &[u32], stride: u32) -> u32 {
    let least = open_bytes() / stride.max(1);
    let there = if super::tune::open_grow() { open_length_at(addr, plan, i, user).map_or(0, |l| l.0) } else { 0 };
    let n = grown_records(least, there, stride);
    if there > least {
        OPEN_GROWN[(n == least) as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    n
}

/// V#s bound with `OPEN_MOST` because their count, from a word of memory, was past belief (status).
pub(crate) static COUNT_CAPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// From this length on a V#'s count is looked at (`count_in_doubt`).
const COUNT_LOOK: u64 = 256 << 20;
/// No buffer whose V# a program builds itself is believed to be this long, whatever is mapped.
const COUNT_MOST: u64 = 1 << 30;

/// Whether `v` is so long that its count is looked at (`believed_count`). GTA VI's copy of a tree
/// takes its records from the header, (size - 0x100) / 16: of a header not written yet that is
/// 4 GiB less 256 bytes, and the mirror backed 2.1 GB of video memory for two such dispatches,
/// 0.4 s of one frame (v163k, v165h1, 2026-12-19).
#[inline]
pub(super) fn count_in_doubt(v: &Vsharp) -> bool {
    v.num_records as u64 * v.stride as u64 > COUNT_LOOK
}

/// Whether a buffer of `len` bytes from `base` can be one, `end` where the memory mapped
/// from its base on ends (looked for up to its own end): a real one lies inside its memory. (A header may hold any other word too: one
/// of those two dispatches named 2 GB, all of it mapped.)
fn length_possible(base: u64, len: u64, end: u64) -> bool {
    len < COUNT_MOST && base.saturating_add(len) <= end
}

#[cfg(test)]
#[test]
fn lengths_past_belief_are_looked_at() {
    let v = |num_records: u32, stride: u32| {
        let v = Vsharp::decode(&[0, stride << 16, num_records, 0]);
        assert_eq!((v.num_records, v.stride as u32), (num_records, stride));
        count_in_doubt(&v)
    };
    let tree = |size: u32| size.wrapping_sub(0x100) >> 4;
    assert!(v(tree(0), 16), "a header not written yet");
    assert!(!v(tree(6 << 20), 16) && !v(tree(200 << 20), 16));
    assert!(v(u32::MAX, 1) && v(u32::MAX, 88));
    assert!(!v(u32::MAX, 0), "a raw buffer's bytes: as before");
    let (base, end) = (0x10_9697_7000, 0x11_53a0_0000);
    assert!(length_possible(base, 300 << 20, end), "a large pool inside its memory keeps its length");
    assert!(!length_possible(base, 300 << 20, base + (299 << 20)), "past its memory");
    assert!(!length_possible(base, 0x7f81_0000, end), "2 GB of another word");
    assert!(!length_possible(base, 300 << 20, base));
}

/// The records of a V# (resource `i`) with a count in doubt: `OPEN_MOST`'s worth where the
/// program built the V# and took the count from memory, else as it is. GTA VI's ray tracing library
/// makes V#s whose stride it knows and whose count stands in a tree's header: with all ones there,
/// each reached to the end of the mapping, and the mirror backed 2 GB of video memory for it, again
/// each time it had been trimmed (v159a-c, 2026-12-19). A V# loaded whole, or with that count as a
/// constant (a compiler's pointer without bounds) or made of the draw's own words, keeps it.
/// `tune count_cap 0`: all do.
#[cold]
fn believed_count(addr: u64, plan: &Plan, i: usize, user: &[u32], v: &Vsharp) -> u32 {
    let whole = plan.blocks.get(i).copied().unwrap_or(false);
    let Some(count) = plan.resources[i].dwords.get(2).filter(|p| !whole && from_memory(p)) else { return v.num_records };
    if v.stride == 0 || !super::tune::count_cap() {
        return v.num_records;
    }
    let len = v.num_records as u64 * v.stride as u64;
    if len < COUNT_MOST && length_possible(v.base, len, crate::mem::readable_to(v.base, v.base.saturating_add(len))) {
        return v.num_records;
    }
    let nth = COUNT_CAPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // (Once per program and resource, whether the card still writes that word: then the count was
    // read too early. And each time it does, up to 40.)
    static TOLD: Mutex<Option<HashMap<(u64, usize), ()>>> = Mutex::new(None);
    static EARLY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    // (Looked at for the first 4096, then one in 64: later programs are still named.)
    if nth >= 4096 && nth % 64 != 0 {
        return (OPEN_MOST / v.stride as u64) as u32;
    }
    let first = TOLD.lock().get_or_insert_with(HashMap::new).insert((addr, i), ()).is_none();
    let early = EARLY.load(std::sync::atomic::Ordering::Relaxed) < 40;
    if first || early {
        let mut rd = Reader::new(addr);
        let now = rd.eval(count, user);
        let busy = rd.reads.iter().find_map(|&(a, n)| super::exec::pending_writes(a, n));
        if busy.is_some() {
            EARLY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else if !first {
            return (OPEN_MOST / v.stride as u64) as u32;
        }
        crate::info!(
            "shaders: program {addr:#x} resource {i} at {:#x}, stride {}: its count from memory is {:#x}, past belief (read again: {now:x?}, from {:x?}; {}): bound with {} MiB",
            v.base,
            v.stride,
            v.num_records,
            rd.reads.last(),
            busy.map_or("no submitted batch writes it, one being recorded may".to_string(), |s| format!("batch {s} still writes it")),
            OPEN_MOST >> 20
        );
    }
    (OPEN_MOST / v.stride as u64) as u32
}

/// Whether a word comes from memory: not from the program's constants and the draw's words alone.
fn from_memory(p: &Prov) -> bool {
    match p {
        Prov::Mem(..) => true,
        Prov::Expr(e) => {
            let mut mem = false;
            e.visit(&mut |leaf, ptr| mem |= ptr.is_some() || matches!(leaf, Some(Prov::Mem(..))));
            mem
        }
        _ => false,
    }
}

#[cfg(test)]
#[test]
fn only_counts_from_memory_are_doubted() {
    use rdna::analysis::{BinOp, Expr, Shared};
    let with = |p: Prov| {
        let c = Expr::Leaf(Prov::Const(2));
        Prov::Expr(Shared::new(Expr::Bin(BinOp::Shr, Shared::new(Expr::Leaf(p)), Shared::new(c))))
    };
    let count = || Prov::Mem(Ptr::Pair(4, 5, 0), 88);
    assert!(from_memory(&count()));
    assert!(from_memory(&with(count())));
    assert!(!from_memory(&Prov::Const(u32::MAX)));
    assert!(!from_memory(&Prov::User(2)));
    assert!(!from_memory(&with(Prov::User(2))));
}

/// `least` records, or `there` (by the words in memory) where that is more and to be believed.
fn grown_records(least: u32, there: u32, stride: u32) -> u32 {
    if there > least && there as u64 * stride.max(1) as u64 <= OPEN_MOST { there } else { least }
}

#[cfg(test)]
#[test]
fn a_buffer_longer_than_the_least_is_bound_whole() {
    // (The lists of GTA VI's two large trees, 8 bytes an entry.)
    assert_eq!(grown_records(524_288, 0x9a5a0, 8), 0x9a5a0);
    assert_eq!(grown_records(524_288, 0xc2b3e, 8), 0xc2b3e);
    // A short one, and a word not written yet.
    assert_eq!(grown_records(524_288, 270, 8), 524_288);
    assert_eq!(grown_records(524_288, 0xbe2d_8000, 8), 524_288);
    assert_eq!(grown_records(4 << 20, 64 << 20, 0), 64 << 20);
    assert_eq!(grown_records(4 << 20, (64 << 20) + 1, 0), 4 << 20);
}

/// Why the program of `plan` cannot run, if it cannot: what its analysis could not resolve, or a
/// write through a V# that is only known when the program runs (`Resource::runtime`).
///
/// Such writes go through the guest page table; the executor does not learn their range, so a
/// dispatch with one counts as unseen work (`writes_unbound`, `exec::unseen::COMPUTED`): no
/// barrier around it is skipped. Its pages are not marked as the GPU's: the store is made in guest
/// memory and in the mirror alike (`mem::access::both_copies`), so that whoever reads the page next
/// finds it. A tiled lighting pass that also sets a byte flag through a V# from a per-volume record
/// was black while it was refused, and a particle emitter, which takes slots with an atomic and
/// writes each emitter's particles through that emitter's V#, made none.
/// Refused is a program with atomics and a loop that does not count (`rdna::translate::loops_count`),
/// logged once with its address and counted (`RUNTIME_WRITES`): a ray-tracing library's bounding-box
/// refit (counts arrivals with atomics, walks up a tree other dispatches made) looped without end
/// and the device was lost (two titles). `DS_RUNTIME_BUFFER_WRITES`: 2 so (the default), 1 every
/// program, 0 none.
fn refused(plan: &Plan) -> Option<String> {
    static WRITES: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    refused_with(plan, *WRITES.get_or_init(|| std::env::var("DS_RUNTIME_BUFFER_WRITES").ok().and_then(|v| v.parse().ok()).unwrap_or(2)))
}

/// `refused` with `writes`, the value of `DS_RUNTIME_BUFFER_WRITES`.
fn refused_with(plan: &Plan, writes: u8) -> Option<String> {
    if !plan.errors.is_empty() {
        return Some(plan.errors.join("; "));
    }
    // `DS_PICKED_WRITES=1` (GTA VI): programs run that write a buffer whose V# they pick from a
    // list, through the first one only, the stores through any other dropped
    // (`Resource::picked`). Right where each draw has one such buffer; a dispatch whose jobs each
    // have their own would lose all but the first one's.
    static PICKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(i) = plan.resources.iter().position(|r| r.picked)
        && !*PICKED.get_or_init(|| std::env::var("DS_PICKED_WRITES").is_ok_and(|v| v == "1"))
    {
        return Some(format!("resource {i} is written through a descriptor picked from a list (DS_PICKED_WRITES)"));
    }
    // A program that calls functions and reads images only it knows (`ResKind::RuntimeImage`) stays
    // out: the first to run so took pointers out of registers that held vectors, and the card was
    // lost.
    if !plan.calls.is_empty() {
        let n = plan.resources.iter().filter(|r| r.kind == ResKind::RuntimeImage).count();
        if n > 0 {
            return Some(format!("{n} of its images are only known when the program runs, and it calls functions"));
        }
    }
    let i = plan.resources.iter().position(|r| r.runtime && r.written)?;
    let atomics = plan.resources.iter().any(|r| r.atomic);
    if writes == 1 || writes == 2 && (!atomics || plan.loops_count) {
        RUNTIME_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    }
    RUNTIME_WRITES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(format!("resource {i} is written through a descriptor only known when the program runs{}", if atomics { ", and the program uses atomics in a loop that does not count" } else { "" }))
}

/// Translations with writes through a V# only known when the program runs (`refused`): [run,
/// refused].
pub(crate) static RUNTIME_WRITES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(test)]
#[test]
fn a_runtime_written_buffer_refuses_its_program_unless_told() {
    use rdna::analysis::{Prov, ResKind, Resource, TableLayout};
    let res = |runtime: bool, written: bool, atomic: bool| Resource { kind: ResKind::Buffer, dwords: vec![Prov::Const(0); 4], written, read: !written || atomic, formatted: false, atomic, table: None, extent: None, layout: TableLayout::default(), dim: 0, runtime, open: false, picked: false };
    let mut plan = Plan::default();
    let runtime_writes = |p: &Plan| p.resources.iter().any(|r| r.runtime && r.written);
    plan.resources = vec![res(false, false, false), res(true, true, false)];
    assert!(runtime_writes(&plan));
    // A lighting pass's byte flag: refused with 0, run with 1 and 2.
    assert!(refused_with(&plan, 0).is_some_and(|w| !w.contains("atomics")));
    assert_eq!((refused_with(&plan, 1), refused_with(&plan, 2)), (None, None));
    // With an atomic anywhere in the program and a loop that does not count (a tree refit's arrivals): run with 1 alone.
    plan.resources.push(res(false, true, true));
    assert!([0, 2].iter().all(|&w| refused_with(&plan, w).is_some_and(|w| w.contains("atomics"))));
    assert_eq!(refused_with(&plan, 1), None);
    // An emitter's slot, in a loop over the emitters: run with 1 and 2.
    plan.loops_count = true;
    assert_eq!((refused_with(&plan, 1), refused_with(&plan, 2)), (None, None));
    assert!(refused_with(&plan, 0).is_some());
    // Read-only through such a V#: neither refused nor a write.
    plan.resources = vec![res(true, false, false)];
    assert!(!runtime_writes(&plan));
    assert_eq!(refused_with(&plan, 0), None);
}

/// An image table's key by its instructions (`dim_by_instructions`): the dimension when they
/// address it only as 1D, 2D or a 2D array, and whether they only sample it (then it is
/// declared float, and textures of integer formats read 0). GTA 6's bindless tables hold 2D
/// textures, 2D arrays, cubes and integer textures side by side; keyed by their first usable
/// entry, its 13-18K-instruction compute programs (600K+ SPIR-V words, 1-2 s each to compile)
/// came in a new translation nearly every launch and the stored pipelines never served
/// (2026-12-18). Cached per plan.
fn table_keyed(plan_key: u64, insts: &[rdna::Inst], plan: &Plan, r: usize) -> (Option<ImageDim>, bool) {
    thread_local! {
        static KEYED: std::cell::RefCell<HashMap<(u64, usize), (Option<ImageDim>, bool), std::hash::BuildHasherDefault<super::fx::FxHasher>>> = std::cell::RefCell::new(HashMap::default());
    }
    if !dim_by_instructions() {
        return (None, false);
    }
    if let Some(k) = KEYED.with(|m| m.borrow().get(&(plan_key, r)).copied()) {
        return k;
    }
    let (mut mask, mut sampled, mut any) = (0u8, true, false);
    for i in insts.iter().filter(|i| i.enc == rdna::Enc::Mimg) {
        if plan.inst_res.get(&i.pc).is_none_or(|&(x, _)| x != r) { continue; }
        any = true;
        mask |= 1 << i.mimg_dim();
        let n = i.name().unwrap_or("");
        sampled &= n.starts_with("image_sample") || n.starts_with("image_gather");
    }
    let resource = &plan.resources[r];
    let d1 = table_dim_keys() && resource.kind == ResKind::ImageTable && !resource.written && !mixed_image_table(plan, r);
    let cube = cube_tables() && any && sampled && resource.kind == ResKind::ImageTable && !resource.written && cubes_alone(mask);
    let k = (if cube { Some(ImageDim::Cube) } else { table_keyed_dim(mask, d1) }, any && sampled);
    KEYED.with(|m| m.borrow_mut().insert((plan_key, r), k));
    k
}

/// The additional 1D table rule has its own store policy switch. Other dimensions retain
/// their existing rule until their descriptor/view combinations have output proofs too.
fn table_dim_keys() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TABLE_DIM_KEYS").ok().as_deref() != Some("0"))
}

/// A table its program samples as cubes alone is keyed as cubes, and what is no cube in it is none
/// there, as it already is beside one cube (`DS_CUBE_TABLES=0`: the first other texture leads a
/// table without a cube, as before 2026-12-30). Each kind of texture was a translation of its own:
/// GTA VI's lighting program of 24,916 words (two such tables) was made 39 times in play in 30
/// starts, 2.1 s each, with everything behind it waiting. One pair of starts, 150 s of its boat:
/// seven such builds and five stops of 2.3 to 2.8 s without this, none with it, pictures alike.
/// A table without a cube reads 0 (`note_cube_table` names them). No bit in the key: the
/// dimension is the key's own.
fn cube_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_CUBE_TABLES").map_or(true, |v| v.trim() != "0"))
}

/// Whether instructions of these DIM fields (a bit each) are cubes' alone.
fn cubes_alone(mask: u8) -> bool {
    mask == 1 << 3
}

/// The dimension of a keyed table's view, led by an entry of dimension `first`: the key, but a
/// table of cube arrays keeps theirs (a cube instruction picks their slice).
fn keyed_table_view(key: ImageDim, first: ImageDim) -> ImageDim {
    if key == ImageDim::Cube { first } else { key }
}

/// Preparations of tables keyed as cubes that held textures and no cube.
static CUBE_TABLES_FLAT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts such a table, and names the first 16 of a program and slot.
fn note_cube_table(read: &[Option<Tsharp>], resource: usize, program: u64) {
    if read.iter().flatten().any(|t| matches!(t.dim(), Some(ImageDim::Cube | ImageDim::CubeArray))) { return; }
    let Some((entry, t)) = read.iter().enumerate().find_map(|(i, t)| t.as_ref().map(|t| (i, t))) else { return };
    CUBE_TABLES_FLAT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: Mutex<Vec<(u64, usize)>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock();
    if seen.len() < 16 && !seen.contains(&(program, resource)) {
        seen.push((program, resource));
        crate::info!("cube table without a cube: program {program:#x}, resource {resource}, {} entries, entry {entry} at {:#x}, {}x{}x{}, format {}, type {}: none there",
            read.len(), t.base, t.width, t.height, t.depth, t.format, t.ty);
    }
}

fn table_keyed_dim(mask: u8, d1: bool) -> Option<ImageDim> {
    match mask {
        1 if d1 => Some(ImageDim::D2),
        2 => Some(ImageDim::D2),
        32 => Some(ImageDim::D2Array),
        _ => None,
    }
}

static DIM0_TABLE_PREPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DIM0_TABLE_OTHER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DIM0_TABLE_EXAMPLES: Mutex<Vec<(u64, usize, u64, u32)>> = Mutex::new(Vec::new());
static DIM0_TABLE_EXAMPLES_FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn dim0_table_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    format!("    DIM0 tables keyed D2: {} preparations, {} entries of another shape seen (information only)\n",
        DIM0_TABLE_PREPS.load(Relaxed), DIM0_TABLE_OTHER.load(Relaxed))
}

fn note_dim0_table(read: &[Option<Tsharp>], resource: usize, program: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    DIM0_TABLE_PREPS.fetch_add(1, Relaxed);
    for (entry, t) in read.iter().enumerate().filter_map(|(i, t)| t.as_ref().map(|t| (i, t))) {
        if t.dim() == Some(ImageDim::D2) { continue; }
        DIM0_TABLE_OTHER.fetch_add(1, Relaxed);
        if DIM0_TABLE_EXAMPLES_FULL.load(Relaxed) { continue; }
        let record = {
            let mut examples = DIM0_TABLE_EXAMPLES.lock();
            let id = (program, resource, t.base, t.ty);
            let record = examples.len() < 8 && !examples.contains(&id);
            if record { examples.push(id); }
            if examples.len() >= 8 { DIM0_TABLE_EXAMPLES_FULL.store(true, Relaxed); }
            record
        };
        if record {
            crate::info!("DIM0 table shape: program {program:#x}, resource {resource}, entry {entry}, address {:#x}, {}x{}x{}, format {}, type {}, mapped at base {} (information only)",
                t.base, t.width, t.height, t.depth, t.format, t.ty, crate::mem::mapped(t.base, 1));
        }
    }
}

fn keyed_table_fits(key: ImageDim, bound: Option<ImageDim>, inst: ImageDim) -> bool {
    if inst == ImageDim::D1 && key == ImageDim::D2 {
        return matches!(bound, Some(ImageDim::D1 | ImageDim::D2));
    }
    match key {
        ImageDim::D1 => matches!(bound, Some(ImageDim::D1 | ImageDim::D1Array)),
        ImageDim::D2 | ImageDim::D2Array => matches!(bound, Some(ImageDim::D2 | ImageDim::D2Array)),
        ImageDim::Cube => matches!(bound, Some(ImageDim::Cube | ImageDim::CubeArray)),
        _ => false,
    }
}

thread_local! {
    static TABLE_DIMS: std::cell::RefCell<HashMap<(u64, usize), ImageDim, std::hash::BuildHasherDefault<super::fx::FxHasher>>> = std::cell::RefCell::new(HashMap::default());
}

/// `table_dim`, found once per plan and resource on a thread: it looks through the whole program.
fn table_dim_kept(plan_key: u64, insts: &[rdna::Inst], plan: &Plan, r: usize) -> ImageDim {
    if let Some(d) = table_dim_known(plan_key, r) {
        return d;
    }
    let d = table_dim(insts, plan, r);
    TABLE_DIMS.with(|m| m.borrow_mut().insert((plan_key, r), d));
    d
}

/// What `table_dim_kept` found before on this thread.
fn table_dim_known(plan_key: u64, r: usize) -> Option<ImageDim> {
    TABLE_DIMS.with(|m| m.borrow().get(&(plan_key, r)).copied())
}

/// `DS_ODD_NULL=1` (GTA VI): descriptors that cannot be what the program means do not make
/// variants of it. Its material programs load every descriptor a material may have, at places that
/// hold other data for most materials, and use those the material has. Each random format and type
/// was a variant of its own: 322 programs of up to 14,000 instructions learned 2,050 new variants in
/// one run, at 1 to 7 s each, and draws and dispatches waited for them. With it a sampled texture of
/// a shape its instructions cannot address, or of no format, is bound as none (`no_texture_of`,
/// `table_keyed`; integer textures are left alone: gathers read stencil and masks so), and
/// compute programs of `MANY_RESOURCES` decode their buffers' formats as they run.
fn odd_null() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_ODD_NULL").is_ok_and(|v| v == "1"))
}
const MANY_RESOURCES: usize = 32;

/// Whether a compute program of `resources` resources decodes its buffers' formats as it runs
/// (`odd`: `odd_null`), whatever its V#s hold. Asked by the full preparation and the lean one: with
/// different answers the lean one would never find the translation.
fn formats_at_run_time(resources: usize, odd: bool) -> bool {
    odd && resources >= MANY_RESOURCES
}

/// Whether the run-time decoder takes `format`. Format 0 and those past 77, images' alone, have no
/// entry in its table: they read 0.
fn decodes_at_run_time(format: u8) -> bool {
    format == 0 || format > 77 || translate::rt_format_entry(format as u16) != 0
}

#[cfg(test)]
#[test]
fn junk_formats_of_large_programs_make_no_variants() {
    assert!(formats_at_run_time(32, true) && !formats_at_run_time(31, true) && !formats_at_run_time(140, false));
    // (Those GTA VI's slots held, the real ones and what lay there before them.)
    for f in [5, 11, 13, 20, 0, 80, 112, 116, 127] {
        assert!(decodes_at_run_time(f), "{f}");
    }
}
/// Textures bound as none by `odd_null`.
pub static ODD_NULLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether instructions that address `inst` cannot mean a texture of dimension `t`. (2D and its
/// arrays, cubes and their arrays, and 2D for 3D are combinations titles use. `table_dim` gives
/// 2D for multisampled instructions too.)
fn no_texture_of(inst: ImageDim, t: ImageDim) -> bool {
    use ImageDim::*;
    match inst {
        D2 | D2Array | Cube | CubeArray => matches!(t, D1 | D1Array | D3),
        D3 | D3OrD2 => matches!(t, D1 | D1Array | D2Msaa | D2MsaaArray),
        _ => false,
    }
}

/// Whether instructions that address `inst` address a texture of dimension `t` as it is: cubes by
/// cubes, 3D by 3D, the flat ones by each other.
fn addressable(inst: ImageDim, t: ImageDim) -> bool {
    use ImageDim::*;
    let kind = |d: ImageDim| match d {
        Cube | CubeArray => 3,
        D3 | D3OrD2 => 2,
        _ => 1,
    };
    kind(inst) == kind(t)
}

/// A table of cubes whose first record is a 2D placeholder (RE Requiem's reflection probes: what an
/// empty probe names): the cubes are bound and the placeholder is none, for a program that samples
/// cubes. One that samples 2D textures gets the placeholder, and a table with none of the
/// instructions' kind is led by its first texture.
#[test]
fn a_placeholder_does_not_lead_a_table_of_cubes() {
    let flat = Tsharp::decode(&[0x2214_c000, 0x0380_0000, 0, 0x9090_0fac, 0, 0x0070_0000, 0, 0]);
    let cube = Tsharp::decode(&[0x23f4_4980, 0xcb30_0000, 0x003f_c03f, 0xb054_03ac, 5, 0x0070_0040, 0, 0]);
    assert_eq!((flat.dim(), cube.dim()), (Some(ImageDim::D2), Some(ImageDim::Cube)));
    let run = |read: &[Option<Tsharp>], inst, stop| {
        let facts = ImageFacts { keyed: None, sampled: true, dim: inst, mixed: false };
        let (e, first) = table_picks_of(read.to_vec(), 0, facts, stop);
        (e.iter().map(|t| t.map(|t| t.base)).collect::<Vec<_>>(), first.map(|f| f.0))
    };
    let (f, c) = (Some(flat), Some(cube));
    let (fb, cb) = (Some(flat.base), Some(cube.base));
    assert_eq!(run(&[f, c, None, c], ImageDim::Cube, false), (vec![None, cb, None, cb], Some(ImageDim::Cube)));
    assert_eq!(run(&[f, c, c], ImageDim::D2, false), (vec![fb, None, None], Some(ImageDim::D2)));
    assert_eq!(run(&[f, f], ImageDim::Cube, false), (vec![fb, fb], Some(ImageDim::D2)));
    assert_eq!(run(&[c, c, f, c], ImageDim::Cube, true), (vec![cb, cb], Some(ImageDim::Cube)));
}

#[test]
fn shapes_no_instruction_means() {
    use ImageDim::*;
    assert!(no_texture_of(D2, D1Array) && no_texture_of(D2Array, D3) && no_texture_of(D3, D2MsaaArray));
    assert!(!no_texture_of(D2, D2Array) && !no_texture_of(D3, D2) && !no_texture_of(Cube, D2Array) && !no_texture_of(D1, D1) && !no_texture_of(D2, D2Msaa));
}

/// The dimension the image instructions of resource `r` address (their DIM field), for an image
/// table that has no T# to take it from.
fn table_dim(insts: &[rdna::Inst], plan: &Plan, r: usize) -> ImageDim {
    inst_dim(insts.iter().filter(|i| i.enc == rdna::Enc::Mimg).find(|i| plan.inst_res.get(&i.pc).is_some_and(|&(x, _)| x == r)).map(|i| i.mimg_dim()))
}

/// The dimension of an image instruction's DIM field (None: no instruction).
fn inst_dim(dim: Option<u32>) -> ImageDim {
    match dim {
        Some(0) => ImageDim::D1,
        Some(2) => ImageDim::D3,
        Some(3) => ImageDim::Cube,
        Some(4) => ImageDim::D1Array,
        Some(5) => ImageDim::D2Array,
        _ => ImageDim::D2,
    }
}

/// Whether images bound as 2D or 2D arrays are keyed by their instructions'
/// dimension (`d2_resources`; `DS_IMG_DIM_INST=0`: by the T#'s type, as before 2026-11-15).
pub(crate) fn dim_by_instructions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_IMG_DIM_INST").ok().as_deref() != Some("0"))
}

/// The resources of `plan` its image instructions address as 3D (their DIM
/// field; a bit per resource, none past 64): sampled ones bound with a 2D or
/// 3D texture are `ImageDim::D3OrD2`.
pub(crate) fn d3_resources(insts: &[rdna::Inst], plan: &Plan) -> u64 {
    let mut m = 0u64;
    for i in insts {
        if i.enc == rdna::Enc::Mimg && i.mimg_dim() == 2 {
            if let Some(&(r, _)) = plan.inst_res.get(&i.pc) {
                if r < 64 {
                    m |= 1 << r;
                }
            }
        }
    }
    m
}

/// A translation being made: whether it is done, and the thread making it when that one runs at
/// the lowest priority (raised by who waits, as for pipelines: `exec::PipeFlight`).
struct Flight {
    done: Mutex<bool>,
    cv: parking_lot::Condvar,
    owner: Option<isize>,
}

type Flights = Mutex<Option<HashMap<(u64, u64), Arc<Flight>>>>;

/// Ends a flight, also when its translation panics.
struct Landing<'a>(&'a Flights, (u64, u64), Arc<Flight>);

impl Drop for Landing<'_> {
    fn drop(&mut self) {
        if let Some(m) = self.0.lock().as_mut() {
            m.remove(&self.1);
        }
        *self.2.done.lock() = true;
        self.2.cv.notify_all();
    }
}

/// `have` if it finds one, else `make`; of threads that come for one `key` at a time, the first
/// makes it and the others wait for it. Whoever waited longer than `patience`, or finds nothing
/// after it, makes its own: the wait can cost time, never a deadlock.
fn once_at_a_time<T>(flights: &Flights, key: (u64, u64), patience: std::time::Duration, have: impl Fn() -> Option<T>, make: impl FnOnce() -> T) -> T {
    let (mine, flight) = {
        let mut g = flights.lock();
        match g.get_or_insert_with(HashMap::new).entry(key) {
            std::collections::hash_map::Entry::Occupied(f) => (false, f.get().clone()),
            std::collections::hash_map::Entry::Vacant(v) => {
                let f = Arc::new(Flight { done: Mutex::new(false), cv: parking_lot::Condvar::new(), owner: super::precompile::boostable_thread() });
                (true, v.insert(f).clone())
            }
        }
    };
    let _landing = if mine {
        Some(Landing(flights, key, flight))
    } else {
        if let Some(h) = flight.owner {
            super::precompile::boost(h);
        }
        let until = std::time::Instant::now() + patience;
        let mut done = flight.done.lock();
        while !*done && !flight.cv.wait_until(&mut done, until).timed_out() {}
        None
    };
    // (The first one too: another may have landed just before it looked.)
    have().unwrap_or_else(make)
}

/// `once_at_a_time` for a translation made ahead: `guard` (the preparation's, for the same program
/// and spec) is taken before the flight, never within it. The other preparations hold their guard
/// while they come for the translation: with the flight taken first, one waited for the guard
/// inside its flight, the guard's holder for that flight, and the graphics thread with them, until
/// `patience` ran out: the picture stood still for 2.0 s (2026-12-30, several games).
fn kept_once<T>(
    flights: &Flights,
    key: (u64, u64),
    patience: std::time::Duration,
    guard: Option<impl FnOnce(&mut dyn FnMut() -> Result<T, String>) -> Result<T, String>>,
    have: impl Fn() -> Option<Result<T, String>>,
    make: impl Fn() -> Result<T, String>,
) -> Result<T, String> {
    match guard {
        // (Nothing is noted for one that is there already.)
        Some(guard) => have().unwrap_or_else(|| guard(&mut || once_at_a_time(flights, key, patience, &have, &make))),
        None => once_at_a_time(flights, key, patience, have, make),
    }
}

#[cfg(test)]
mod flight_tests {
    use super::*;

    /// A worker that made its guard's entry its own and comes for the translation, one that comes
    /// for the translation and needs that guard, and the graphics thread: none waits for `patience`.
    #[test]
    fn a_guarded_translation_never_waits_for_its_guards_holder() {
        use crate::gpu::precompile::shared::guard::{Attempt, Guard, Journal};
        struct Nowhere;
        impl Journal for Nowhere {
            fn states(&self) -> std::io::Result<HashMap<u64, Attempt>> {
                Ok(HashMap::new())
            }
            fn note(&self, _: u64, _: Attempt, _: bool) -> std::io::Result<()> {
                Ok(())
            }
        }
        let (guard, flights, kept, made) = (Guard::new(Nowhere).unwrap(), Flights::new(None), Mutex::new(None), AtomicU32::new(0));
        let patience = Duration::from_secs(20);
        let have = || kept.lock().map(Ok);
        let make = || {
            made.fetch_add(1, Ordering::Relaxed);
            *kept.lock() = Some(7);
            Ok(7)
        };
        let guarded = |work: &mut dyn FnMut() -> Result<u32, String>| guard.run(5, work, |r| r.is_ok()).unwrap();
        let none = || None::<fn(&mut dyn FnMut() -> Result<u32, String>) -> Result<u32, String>>;
        let (started, holds) = std::sync::mpsc::channel();
        let t = std::time::Instant::now();
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut work = || {
                    started.send(()).unwrap();
                    std::thread::sleep(Duration::from_millis(300));
                    kept_once(&flights, (1, 2), patience, none(), have, make)
                };
                assert_eq!(guarded(&mut work), Ok(7));
            });
            holds.recv().unwrap();
            s.spawn(|| assert_eq!(kept_once(&flights, (1, 2), patience, Some(guarded), have, make), Ok(7)));
            std::thread::sleep(Duration::from_millis(100));
            s.spawn(|| assert_eq!(kept_once(&flights, (1, 2), patience, none(), have, make), Ok(7)));
        });
        assert!(t.elapsed() < patience / 2, "{:?}", t.elapsed());
        assert_eq!(made.load(Ordering::Relaxed), 1);
    }
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Duration;

    #[test]
    fn threads_that_come_together_make_one() {
        let (flights, kept, made) = (Flights::new(None), Mutex::new(None), AtomicU32::new(0));
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    let v = once_at_a_time(&flights, (1, 2), Duration::from_secs(60), || *kept.lock(), || {
                        std::thread::sleep(Duration::from_millis(30));
                        made.fetch_add(1, Ordering::Relaxed);
                        *kept.lock() = Some(7);
                        7
                    });
                    assert_eq!(v, 7);
                });
            }
        });
        assert_eq!(made.load(Ordering::Relaxed), 1);
        assert!(flights.lock().as_ref().unwrap().is_empty());
    }

    #[test]
    fn a_waiter_makes_its_own_after_a_panic_or_too_long() {
        let flights = Flights::new(None);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| once_at_a_time(&flights, (1, 2), Duration::ZERO, || None::<u32>, || panic!("expected by the test"))));
        assert!(r.is_err() && flights.lock().as_ref().unwrap().is_empty());
        // One within its own making, as a stuck one would look to it.
        let v = once_at_a_time(&flights, (1, 2), Duration::ZERO, || None, || 1 + once_at_a_time(&flights, (1, 2), Duration::from_millis(1), || None, || 1));
        assert_eq!(v, 2);
    }
}

/// Translates `insts` (`translate_now`), or takes the translation another thread is making of the
/// same program and spec: the recording threads and the compile workers came for one program at
/// once and each translated it (12 of the 82 slow ones of a new track's first lap, 2026-12-17).
fn translate_kept(addr: u64, insts: &[rdna::Inst], plan: &Arc<Plan>, plan_key: u64, spec_hash: u64, spec: &Spec, key_spec: Spec) -> Result<Arc<Translated>, String> {
    let _waits = super::shaderpause::recording_waits();
    static FLIGHTS: Flights = Mutex::new(None);
    /// Why a translation failed: it goes by the program and its spec alone, so it fails again. Made
    /// anew at every draw, one unsupported vertex program took the graphics thread 0.5-1 s of each
    /// frame (Wolverine, 2026-12-17).
    static FAILED: Mutex<Option<HashMap<(u64, u64), Arc<str>>>> = Mutex::new(None);
    let key = (plan_key, spec_hash);
    let guard = super::precompile::shared::guard::is_speculating();
    kept_once(
        &FLIGHTS,
        key,
        std::time::Duration::from_secs(2),
        guard.then_some(|work: &mut dyn FnMut() -> Result<Arc<Translated>, String>| super::precompile::shared::guard::build(plan_key ^ spec_hash.rotate_left(1), work)),
        || {
            if let Some(t) = TRANSLATIONS.lock().as_ref().and_then(|m| m.get(&key).cloned()) {
                return Some(Ok(t));
            }
            FAILED.lock().as_ref().and_then(|m| m.get(&key)).map(|e| Err(e.to_string()))
        },
        || {
            translate_now(addr, insts, plan, plan_key, spec_hash, spec, key_spec.clone()).inspect_err(|e| {
                // (Saved to be looked at: what it draws is missing.)
                let _ = super::capture::save_program(addr);
                FAILED.lock().get_or_insert_with(HashMap::new).insert(key, e.as_str().into());
            })
        },
    )
}

/// The shape a texture slot is declared with: dimension and number class.
type Shape = (ImageDim, NumClass);

/// The shapes of the textures programs were translated for, by (plan key, resource), where it is
/// not the one a slot without a texture has by itself (its instructions' dimension, Float): the
/// first met, in any run (`precompile::keep_shape`).
static SHAPES: Mutex<Option<HashMap<(u64, usize), Shape>>> = Mutex::new(None);
/// Raised after each entry added to `SHAPES`: threads look in a copy of their own, made again when
/// it moved (most draws have empty slots, and one lock would be all recording threads').
static SHAPES_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether an empty slot keeps the dimension too (`DS_NULL_SHAPE=0`: the class alone).
fn null_shape_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NULL_SHAPE").map_or(true, |v| v.trim() != "0"))
}

/// What an empty slot whose instructions address `inst` is to keep of a texture of shape `had`;
/// None: nothing but what it has by itself. The dimension only where the empty view is bound as
/// any other (not cubes, read by faces, nor `D3OrD2`, two variables picked by the T#'s type).
fn kept_shape(inst: ImageDim, used: NumClass, had: Shape, dims: bool) -> Option<Shape> {
    use ImageDim::*;
    let dim = if dims && matches!(had.0, D1 | D2 | D3 | D1Array | D2Array) && !matches!(inst, Cube | CubeArray) { had.0 } else { inst };
    Some((dim, had.1)).filter(|k| *k != (inst, used))
}

/// The choices of earlier runs (`precompile::stored_shapes`), before the first is asked or made.
/// (Not with the class alone, `DS_NULL_SHAPE=0`: theirs have dimensions.)
fn load_shapes() {
    static DONE: std::sync::Once = std::sync::Once::new();
    DONE.call_once(|| {
        let m = if null_shape_on() { super::precompile::stored_shapes() } else { HashMap::new() };
        if !m.is_empty() {
            *SHAPES.lock() = Some(m);
            SHAPES_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    });
}

fn note_shape(plan_key: u64, r: usize, shape: Shape) {
    load_shapes();
    let mut g = SHAPES.lock();
    if let std::collections::hash_map::Entry::Vacant(v) = g.get_or_insert_with(HashMap::new).entry((plan_key, r)) {
        v.insert(shape);
        if null_shape_on() {
            super::precompile::keep_shape(plan_key, r, shape);
        }
        SHAPES_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

fn note_shapes(plan_key: u64, insts: &[rdna::Inst], plan: &Plan, spec: &Spec) {
    // (Each resource's first image instruction, as `table_dim` takes it, in one pass.)
    let mut dims: HashMap<usize, ImageDim> = HashMap::new();
    for i in insts.iter().filter(|i| i.enc == rdna::Enc::Mimg) {
        if let Some(&(r, _)) = plan.inst_res.get(&i.pc) {
            dims.entry(r).or_insert_with(|| inst_dim(Some(i.mimg_dim())));
        }
    }
    for (i, (r, s)) in plan.resources.iter().zip(&spec.resources).enumerate() {
        if let (ResKind::Image, false, ResSpec::Image { dim, class, .. }) = (r.kind, r.written, s) {
            let inst = dims.get(&i).copied().unwrap_or(inst_dim(None));
            if let Some(k) = kept_shape(inst, null_class(spec.stage, plan_key, insts, plan, i), (*dim, *class), null_shape_on()) {
                note_shape(plan_key, i, k);
            }
        }
    }
}

/// The class an empty image slot has by itself: by its program's use (compute stages;
/// `DS_NULL_CLASS=0`: Float, as before 2026-12-29).
fn null_class(stage: Stage, plan_key: u64, insts: &[rdna::Inst], plan: &Plan, r: usize) -> NumClass {
    if stage == Stage::Compute { null_class_of(uses(plan_key, insts, plan).get(r)) } else { NumClass::Float }
}

/// `null_class` of a compute program's resource; None: another stage's.
pub(super) fn null_class_of(u: Option<&Use>) -> NumClass {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    u.filter(|_| *ON.get_or_init(|| std::env::var("DS_NULL_CLASS").map_or(true, |v| v.trim() != "0"))).map_or(NumClass::Float, |u| u.class)
}

/// The shape a read image without a texture is declared with, its instructions addressing `inst`:
/// that of the texture the program had there before, as any reads 0 from none. (Float always, GTA
/// VI's ray programs of 900,000 words were made twice, for one slot that was Uint at first and
/// Float later (its texture gone, it seems; not seen itself). 84 programs were made again in a first
/// start's load, 225 s of compiling: 20261219-044903. The dimension since 2026-12-19: after 50
/// minutes of play its 316 programs of 10,000 words or more had 1,307 variants, 2D against 1D, 3D or
/// 2D array in ~250 slots; by the stored keys 842 with the class kept, 650 with both.)
/// Before any texture was there: `used`, the class its program's use of the words names
/// (`null_class`; it reads 0 in each).
fn null_shape(plan_key: u64, r: usize, inst: ImageDim, used: NumClass) -> Shape {
    thread_local! {
        static MINE: std::cell::RefCell<(u64, HashMap<(u64, usize), Shape>)> = std::cell::RefCell::new((0, HashMap::new()));
    }
    let mut now = SHAPES_GEN.load(std::sync::atomic::Ordering::Acquire);
    if now == 0 {
        load_shapes();
        now = SHAPES_GEN.load(std::sync::atomic::Ordering::Acquire);
    }
    if now == 0 {
        return (inst, used);
    }
    MINE.with(|m| {
        let mut m = m.borrow_mut();
        if m.0 != now {
            *m = (now, SHAPES.lock().clone().unwrap_or_default());
        }
        m.1.get(&(plan_key, r)).copied().unwrap_or((inst, used))
    })
}

#[cfg(test)]
#[test]
fn a_slot_without_a_texture_keeps_its_shape() {
    use ImageDim::*;
    use NumClass::*;
    let key = 0x7e57_c1a5_5e5e_0001;
    assert_eq!(null_shape(key, 3, D2, Float), (D2, Float));
    note_shape(key, 3, (D2, Uint));
    note_shape(key, 3, (D2, Sint));
    note_shape(key, 5, (D2, Float));
    assert_eq!((null_shape(key, 3, D2, Float), null_shape(key, 4, D2, Float), null_shape(key + 1, 3, D3, Float)), ((D2, Uint), (D2, Float), (D3, Float)));
    assert_eq!(null_shape(key, 5, D3, Float), (D2, Float), "a 2D texture where the instructions say 3D");
    assert_eq!(kept_shape(D2, Float, (D2, Float), true), None, "as it is by itself");
    assert_eq!(kept_shape(D1, Float, (D2, Float), true), Some((D2, Float)));
    assert_eq!(kept_shape(D1, Float, (D2, Float), false), None);
    assert_eq!(kept_shape(D3, Float, (D2Array, Sint), false), Some((D3, Sint)));
    assert_eq!(kept_shape(D3, Float, (D3OrD2, Float), true), None, "its empty view is picked by the T#'s type");
    assert_eq!(kept_shape(D3, Float, (D3OrD2, Sint), true), Some((D3, Sint)));
    assert_eq!(kept_shape(D2, Float, (Cube, Float), true), None);
    assert_eq!(kept_shape(Cube, Float, (D2, Float), true), None);
    // (By itself what its words are used as; a texture of another class is kept all the same.)
    assert_eq!((null_shape(key, 4, D2, Uint), null_shape(key, 3, D2, Float)), ((D2, Uint), (D2, Uint)));
    assert_eq!((kept_shape(D2, Uint, (D2, Uint), true), kept_shape(D2, Uint, (D2, Float), true)), (None, Some((D2, Float))));
}

/// Translates `insts` (planned as `plan`) for `spec` and keeps the
/// translation under (plan_key, spec_hash) for `key_spec` (the spec it is
/// kept for: the code base left out).
fn translate_now(addr: u64, insts: &[rdna::Inst], plan: &Arc<Plan>, plan_key: u64, spec_hash: u64, spec: &Spec, key_spec: Spec) -> Result<Arc<Translated>, String> {
    note_shapes(plan_key, insts, plan, spec);
    let t0 = std::time::Instant::now();
    // (Kept across runs: `gpu::trcache`.)
    // (Not for a plan with run-time images or samplers: the store never holds one with them, and one
    // kept while they were off, a default sampler in their place, has the same key.)
    let heap = has_runtime_heaps(plan, spec);
    let mut how = if heap { "anew, as at every start: no store holds run-time images" } else { "anew" };
    let out = match (!heap).then(|| super::trcache::load(plan_key, spec_hash)).flatten() {
        Some(o) => {
            how = "from the store";
            if super::trcache::verify() {
                match translate::translate(insts, plan, spec) {
                    Ok(fresh) => super::trcache::note_verify(&o, &fresh, || format!("{:?} shader {addr:#x} (spec {spec_hash:016x})", spec.stage)),
                    Err(e) => crate::warn!("translation store: {:?} shader {addr:#x} no longer translates ({e})", spec.stage),
                }
            }
            let mut o = o;
            (o.sampler_images, o.lod_free) = translate::sampled_images(insts, plan);
            o.hook_loads = if o.guest_reads { translate::hook_loads(insts, plan) } else { Vec::new() };
            o
        }
        None => {
            let o = translate::translate(insts, plan, spec).map_err(|e| format!("{:?} shader {addr:#x}: {e}", spec.stage))?;
            super::trcache::store(plan_key, spec_hash, &o);
            o
        }
    };
    super::hitch::note_since(super::hitch::Kind::Translate, t0, || format!("{:?} {addr:#x} ({how})", spec.stage));
    let ms = t0.elapsed().as_millis();
    if ms >= 100 {
        crate::info!("{:?} shader {addr:#x}: translated ({how}) in {ms} ms ({} instructions, {} SPIR-V words)", spec.stage, insts.len(), out.spirv.len());
    }
    // Diagnosis (`DS_TRANSLATE_STATS=1`): every translation's size and the
    // spec's lane model, for a census of the costliest programs; 2 also
    // saves each program and its SPIR-V into the run directory's shaders/.
    static STATS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let stats = *STATS.get_or_init(|| std::env::var("DS_TRANSLATE_STATS").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    if stats >= 2 {
        // (The SPIR-V also for programs no shader object holds: run-dispatch tests.)
        let _ = super::capture::save_program(addr);
        if let Some(dir) = crate::run_dir() {
            let bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::create_dir_all(dir.join("shaders"));
            let _ = std::fs::write(dir.join("shaders").join(format!("{addr:012x}-{spec_hash:016x}.spv")), bytes);
        }
    }
    // (A program's further specs: which fields split its pipelines, against the closest before.)
    // (A large one always: one made again for a small difference is seconds of compiling.)
    if stats >= 1 || out.spirv.len() >= BIG_SPIRV_WORDS {
        static SEEN: Mutex<Option<HashMap<u64, Vec<Spec>>>> = Mutex::new(None);
        let mut g = SEEN.lock();
        let before = g.get_or_insert_with(HashMap::new).entry(plan_key).or_default();
        if let Some(d) = before.iter().map(|b| super::exec::spec_diff(b, &key_spec)).min_by_key(|d| d.len()) {
            crate::info!("translate stats: {:?} shader {addr:#x}: spec {} ({d})", spec.stage, before.len() + 1);
        }
        before.push(key_spec.clone());
    }
    if stats >= 1 {
        crate::info!(
            "translate stats: {:?} shader {addr:#x}: {} instructions -> {} SPIR-V words ({:.1} per instruction; wave64 {}, per lane {}, lane votes {}, lockstep {}, wave masks {}, subgroup waves {}, local size {:?}, {} resources, {} branches decided without a vote)",
            spec.stage,
            insts.len(),
            out.spirv.len(),
            out.spirv.len() as f64 / insts.len().max(1) as f64,
            spec.wave64,
            spec.per_lane,
            spec.lane_votes,
            out.lockstep,
            out.wave_masks,
            out.sg_waves,
            spec.cs_local_size,
            plan.resources.len(),
            out.masked_skips
        );
    }
    // Large translations compile for seconds on first use (play stalled
    // 0.5-3.4 s per effect shader, FINDINGS.md 2026-10-14): each logged
    // once, its program saved.
    if out.spirv.len() >= BIG_SPIRV_WORDS && BIG_SPIRV_SEEN.lock().get_or_insert_with(std::collections::HashSet::new).insert(addr) {
        let saved = super::capture::save_program(addr).map(|f| format!("; program saved to {}", f.display())).unwrap_or_default();
        let from = program_hash(addr).ok().and_then(super::particles::origin).map(|d| format!("; from {d}")).unwrap_or_default();
        crate::info!(
            "{:?} shader {addr:#x}: {} instructions -> {} SPIR-V words ({:.0} per instruction; wave64 {}, per lane {}, lane votes {}, local size {:?}{}){from}{saved}",
            spec.stage,
            insts.len(),
            out.spirv.len(),
            out.spirv.len() as f64 / insts.len().max(1) as f64,
            spec.wave64,
            spec.per_lane,
            spec.lane_votes,
            spec.cs_local_size,
            match spec.depth_side {
                translate::DepthSide::Any if out.writes_depth => ", its own depth anywhere",
                translate::DepthSide::Less => ", its own depth never above the surface's",
                translate::DepthSide::Greater => ", its own depth never below the surface's",
                translate::DepthSide::Any => "",
            }
        );
    }
    for w in &out.warnings {
        crate::warn!("{:?} shader {addr:#x}: {w}", spec.stage);
    }
    if let Some((r, inst, dim)) = odd_image(insts, plan, &key_spec.resources) {
        // (A binding the program cannot mean: often a descriptor table read after its reuse.)
        crate::warn!("{:?} shader {addr:#x} (flip {}): resource {r} is bound as {dim:?}, its instructions address DIM {inst}: {:?}", spec.stage, super::FRAMES.load(std::sync::atomic::Ordering::Relaxed), key_spec.resources);
    }
    pc_census(addr, spec.stage, &insts);
    let t = Arc::new(translated(insts, out, plan, plan_key, spec_hash, key_spec));
    TRANSLATIONS.lock().get_or_insert_with(HashMap::new).insert((plan_key, spec_hash), t.clone());
    Ok(t)
}

/// Whether a program may write guest memory that no binding lists: a store or an atomic through an
/// address it computes, or through a V# known only when it runs. Loads there (`Output::guest_reads`
/// is set for them too) write nothing. Decided from the program each time, not kept with stored
/// translations. A call is no write of its own: a callee runs only when linked into `insts`
/// (`link_calls`), where its stores are seen as the program's, and a call with none linked is
/// skipped (`rdna::pcflow::PcFlow::successors`). (Counted as writing before: 0x9caa598d2078c2d1,
/// whose two calls go through a jump table behind its code and are never linked, turned shared
/// copies off for the session, and on the evo 102 programs were so marked for calls alone.)
/// Image stores are no part of it: on Vulkan an image has memory of its own
/// (`exec::IMAGES_IN_GUEST_MEMORY`), elsewhere they are a kind of unseen work of their own.
fn writes_unbound(insts: &[rdna::Inst], plan: &Plan) -> bool {
    // (Bound by the plan: its range is on the write lists.)
    plan.resources.iter().any(|r| r.runtime && r.written) || !unbound_stores(insts, plan).is_empty()
}

/// Proven non-guest stores do not end sharing; uncertain or additional guest writes still do.
#[test]
fn a_bounded_flat_store_is_not_an_unlisted_guest_write() {
    let code = rdna::decode_words(&[
        0xbed4_0b81, // s_brev_b32 s84, 1
        3579379720, 70647380, 1879048192,
        3422699533, 402791167, 262272,
        3698327552, 8193031, 0xbf81_0000,
    ]).unwrap();
    let plan = rdna::analysis::analyze(&code, 0, 0);
    assert!(!writes_unbound(&code, &plan), "bounded local store must not end guest slots/copy sharing");
    let mut uncertain = code.clone();
    uncertain[0].w0 ^= 1; // lower clamp bound can be 0: guest addresses are possible
    assert!(writes_unbound(&uncertain, &rdna::analysis::analyze(&uncertain, 0, 0)));
    let mut mixed = code.clone();
    let mut global = rdna::decode_words(&[0xdc70_8000, 0x007d_0200, 0xbf81_0000]).unwrap();
    let end = mixed.pop().unwrap().pc;
    for i in &mut global { i.pc += end; }
    mixed.extend(global);
    assert!(writes_unbound(&mixed, &rdna::analysis::analyze(&mixed, 0, 0)), "another global store retains the ban");
}

/// A call writes what its linked callee stores; one with no callee linked writes nothing.
#[test]
fn a_call_writes_what_its_linked_callee_stores() {
    // s_swappc_b64 s[14:15], s[0:1] ; s_endpgm
    let main = rdna::decode_program(&[0xBE8E_2100, 0xBF81_0000]).unwrap();
    let plan = rdna::analysis::analyze(&main, 2, 0);
    assert_eq!(plan.calls.len(), 1);
    assert!(!writes_unbound(&main, &plan), "no callee linked: the call is skipped");
    // +0x100: global_store_dword v[0:1], v2, off ; s_setpc_b64 s[14:15]
    let storing = rdna::pcflow::link(&main, &[(0x100, &[0xdc70_8000, 0x007d_0200, 0xBE80_200E])]).unwrap();
    assert!(writes_unbound(&storing, &rdna::analysis::analyze(&storing, 2, 0)));
    // +0x100: v_mov_b32 v0, s2 ; s_setpc_b64 s[14:15]
    let pure = rdna::pcflow::link(&main, &[(0x100, &[0x7E00_0202, 0xBE80_200E])]).unwrap();
    assert!(!writes_unbound(&pure, &rdna::analysis::analyze(&pure, 2, 0)));
}

/// Loads through computed addresses alone are no writes; each way to store there is one.
#[test]
fn only_stores_at_computed_addresses_are_unbound_writes() {
    let of = |words: &[u32], first: &str| {
        let code = rdna::decode_program(words).unwrap();
        assert_eq!(code[0].name(), Some(first));
        let plan = rdna::analysis::analyze(&code, 0, 0);
        assert!(translate::guest_access(&code, &plan), "{first} reaches guest memory");
        writes_unbound(&code, &plan)
    };
    // s_store_dword s6, s[4:5] and s_atomic_add (opcodes 0x10 and 0x82): scalar writes.
    for op in [0x10u32, 0x82] {
        let code = rdna::decode_program(&[0xf4000182 | op << 18, 0xfa000008, 0xbf810000]).unwrap();
        assert!(code[0].enc == rdna::Enc::Smem);
        assert!(writes_unbound(&code, &rdna::analysis::analyze(&code, 0, 0)), "{:?}", code[0].name());
    }
    assert!(!of(&[0xdc308010, 0x027d0000, 0xbf810000], "global_load_dword"));
    assert!(!of(&[0xdc300000, 0x057d0000, 0xbf810000], "flat_load_dword"));
    // s_load_dword s6, s[4:5] of unknown contents.
    assert!(!of(&[0xf4000182, 0xfa000008, 0xbf810000], "s_load_dword"));
    assert!(of(&[0xdc708000, 0x007d0200, 0xbf810000], "global_store_dword"));
    assert!(of(&[0xdcc98000, 0x047d0200, 0xbf810000], "global_atomic_add"));
    assert!(of(&[0xdc700000, 0x007d0200, 0xbf810000], "flat_store_dword"));
}

/// The instructions that make a program `writes_unbound`: stores and atomics no binding of the
/// plan lists (FLAT, and GLOBAL/MUBUF/MTBUF/SMEM without `inst_res`). A FLAT address proven
/// outside guest memory is local or unmapped and cannot invalidate a guest copy or resident slot.
fn unbound_stores<'a>(insts: &'a [rdna::Inst], plan: &Plan) -> Vec<&'a rdna::Inst> {
    use rdna::Enc;
    let mut stores: Vec<_> = insts
        .iter()
        .filter(|i| {
            let writes = i.name().is_none_or(|n| n.contains("_store") || n.contains("_atomic"));
            match i.enc {
                Enc::Flat => writes,
                Enc::Global | Enc::Mubuf | Enc::Mtbuf | Enc::Smem => !plan.inst_res.contains_key(&i.pc) && writes,
                _ => false,
            }
        })
        .collect();
    if stores.iter().any(|i| i.enc == Enc::Flat) {
        let bounded = super::non_guest::bounded_stores(insts);
        stores.retain(|i| i.enc != Enc::Flat || !bounded.contains(&i.pc));
    }
    stores
}

/// `DS_UNBOUND_DUMP=1` (diagnosis; the chunk table's step 3 and shared copies, #21): a program that
/// stores where no binding lists is logged once with what makes it so, and its decoded instructions
/// go to `unbound-<program>.txt` in the run directory.
fn note_unbound(program: u64, insts: &[rdna::Inst], plan: &Plan) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SEEN: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
    if !*ON.get_or_init(|| std::env::var("DS_UNBOUND_DUMP").ok().as_deref() == Some("1")) || !SEEN.lock().get_or_insert_with(Default::default).insert(program) {
        return;
    }
    let stores = unbound_stores(insts, plan);
    let runtime_written = plan.resources.iter().enumerate().filter(|(_, r)| r.runtime && r.written).map(|(k, _)| k).collect::<Vec<_>>();
    crate::info!(
        "unbound writes: program {program:#x}: {} instructions, {} calls, resources written known only at run time {runtime_written:?}; stores no binding lists: {}",
        insts.len(),
        plan.calls.len(),
        stores.iter().map(|i| format!("{}@{:#x}", i.name().unwrap_or("?"), i.pc)).collect::<Vec<_>>().join(", ")
    );
    if let Some(dir) = crate::run_dir() {
        let text: String = insts.iter().map(|i| format!("{:#06x} {:<28} {:?}\n", i.pc, i.name().unwrap_or("?"), i)).collect();
        let _ = std::fs::write(dir.join(format!("unbound-{program:016x}.txt")), text);
    }
}

/// `DS_UNBOUND_DUMP=1`: a dispatch of a program that stores where no binding lists, logged at its
/// program's 1st, 2nd, 4th, 8th... dispatch with the flip (how often such programs run).
pub(crate) fn count_unbound(program: u64, addr: u64, queue: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static COUNT: Mutex<Option<std::collections::HashMap<u64, u64>>> = Mutex::new(None);
    if !*ON.get_or_init(|| std::env::var("DS_UNBOUND_DUMP").ok().as_deref() == Some("1")) {
        return;
    }
    let n = {
        let mut g = COUNT.lock();
        let c = g.get_or_insert_with(Default::default).entry(program).or_insert(0);
        *c += 1;
        *c
    };
    if n.is_power_of_two() {
        crate::info!("unbound writes: program {program:#x} (cs {addr:#x}) on {queue}: dispatch {n} at flip {}", super::FRAMES.load(std::sync::atomic::Ordering::Relaxed));
    }
}

/// A translation's record: its output, plan, key and the resources its
/// atomics use.
fn translated(insts: &[rdna::Inst], out: Output, plan: &Arc<Plan>, plan_key: u64, spec_hash: u64, key_spec: Spec) -> Translated {
    let mut atomic_res: Vec<usize> = insts
        .iter()
        .filter(|i| i.name().is_some_and(|n| n.starts_with("buffer_atomic_") || n.starts_with("global_atomic_")))
        .filter_map(|i| plan.inst_res.get(&i.pc).map(|r| r.0))
        .collect();
    atomic_res.sort_unstable();
    atomic_res.dedup();
    let program_hash = plan_key ^ (key_spec.user_sgprs as u64) << 48 ^ (key_spec.user_base as u64) << 56;
    let binding_facts = super::record_opts::BindingFacts::new(plan, &out.bindings);
    let mut out = out;
    let spirv_words = out.spirv.len();
    let packed = pack_spirv(&mut out);
    let atomic64_res = rdna::translate::image_atomic64_res(insts, plan, &key_spec);
    let atomic_float_res = rdna::translate::image_atomic_float_res(insts, plan, &key_spec);
    let atomic64_fallbacks = rdna::translate::atomic64_fallbacks(insts, plan, &key_spec);
    if atomic64_fallbacks != [0; 3] {
        note_atomic64_program(program_hash, atomic64_fallbacks, insts, plan, &key_spec);
    }
    #[cfg(gpu_metal)]
    let vsharp_candidates = if gpu_vsharp() && key_spec.stage != Stage::Compute && plan.calls.is_empty() {
        let mut mask = 0;
        for (i, r) in plan.resources.iter().take(64).enumerate() {
            if r.kind == ResKind::Buffer && !r.runtime && !r.written && !r.open && !r.picked && !r.formatted {
                mask |= 1 << i;
            }
        }
        // Match the translator's raw dword MUBUF path. Typed, scalar,
        // sub-dword, LDS and TFE instructions retain their usual bindings.
        for ins in insts {
            let Some(&(i, _)) = plan.inst_res.get(&ins.pc) else { continue };
            if i < 64 && mask & (1 << i) != 0
                && !(ins.enc == rdna::Enc::Mubuf && ins.w0 & (1 << 16) == 0 && ins.w1 & (1 << 23) == 0
                    && ins.name().is_some_and(|n| n.starts_with("buffer_load_dword")))
            {
                mask &= !(1 << i);
            }
        }
        mask
    } else {
        0
    };
    let unbound = writes_unbound(insts, plan);
    if unbound {
        note_unbound(program_hash, insts, plan);
    }
    Translated { program_hash, binding_facts, #[cfg(gpu_metal)] vsharp_candidates, out, plan: Arc::clone(plan), key: plan_key ^ spec_hash.rotate_left(1), atomic_res, atomic64_res, atomic_float_res, atomic64_fallbacks, writes_unbound: unbound, spec: key_spec, kept: code::Kept::new(packed), spirv_words }
}

/// Programs with 64-bit atomics the device has no instruction for (`Translated::atomic64_fallbacks`),
/// each logged once; their instructions by kind; the draws and dispatches that ran them.
static ATOMIC64_PROGRAMS: Mutex<Option<(std::collections::HashSet<u64>, [u64; 3])>> = Mutex::new(None);
static ATOMIC64_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_atomic64_program(program: u64, n: [u32; 3], insts: &[rdna::Inst], plan: &Plan, spec: &rdna::translate::Spec) {
    let mut g = ATOMIC64_PROGRAMS.lock();
    let (seen, sum) = g.get_or_insert_with(Default::default);
    if !seen.insert(program) {
        return;
    }
    for k in 0..3 {
        sum[k] += n[k] as u64;
    }
    // (Which: the instruction, its place, whether it returns the old value, its resource.)
    let list: Vec<String> = insts
        .iter()
        .filter(|i| i.name().is_some_and(|n| n.contains("_atomic_") && (n.ends_with("_x2") || rdna::translate::is_image_atomic64(i))))
        .map(|i| {
            let r = plan.inst_res.get(&i.pc).map(|&(ri, _)| ri);
            format!("{} at {:#x} glc {} {:?}", i.name().unwrap_or("?"), i.pc, i.glc(), r.and_then(|r| spec.resources.get(r)))
        })
        .collect();
    crate::info!("gpu: program {program:016x} ({} instructions): {}", insts.len(), list.join("; "));
    crate::info!(
        "gpu: program {program:016x} has 64-bit atomics this device lacks: {} on buffers (a read and a write other waves can come between), {} through flat or global memory (left out), {} on images (on the low 32 bits)",
        n[0], n[1], n[2]
    );
}

/// A draw or dispatch ran a program with such atomics.
pub fn note_atomic64_run() {
    ATOMIC64_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The status line of programs with 64-bit atomics the device lacks.
pub fn atomic64_status() -> String {
    let g = ATOMIC64_PROGRAMS.lock();
    let (programs, sum) = g.as_ref().map_or((0, [0; 3]), |(s, n)| (s.len(), *n));
    format!(
        "64-bit atomics the device lacks: {programs} programs ({} on buffers, {} through flat or global memory, {} on images), run by {} draws and dispatches",
        sum[0], sum[1], sum[2], ATOMIC64_RUNS.load(std::sync::atomic::Ordering::Relaxed)
    )
}

/// The key a translation is kept under in `TRANSLATIONS` (what `translated` made its own from).
pub(super) fn kept_key(t: &Translated) -> (u64, u64) {
    let plan_key = t.program_hash ^ (t.spec.user_sgprs as u64) << 48 ^ (t.spec.user_base as u64) << 56;
    (plan_key, (plan_key ^ t.key).rotate_right(1))
}

/// Translations let go by `release_unused`, and those whose store file was not written yet.
pub(crate) static RELEASED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A pipeline made ahead into the store only, none of it alive (`gpu::precompile`): its
/// translation leaves `TRANSLATIONS`, and its first use, if one comes, loads it from the
/// translation store. (GTA VI creates thousands of shader objects at its start, few of which
/// run: their packed SPIR-V was 6.8 GB of the heap after a minute, 2026-12-18.) Only one the
/// store's file holds and nothing else uses; one still being written goes once it is
/// (`release_written`).
pub(crate) fn release_unused(t: Arc<Translated>) {
    let key = kept_key(&t);
    drop(t);
    match super::trcache::written(key.0, key.1) {
        None => {}
        Some(true) => let_go(&key),
        Some(false) => {
            let mut g = RELEASE_WAITING.lock();
            g.push_back((key, 0));
            RELEASED[1].store(g.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Stages handed to a live pipeline by the precompile (`keep_live`). A pipeline keeps only its
/// stages' keys, so another recipe sharing such a stage must not let it go: the live pipeline's
/// first draw would read it back from the store on the recording thread (MB-16).
static LIVE_STAGES: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);

/// `t` is a stage of a live pipeline: `release_unused` keeps it.
pub(crate) fn keep_live(t: &Translated) {
    LIVE_STAGES.lock().get_or_insert_with(Default::default).insert(kept_key(t));
}

/// Translations `release_unused` was asked to let go before their file was written.
/// (With the looks taken at each: one whose file never comes, a failed write, leaves after
/// `RELEASE_LOOKS` and stays in memory, MB-17.)
static RELEASE_WAITING: Mutex<std::collections::VecDeque<((u64, u64), u8)>> = Mutex::new(std::collections::VecDeque::new());
const RELEASE_LOOKS: u8 = 16;

/// After the translation store wrote a file (`trcache::writer`): the first few that wait are let go
/// if theirs is there, else put at the back (files are written about in the order asked for; one
/// that never could be costs a look now and then).
pub(super) fn release_written() {
    for _ in 0..4 {
        let Some((key, looks)) = RELEASE_WAITING.lock().pop_front() else { break };
        if super::trcache::written(key.0, key.1) == Some(true) {
            let_go(&key);
        } else if looks < RELEASE_LOOKS {
            RELEASE_WAITING.lock().push_back((key, looks + 1));
        }
    }
    RELEASED[1].store(RELEASE_WAITING.lock().len() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Takes a translation nothing else uses out of `TRANSLATIONS`.
fn let_go(key: &(u64, u64)) {
    if LIVE_STAGES.lock().as_ref().is_some_and(|l| l.contains(key)) {
        return;
    }
    // (Nobody can take it while the map is locked: the map's own reference is the last.)
    let gone = {
        let mut g = TRANSLATIONS.lock();
        g.as_mut().and_then(|m| if m.get(key).is_some_and(|t| Arc::strong_count(t) == 1) { m.remove(key) } else { None })
    };
    RELEASED[0].fetch_add(gone.is_some() as u64, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn a_translations_kept_key_follows_from_its_own() {
    let spec = Spec { user_sgprs: 13, user_base: 8, ..Spec::compute([8, 8, 1]) };
    let code = [0xBF81_0000u32]; // s_endpgm
    let insts = rdna::decode_program(&code).expect("decodes");
    let plan = Arc::new(rdna::analysis::analyze_opts(&insts, spec.user_sgprs, spec.user_base, GpuLoads::Cpu, gpu_lengths()));
    let out = translate::translate(&insts, &plan, &spec).expect("translates");
    let (plan_key, spec_hash) = (0x1234_5678_9ABC_DEF0, 0x8FED_CBA9_8765_4321);
    let t = translated(&insts, out, &plan, plan_key, spec_hash, spec);
    assert_eq!(kept_key(&t), (plan_key, spec_hash));
}

/// `translate_code_for_spec` keeping neither the translation nor its plan,
/// and quiet (no hitch notes or logs): `--precompile-all` makes thousands,
/// of which only the pipelines are kept (all translations of the game's
/// files are ~566 million SPIR-V words).
pub(crate) fn translate_code_unkept(code: &[u32], code_hash: u64, key_spec: Spec) -> Result<Translated, String> {
    let (plan_key, spec_hash) = stored_spec_keys(code_hash, &key_spec);
    let (insts, plan, out) = translate_stored_code(code, code_hash, plan_key, &key_spec)?;
    Ok(translated(&insts, out, &Arc::new(plan), plan_key, spec_hash, key_spec))
}

fn translate_stored_code(code: &[u32], code_hash: u64, plan_key: u64, key_spec: &Spec) -> Result<(Vec<rdna::Inst>, Plan, Output), String> {
    let (insts, plan) = stored_plan(code, code_hash, plan_key, key_spec)?;
    let out = translate::translate(&insts, &plan, key_spec).map_err(|e| format!("{:?} shader {code_hash:#x}: {e}", key_spec.stage))?;
    Ok((insts, plan, out))
}

fn stored_plan(code: &[u32], code_hash: u64, plan_key: u64, key_spec: &Spec) -> Result<(Vec<rdna::Inst>, Plan), String> {
    let _trace = super::buildtrace::begin("analysis", 't', code_hash, code.len());
    if !names_code(code, code_hash) {
        return Err("stored code does not match its hash".into());
    }
    if !farkept::fits(code, key_spec.wave64) {
        return Err("the functions it calls were put in for the other wave size".into());
    }
    let insts = decode_named(code, code_hash).map_err(|e| format!("decode stored code: {}", e.0))?;
    let plan = rdna::analysis::analyze_opts(&insts, key_spec.user_sgprs, key_spec.user_base, salted(plan_key, code_hash, key_spec.user_sgprs, key_spec.user_base), gpu_lengths());
    if let Some(why) = refused(&plan) {
        return Err(why);
    }
    Ok((insts, plan))
}

fn has_runtime_heaps(plan: &Plan, spec: &Spec) -> bool {
    !plan.runtime_samplers.is_empty() || plan.resources.iter().any(|r| r.kind == ResKind::RuntimeImage)
        || spec.resources.iter().any(|r| matches!(r, ResSpec::ResidentImage { .. }))
}

/// One preparation item's specialization and keys, shared by its pipeline lookup,
/// translation lookup and eventual translation. Keep this snapshot if observations grow.
pub(crate) struct PreparedCode<'a> {
    code: &'a [u32],
    code_hash: u64,
    decoded: Option<(Vec<rdna::Inst>, Plan)>,
    plan_key: u64,
    spec_hash: u64,
    spec: Spec,
}

impl PreparedCode<'_> {
    pub(crate) fn key(&self) -> u64 {
        self.plan_key ^ self.spec_hash.rotate_left(1)
    }
}

pub(crate) fn prepared_code(code: &[u32], code_hash: u64, mut spec: Spec) -> Result<PreparedCode<'_>, String> {
    let plan_key = code_hash ^ (spec.user_sgprs as u64) << 48 ^ (spec.user_base as u64) << 56 ^ plan_mode(code_hash);
    // Held items need no plan unless observations can change their key. In particular,
    // a plan now refused must not invalidate a translation and pipeline already held.
    let decoded = if super::holes::stored(plan_key) & !spec.gpu_res != 0 {
        let (insts, plan) = stored_plan(code, code_hash, plan_key, &spec)?;
        stored_holes(&mut spec, plan_key, &plan);
        Some((insts, plan))
    } else { None };
    let mut h = std::collections::hash_map::DefaultHasher::new();
    spec.hash(&mut h);
    Ok(PreparedCode { code, code_hash, decoded, plan_key, spec_hash: h.finish(), spec })
}

/// A disabled store needs no disk result; runtime heaps have a not-serializable marker.
pub(crate) fn prepared_translation_present(input: &PreparedCode<'_>) -> bool {
    super::trcache::written(input.plan_key, input.spec_hash).is_none()
        || super::trcache::runtime_heap_translation(input.plan_key, input.spec_hash)
        || super::trcache::load(input.plan_key, input.spec_hash).is_some()
}

static PREPARATION_TRANSLATED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PREPARATION_NOT_KEPT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn preparation_retention_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    format!("{} translations not kept: run-time heaps; {} translation writes failed (pipelines still prepared)",
        PREPARATION_NOT_KEPT[0].load(Relaxed), PREPARATION_NOT_KEPT[1].load(Relaxed))
}

fn preparation_write_warning(error: String) {
    use std::sync::atomic::Ordering::Relaxed;
    if PREPARATION_NOT_KEPT[1].fetch_add(1, Relaxed) == 0 {
        crate::warn!("precompile all: translation not kept ({error}); pipeline preparation continues");
    }
}

fn keep_prepared_output(plan: u64, hash: u64, out: &Output) {
    let _trace = super::buildtrace::begin("translation-write", 't', plan ^ hash.rotate_left(1), 0);
    if super::trcache::written(plan, hash).is_none() { return; }
    if out.runtime_heaps != 0 {
        PREPARATION_NOT_KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if let Err(e) = super::trcache::note_runtime_heap_translation(plan, hash) { preparation_write_warning(e); }
    } else if let Err(e) = super::trcache::store_prebuilt(plan, hash, out) {
        preparation_write_warning(e);
    }
}

/// Keep the disk result, without retaining thousands of translations in memory. Failure to
/// serialize or write this optional result must not prevent preparing its pipeline.
pub(crate) fn translate_code_prepared(input: PreparedCode<'_>) -> Result<Translated, String> {
    let PreparedCode { code, code_hash, decoded, plan_key, spec_hash, spec } = input;
    let (insts, plan) = match decoded {
        Some(decoded) => decoded,
        None => stored_plan(code, code_hash, plan_key, &spec)?,
    };
    let out = match (!has_runtime_heaps(&plan, &spec)).then(|| super::trcache::load(plan_key, spec_hash)).flatten() {
        Some(out) => out,
        None => {
            let out = {
                let _trace = super::buildtrace::begin("translation", 't', code_hash, code.len());
                translate::translate(&insts, &plan, &spec).map_err(|e| format!("{:?} shader program {plan_key:#x}: {e}", spec.stage))?
            };
            PREPARATION_TRANSLATED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            keep_prepared_output(plan_key, spec_hash, &out);
            out
        }
    };
    Ok(translated(&insts, out, &Arc::new(plan), plan_key, spec_hash, spec))
}

#[test]
fn a_held_preparation_key_needs_no_analysis_without_new_hole_bits() {
    // A store hit can still use its kept translation even if today's decoder refuses
    // the code. A miss must check the code when it actually asks for a translation.
    let code = [0xffff_ffff];
    let hash = hash_words(&code);
    let spec = Spec::compute([1, 1, 1]);
    let input = prepared_code(&code, hash, spec.clone()).unwrap();
    assert!(input.decoded.is_none());
    assert_eq!(input.key(), key_for_spec(hash, &spec));
    assert!(translate_code_prepared(input).is_err());
}

/// A graphics recipe must leave its stages on disk even when its pipeline was held.
pub(crate) fn keep_prepared_translation(tr: &Translated) {
    let (plan, hash) = kept_key(tr);
    if super::trcache::written(plan, hash).is_some() && (tr.out.runtime_heaps != 0 || super::trcache::load(plan, hash).is_none()) {
        let mut out = tr.out.clone();
        out.spirv = tr.spirv().into_owned();
        keep_prepared_output(plan, hash, &out);
    }
}

#[cfg(all(gpu_vulkan, unix))]
#[test]
#[ignore = "requires a Vulkan device; run alone under the GPU lock with DS_SECTIONS=1"]
fn preparation_and_play_share_recorded_holes() {
    const NAME: &str = "gpu::shaders::preparation_and_play_share_recorded_holes";
    const CASE: &str = "PRISM_PREPARED_HOLES_CASE";
    let Ok(case) = std::env::var(CASE) else {
        for case in ["absent", "recorded", "growing"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "--exact", NAME, "--nocapture", "--test-threads=1"])
                .env(CASE, case).status().unwrap();
            assert!(status.success(), "prepared holes case {case}");
        }
        return;
    };
    // SAFETY: isolated child, before any renderer threads.
    unsafe {
        std::env::set_var("DS_GPU", "1");
        std::env::set_var("DS_FE2", "1");
        std::env::set_var("DS_TRCACHE_PRELOAD", "0");
    }
    crate::hle::kernel::time::init();
    crate::mem::reserve_guest_range().unwrap();
    assert!(crate::sections::on());
    assert!(super::exec::enabled());
    assert_ne!(super::pagetable::address(), 0, "the play path's page-table capability");
    // Two raw buffer reads, then a store of their results to a third buffer.
    let code = [0xe030_2000, 0x8000_0000, 0xe030_2000, 0x8001_0100,
        0xe070_1000, 0x8002_0002, 0xe070_1004, 0x8002_0102, 0xbf81_0000];
    let hash = hash_words(&code);
    let mut spec = Spec { user_sgprs: 12, pt_linear: true,
        resources: vec![ResSpec::Buffer { format: 0, dst_sel: 0 }; 3], ..Spec::compute([32, 1, 1]) };
    // The preparation's work list settles these device modes before creating an item.
    apply_modes(&mut spec, hash);
    let plan_key = hash ^ (spec.user_sgprs as u64) << 48 ^ plan_mode(hash);
    let (_, plan) = stored_plan(&code, hash, plan_key, &spec).unwrap();
    assert_eq!(plan.resources.len(), 3);
    assert!(plan.resources[..2].iter().all(|r| r.kind == ResKind::Buffer && !r.written));
    assert!(plan.resources[2].written);
    let root = std::env::temp_dir().join(format!("prism-prepared-holes-{}", std::process::id()));
    let dir = root.join(rdna::SOURCE_HASH);
    std::fs::create_dir_all(&dir).unwrap();
    if case != "absent" {
        let row = format!("{plan_key:016x} 0000000000000001\n");
        let checksum = row.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
        std::fs::write(dir.join("holes.txt"), format!("DSHOLES2\n{row}end 1 {checksum:016x}\n")).unwrap();
    }
    super::trcache::set_dir(root.clone());
    assert_eq!(super::holes::from_file(plan_key), if case == "absent" { 0 } else { 1 });
    // Seed only the old unmasked translation: it must not satisfy a masked lookup.
    let unmasked = translate_code_unkept(&code, hash, spec.clone()).unwrap();
    keep_prepared_translation(&unmasked);
    let input = prepared_code(&code, hash, spec.clone()).unwrap();
    assert_eq!(prepared_translation_present(&input), case == "absent", "lookup must use the normalized translation key");
    let reference = translate_code_for_spec_mode(&code, hash, spec.clone(), Some(0)).unwrap();
    assert_eq!(input.key(), reference.key, "preparation and play must use the same recorded hole mask");
    // Each path must translate independently; neither may pass by loading the other's IR.
    let clear_translations = || {
        super::trcache::flush();
        for entry in std::fs::read_dir(&dir).unwrap().flatten() {
            if entry.path().extension().is_some_and(|e| e == "tr") { std::fs::remove_file(entry.path()).unwrap(); }
        }
    };
    clear_translations();
    let first_key = input.key();
    let before = PREPARATION_TRANSLATED.load(std::sync::atomic::Ordering::Relaxed);
    let prepared = translate_code_prepared(input).unwrap();
    assert_eq!(PREPARATION_TRANSLATED.load(std::sync::atomic::Ordering::Relaxed), before + 1);
    assert_eq!(prepared.key, first_key, "kept key is the lookup snapshot");
    assert_eq!(prepared.spec, reference.spec);
    assert_eq!(prepared.spirv(), reference.spirv(), "same shader, byte-identical play-path output");
    let again = prepared_code(&code, hash, spec.clone()).unwrap();
    assert_eq!(again.key(), first_key);
    assert!(prepared_translation_present(&again));
    if case == "growing" {
        // A new hole is learned after this item was queued. Its old key stays valid;
        // a rebuild with the accumulated observations must have the new play key.
        let snapshot = prepared_code(&code, hash, spec.clone()).unwrap();
        super::holes::keep(plan_key, hash, 1);
        let later_spec = Spec { gpu_res: 2, ..spec.clone() };
        let later = super::holes::with_kept(|| prepared_code(&code, hash, spec.clone())).unwrap();
        assert_eq!(later.spec.gpu_res, 3);
        assert_ne!(later.key(), snapshot.key(), "a growing mask must not alias the earlier key");
        assert!(!prepared_translation_present(&later));
        let later_play = translate_code_for_spec_mode(&code, hash, later_spec, Some(0)).unwrap();
        assert_eq!(later.key(), later_play.key);
        clear_translations();
        let old = translate_code_prepared(snapshot).unwrap();
        assert_eq!(old.key, first_key);
        assert_eq!(old.spirv(), reference.spirv());
        let new = translate_code_prepared(later).unwrap();
        assert_eq!(new.spec, later_play.spec);
        assert_eq!(new.spirv(), later_play.spirv());
        assert!(super::holes::with_kept(|| prepared_translation_present(&prepared_code(&code, hash, spec).unwrap())));
        let persisted = format!("{plan_key:016x} 0000000000000003");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !std::fs::read_to_string(dir.join("holes.txt")).is_ok_and(|text| text.lines().any(|line| line == persisted)) {
            assert!(std::time::Instant::now() < deadline, "the grown mask was not persisted");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(super::holes::from_file(plan_key), 1, "a live session keeps its original file snapshot");
    }
    std::fs::remove_dir_all(root).unwrap();
    eprintln!("prepared holes {case}: matching key and byte-identical play-path SPIR-V");
}

#[test]
fn preparation_keeps_pipelines_when_translation_storage_is_unavailable() {
    const NAME: &str = "gpu::shaders::preparation_keeps_pipelines_when_translation_storage_is_unavailable";
    const CHILD: &str = "PRISM_PREPARATION_RETENTION_TEST";
    let Ok(mode) = std::env::var(CHILD) else {
        for mode in ["disabled", "heaps", "write-failure"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--nocapture"]).env(CHILD, mode).status().unwrap();
            assert!(status.success(), "retention case {mode}");
        }
        return;
    };
    let root = std::env::temp_dir().join(format!("prism-preparation-retention-{}", std::process::id()));
    // Exercise the real store and writer without startup maintenance: its background
    // stale-.tmp sweep can otherwise remove the seed while write_entry renames it.
    if mode != "disabled" { super::trcache::open_prebuild(root.clone()).unwrap(); }
    let code = [0xbf81_0000];
    let hash = hash_words(&code);
    let spec = Spec::compute([1, 1, 1]);
    if mode == "disabled" {
        assert!(prepared_translation_present(&prepared_code(&code, hash, spec.clone()).unwrap()), "disabled store must not cause repeated preparation");
        assert!(!translate_code_prepared(prepared_code(&code, hash, spec).unwrap()).unwrap().spirv().is_empty());
        return;
    }
    assert!(!prepared_translation_present(&prepared_code(&code, hash, spec.clone()).unwrap()));
    let reference = translate_code_unkept(&code, hash, spec.clone()).unwrap();
    if mode == "heaps" {
        let op = |table: &[(u16, &str)], name: &str| table.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap().0 as u32;
        let code = [0x7E04_0500, 0xF40C_0401, 0xFA00_0000, 0xBF8C_C07F,
            (0x3C << 26) | (op(rdna::tables::MIMG, "image_sample_lz") << 18) | (0xF << 8) | (1 << 3),
            4 << 8 | 4 << 16 | 2 << 21,
            (0x38 << 26) | (op(rdna::tables::MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
            4 << 8 | 3 << 16 | 0x80 << 24, 0xBF81_0000];
        rdna::analysis::runtime_images_here(true);
        let hash = hash_words(&code);
        let insts = rdna::decode_program(&code).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, 16, 0, GpuLoads::Cpu, gpu_lengths());
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let spec = Spec { user_sgprs: 16, resources: plan.resources.iter().map(|r| match r.kind {
            ResKind::RuntimeImage => ResSpec::Image { dim: ImageDim::D2, class: rdna::translate::NumClass::Float, depth: false, order: 0 },
            ResKind::Sampler => ResSpec::Sampler,
            _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
        }).collect(), ..Spec::compute([64, 1, 1]) };
        let heap = translate_code_prepared(prepared_code(&code, hash, spec.clone()).unwrap()).expect("runtime heaps must still produce pipeline input");
        assert_ne!(heap.out.runtime_heaps, 0);
        assert!(!heap.spirv().is_empty());
        let (plan, sh) = stored_spec_keys(hash, &spec);
        assert!(prepared_translation_present(&prepared_code(&code, hash, spec.clone()).unwrap()));
        assert!(super::trcache::runtime_heap_translation(plan, sh));
        assert!(super::trcache::load(plan, sh).is_none());
        assert_eq!(PREPARATION_NOT_KEPT[0].load(std::sync::atomic::Ordering::Relaxed), 1);
        rdna::analysis::runtime_images_here(false);
    } else {
        assert_eq!(mode, "write-failure");
        // A directory in place of the final file makes rename fail, even for root.
        let dir = std::fs::read_dir(&root).unwrap().filter_map(Result::ok).find(|e| e.path().is_dir()).unwrap().path();
        // Get the exact device-selector suffix by first writing a valid result.
        keep_prepared_translation(&reference);
        assert_eq!(PREPARATION_NOT_KEPT[1].load(std::sync::atomic::Ordering::Relaxed), 0, "the seed must be written before inducing a failure");
        assert!(prepared_translation_present(&prepared_code(&code, hash, spec.clone()).unwrap()), "the seed must be readable");
        let file = std::fs::read_dir(&dir).unwrap().filter_map(Result::ok).find(|e| e.path().extension().is_some_and(|x| x == "tr")).unwrap().path();
        std::fs::remove_file(&file).unwrap();
        std::fs::create_dir(&file).unwrap();
        let made = translate_code_prepared(prepared_code(&code, hash, spec).unwrap()).expect("write failure must not fail pipeline preparation");
        assert_eq!(made.spirv(), reference.spirv());
        assert_eq!(PREPARATION_NOT_KEPT[1].load(std::sync::atomic::Ordering::Relaxed), 1);
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn preparation_keeps_each_variant_and_reuses_it_without_translation() {
    const NAME: &str = "gpu::shaders::preparation_keeps_each_variant_and_reuses_it_without_translation";
    const CHILD: &str = "PRISM_PREPARATION_DISK_TEST";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture"]).env(CHILD, "1").status().unwrap();
        assert!(status.success());
        return;
    }
    let root = std::env::temp_dir().join(format!("prism-preparation-disk-{}", std::process::id()));
    super::trcache::set_dir(root.clone());
    let code = [0xbf81_0000]; // s_endpgm
    let hash = hash_words(&code);
    let mut specs: Vec<_> = [1, 2, 4, 8].map(|n| Spec::compute([n, 1, 1])).into();
    specs.extend([Stage::Vertex, Stage::Fragment].map(|stage| Spec { stage, ..Spec::compute([1, 1, 1]) }));
    let references: Vec<_> = specs.iter().map(|s| translate_code_unkept(&code, hash, s.clone()).unwrap()).collect();
    for (i, (spec, reference)) in specs.iter().zip(&references).enumerate() {
        assert!(!prepared_translation_present(&prepared_code(&code, hash, spec.clone()).unwrap()));
        if i < 4 {
            let prepared = translate_code_prepared(prepared_code(&code, hash, spec.clone()).unwrap()).unwrap();
            assert_eq!(prepared.spirv(), reference.spirv());
        } else {
            keep_prepared_translation(reference);
        }
        assert!(prepared_translation_present(&prepared_code(&code, hash, spec.clone()).unwrap()));
    }
    let count_files = || std::fs::read_dir(&root).unwrap().filter_map(Result::ok)
        .filter(|e| e.path().is_dir()).flat_map(|e| std::fs::read_dir(e.path()).unwrap().filter_map(Result::ok))
        .filter(|e| e.path().extension().is_some_and(|s| s == "tr")).count();
    assert_eq!(count_files(), specs.len());
    assert_eq!(super::trcache::stored_count(), specs.len() as u64);
    let before = PREPARATION_TRANSLATED.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(before, 4);
    for (spec, reference) in specs.iter().zip(&references) {
        let loaded = translate_code_prepared(prepared_code(&code, hash, spec.clone()).unwrap()).unwrap();
        assert_eq!(loaded.spirv(), reference.spirv());
    }
    assert_eq!(PREPARATION_TRANSLATED.load(std::sync::atomic::Ordering::Relaxed), before);
    assert_eq!(count_files(), specs.len());
    assert_eq!(super::trcache::stored_count(), specs.len() as u64);
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(unix)]
pub(super) enum PrebuildTranslation {
    Existing,
    Written,
    Refused(String),
}

#[cfg(unix)]
pub(super) fn prebuild_translation(code: &[u32], code_hash: u64, spec: &Spec) -> Result<PrebuildTranslation, String> {
    let (plan_key, spec_hash) = stored_spec_keys(code_hash, spec);
    if super::trcache::load(plan_key, spec_hash).is_some() {
        return Ok(PrebuildTranslation::Existing);
    }
    let (_, _, out) = match translate_stored_code(code, code_hash, plan_key, spec) {
        Ok(result) => result,
        Err(e) => return Ok(PrebuildTranslation::Refused(e)),
    };
    super::trcache::store_prebuilt(plan_key, spec_hash, &out)?;
    Ok(PrebuildTranslation::Written)
}

/// The code hash of the program at `addr` (as `prepare` keys it).
pub(crate) fn program_hash(addr: u64) -> Result<u64, String> {
    program_local(addr).map(|(_, h)| h)
}

/// The words of the program at `addr` its code hash covers (up to its last
/// instruction), and that hash (`gpu::precompile` keeps them).
pub(crate) fn program_code(addr: u64) -> Result<(Vec<u32>, u64), String> {
    let code = code_slice(addr).ok_or_else(|| format!("shader {addr:#x} not mapped"))?;
    let mut insts = rdna::decode_program(code).map_err(|e| format!("decode {addr:#x}: {}", e.0))?;
    let last = insts.last().ok_or("empty program")?;
    let words = ((last.pc / 4 + last.len as u32) as usize).min(code.len());
    let (hash, _) = name_program(addr, &mut insts, hash_words(&code[..words]), |at, n| table_now(addr, at, n));
    Ok((code[..words].to_vec(), hash))
}

/// The translation of stored program words (`gpu::precompile`, before the
/// title has loaded the program) for `key_spec`, kept where `prepare`
/// looks for it (translations do not depend on the program's address).
/// The key (`Translated::key`) of program `code_hash`'s translation for `key_spec`, without
/// making it: `translate_code_for_spec`'s.
pub(crate) fn key_for_spec(code_hash: u64, key_spec: &Spec) -> u64 {
    let (plan_key, spec_hash) = stored_spec_keys(code_hash, key_spec);
    plan_key ^ spec_hash.rotate_left(1)
}

fn stored_spec_keys(code_hash: u64, key_spec: &Spec) -> (u64, u64) {
    let plan_key = code_hash ^ (key_spec.user_sgprs as u64) << 48 ^ (key_spec.user_base as u64) << 56 ^ crate::gpu::shaders::plan_mode(code_hash);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    key_spec.hash(&mut h);
    (plan_key, h.finish())
}

/// Whether stored program words `code` take `spec`'s resources: the plan made from them (as
/// `translate_code_for_spec` makes it) has as many, of matching kinds. A graphics recipe written by
/// an older analysis holds another resource list for the same program and fails at every start
/// ('image resource N has no specialization'; 225 of NBA's 1464, 2026-12-25).
pub(crate) fn spec_fits_code(code: &[u32], code_hash: u64, spec: &Spec) -> bool {
    let plan_key = code_hash ^ (spec.user_sgprs as u64) << 48 ^ (spec.user_base as u64) << 56 ^ crate::gpu::shaders::plan_mode(code_hash);
    let Ok(i) = decode_named(code, code_hash) else { return true };
    let plan = rdna::analysis::analyze_opts(&i, spec.user_sgprs, spec.user_base, salted(plan_key, code_hash, spec.user_sgprs, spec.user_base), gpu_lengths());
    resources_fit(plan.resources.iter().map(|r| r.kind), &spec.resources)
}

/// Whether stored program words `code` are a program of `stage` by their exports.
pub(crate) fn exports_fit_code(code: &[u32], stage: Stage) -> bool {
    rdna::decode_program(code).map_or(true, |i| translate::exports_fit(&i, stage))
}

/// Whether a plan's resource kinds and a spec's resources go together one by one.
fn resources_fit(kinds: impl ExactSizeIterator<Item = ResKind>, res: &[ResSpec]) -> bool {
    kinds.len() == res.len()
        && kinds.zip(res).all(|(k, r)| {
            matches!(
                (k, r),
                (ResKind::Buffer, ResSpec::Buffer { .. }) | (ResKind::Global, ResSpec::Global | ResSpec::Buffer { .. }) | (ResKind::Sampler, ResSpec::Sampler | ResSpec::TexelSampler) | (ResKind::Image | ResKind::ImageTable, ResSpec::Image { .. })
            )
        })
}

#[test]
fn a_spec_fits_a_plan_only_resource_by_resource() {
    let img = ResSpec::Image { dim: ImageDim::D2, class: rdna::translate::NumClass::Float, depth: false, order: 0 };
    let buf = ResSpec::Buffer { format: 0, dst_sel: 0 };
    let kinds = [ResKind::Image, ResKind::Sampler, ResKind::Buffer];
    assert!(resources_fit(kinds.into_iter(), &[img.clone(), ResSpec::Sampler, buf.clone()]));
    // (Shifted by one, as the old recipes are: a sampler where the plan has an image.)
    assert!(!resources_fit(kinds.into_iter(), &[ResSpec::Sampler, img.clone(), buf.clone()]));
    assert!(!resources_fit(kinds.into_iter(), &[img, ResSpec::Sampler]));
}

/// A recipe of the program's resources translates and gives the session's key; one written by
/// an older analysis, its resources shifted by one, fits no plan and fails as the 225 did.
#[test]
fn a_shifted_recipe_fits_no_plan_and_a_good_one_gives_the_sessions_key() {
    // (The translation reads the clock: started here, not left to a test before it in the run.)
    crate::hle::kernel::time::init();
    // image_sample_lz v7, [v12], s[16:23], s[24:27]; s_endpgm
    let code = [0xf09c_0108u32, 0x00c4_070c, 0xBF81_0000];
    let h = hash_words(&code);
    let plan = rdna::analysis::analyze(&rdna::decode_program(&code).unwrap(), 28, 0);
    let img = ResSpec::Image { dim: ImageDim::D2, class: rdna::translate::NumClass::Float, depth: false, order: 0 };
    let res: Vec<ResSpec> = plan.resources.iter().map(|r| if r.kind == ResKind::Sampler { ResSpec::Sampler } else { img.clone() }).collect();
    assert_eq!(res.len(), 2, "{:?}", plan.resources.iter().map(|r| r.kind).collect::<Vec<_>>());
    let mut good = Spec { user_sgprs: 28, resources: res.clone(), ..Spec::compute([8, 8, 1]) };
    table_policy_spec(&mut good);
    let shifted = Spec { resources: res.into_iter().rev().collect(), ..good.clone() };
    assert!(spec_fits_code(&code, h, &good));
    assert!(!spec_fits_code(&code, h, &shifted));
    let tr = translate_code_for_spec(&code, h, good.clone()).expect("the good recipe translates");
    assert_eq!(tr.key, key_for_spec(h, &good));
    assert!(translate_code_for_spec(&code, h, shifted).is_err());
}

pub(crate) fn translate_code_for_spec(code: &[u32], code_hash: u64, key_spec: Spec) -> Result<Arc<Translated>, String> {
    translate_code_for_spec_mode(code, code_hash, key_spec, None)
}

pub(crate) fn captured_plan_mode(tr: &Translated, code_hash: u64) -> Option<u8> {
    let salt = tr.program_hash ^ code_hash;
    [GpuLoads::Cpu, GpuLoads::Data, GpuLoads::Vsharps].into_iter().position(|m| salt_of(m) == salt).map(|n| n as u8)
}

fn recipe_mode(code_hash: u64, mode: Option<u8>) -> Result<GpuLoads, String> {
    match mode {
        None => Ok(gpu_loads(code_hash)),
        Some(0) => Ok(GpuLoads::Cpu),
        Some(1) => Ok(GpuLoads::Data),
        Some(2) => Ok(GpuLoads::Vsharps),
        Some(n) => Err(format!("unknown stored scalar-load mode {n}")),
    }
}

pub(crate) fn translate_code_for_spec_mode(code: &[u32], code_hash: u64, mut key_spec: Spec, mode: Option<u8>) -> Result<Arc<Translated>, String> {
    if !names_code(code, code_hash) {
        return Err("stored code does not match its hash".into());
    }
    if !farkept::fits(code, key_spec.wave64) {
        return Err("the functions it calls were put in for the other wave size".into());
    }
    let plan_key = code_hash ^ (key_spec.user_sgprs as u64) << 48 ^ (key_spec.user_base as u64) << 56 ^ salt_of(recipe_mode(code_hash, mode)?);
    let cached = PLANS.lock().as_ref().and_then(|m| m.get(&plan_key).cloned());
    // (Decoded only when needed: the plan is cached, the program here.)
    let mut insts = None;
    let plan = match cached {
        Some(p) => p,
        None => {
            let i = decode_named(code, code_hash).map_err(|e| format!("decode stored code: {}", e.0))?;
            let p = plan_once(plan_key, || rdna::analysis::analyze_opts(&i, key_spec.user_sgprs, key_spec.user_base, salted(plan_key, code_hash, key_spec.user_sgprs, key_spec.user_base), gpu_lengths()));
            insts = Some(i);
            p
        }
    };
    // (The masks a draw will prepare, as `translate_for_spec`: the learned recipes and exact
    // specs come here with their kept code, and without them the precompiler made the masks of
    // the start that learned them, which the next start's draws no longer ask for.)
    stored_holes(&mut key_spec, plan_key, &plan);
    let insts = match insts {
        Some(i) => i,
        None => decode_named(code, code_hash).map_err(|e| format!("decode stored code: {}", e.0))?,
    };
    key_table_spec(plan_key, &insts, &plan, &mut key_spec);
    let spec_hash = {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        key_spec.hash(&mut h);
        h.finish()
    };
    if let Some(t) = TRANSLATIONS.lock().as_ref().and_then(|m| m.get(&(plan_key, spec_hash)).cloned()) {
        return Ok(t);
    }

    if let Some(why) = refused(&plan) {
        return Err(why);
    }
    translate_kept(0, &insts, &plan, plan_key, spec_hash, &key_spec.clone(), key_spec)
}

/// The one program a vertex stage's two halves make, the back half linked at `offset` (`link_fused`).
pub(crate) fn join_halves(front: &[u32], back: &[u32], offset: u64) -> Result<Vec<rdna::Inst>, String> {
    let front = rdna::decode_program(front).map_err(|e| e.0.to_string())?;
    let back = rdna::decode_program(back).map_err(|e| e.0.to_string())?;
    let mut insts = rdna::pcflow::link_decoded(rdna::pcflow::front_half(&front), &[(offset as i64, &back[..])]).map_err(|e| e.0.to_string())?;
    rdna::pcflow::branch_to_back_half(&mut insts, offset as u32);
    Ok(insts)
}

pub(crate) fn translate_fused_for_spec(front: &[u32], back: &[u32], source: FusedCode, mut spec: Spec, mode: Option<u8>) -> Result<Arc<Translated>, String> {
    if !names_code(front, source.front) || !names_code(back, source.back) || spec.fused_back != source.offset as u32 {
        return Err("fused recipe code or link offset does not match its hashes/spec".into());
    }
    let insts = join_halves(front, back, source.offset)?;
    let code_hash = source.hash();
    let how = recipe_mode(code_hash, mode)?;
    let plan_key = code_hash ^ (spec.user_sgprs as u64) << 48 ^ (spec.user_base as u64) << 56 ^ salt_of(how);
    let plan = plan_once(plan_key, || rdna::analysis::analyze_opts(&insts, spec.user_sgprs, spec.user_base, how, gpu_lengths()));
    stored_holes(&mut spec, plan_key, &plan);
    key_table_spec(plan_key, &insts, &plan, &mut spec);
    if let Some(why) = refused(&plan) { return Err(why); }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    spec.hash(&mut h);
    translate_kept(0, &insts, &plan, plan_key, h.finish(), &spec.clone(), spec)
}

/// `program_hash` without keeping the decoded program (`gpu::precompile`
/// looks at every shader object the title creates, ~40,000 in a session,
/// and makes pipelines for few).
pub(crate) fn program_hash_uncached(addr: u64) -> Result<u64, String> {
    // (A copy, not the live words: the pre-compile thread hashes programs the title has only just
    // created, and a title may unmap them meanwhile. Read through the slice, that unmap ended the
    // session (NBA 2K27, cap-nba2: gpu-precompile6 at the unmapped page, 2026-12-24).)
    let code = code_copy(addr).ok_or_else(|| format!("shader {addr:#x} not mapped"))?;
    if let Some(p) = PROGRAMS.lock().as_ref().and_then(|m| m.get(&addr).filter(|p| p.table.is_none()).map(|p| (p.words, p.hash))) {
        if p.0 <= code.len() && hash_words(&code[..p.0]) == p.1 {
            return Ok(p.1);
        }
    }
    let mut insts = rdna::decode_program(&code).map_err(|e| format!("decode {addr:#x}: {}", e.0))?;
    let last = insts.last().ok_or("empty program")?;
    let words = (last.pc / 4 + last.len as u32) as usize;
    Ok(name_program(addr, &mut insts, hash_words(&code[..words.min(code.len())]), |at, n| table_now(addr, at, n)).0)
}

/// The decoded program at `addr` and its plan for `user_sgprs` user-data
/// dwords from SGPR `user_base` (as `prepare` makes them without GPU-side
/// data loads).
pub(crate) fn stage_plan(addr: u64, user_sgprs: u16, user_base: u16) -> Result<(Arc<Local<Vec<rdna::Inst>>>, Arc<Plan>, u64), String> {
    let (insts, code_hash) = program_local(addr)?;
    let plan_key = code_hash ^ (user_sgprs as u64) << 48 ^ (user_base as u64) << 56 ^ crate::gpu::shaders::plan_mode(code_hash);
    let cached = PLANS.lock().as_ref().and_then(|m| m.get(&plan_key).cloned());
    let mut analysed = None;
    let plan = match cached {
        Some(p) => p,
        None => {
            if let Some(why) = super::refusals::known(plan_key) {
                return Err(why);
            }
            plan_once(plan_key, || {
                let t0 = std::time::Instant::now();
                let p = rdna::analysis::analyze_opts(&insts, user_sgprs, user_base, salted(plan_key, code_hash, user_sgprs, user_base), gpu_lengths());
                analysed = Some(t0.elapsed());
                p
            })
        }
    };
    if let Some(why) = refused(&plan) {
        if let Some(took) = analysed {
            super::refusals::note(plan_key, took, &why);
        }
        return Err(why);
    }
    Ok((insts, plan, code_hash))
}

/// The translation of the program at `addr` for `key_spec` (a key spec as
/// `compute_spec`, `vertex_spec` or `pixel_spec` make it; `gpu::precompile`),
/// kept where `prepare` looks for it.
pub(crate) fn translate_for_spec(addr: u64, mut key_spec: Spec) -> Result<Arc<Translated>, String> {
    let (insts, plan, code_hash) = stage_plan(addr, key_spec.user_sgprs, key_spec.user_base)?;
    let plan_key = code_hash ^ (key_spec.user_sgprs as u64) << 48 ^ (key_spec.user_base as u64) << 56 ^ crate::gpu::shaders::plan_mode(code_hash);
    // (The masks a draw will prepare: else the precompiler makes the old one ahead again.)
    stored_holes(&mut key_spec, plan_key, &plan);
    let spec_hash = {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        key_spec.hash(&mut h);
        h.finish()
    };
    if let Some(t) = TRANSLATIONS.lock().as_ref().and_then(|m| m.get(&(plan_key, spec_hash)).cloned()) {
        return Ok(t);
    }
    let mut spec = key_spec.clone();
    spec.code_base = addr;
    translate_kept(addr, &insts, &plan, plan_key, spec_hash, &spec, key_spec)
}

/// Adds to `spec` the hole bits earlier starts noted for its plan (`holes::stored`) that fit it
/// (buffers it reads and doesn't write): a start then prepares from its first draw on the masks
/// the last ones ended with, whatever order it meets the holes in, and their pipelines are
/// stored. A bit where this start has no hole costs page-table reads of a buffer that the
/// binding would serve (the status line counts them).
fn stored_holes(spec: &mut Spec, plan_key: u64, plan: &Plan) {
    let add = stored_holes_bits(spec.gpu_res, super::holes::stored(plan_key), plan, super::pagetable::address() != 0);
    if add != 0 {
        spec.gpu_res |= add;
        spec.pt_linear = false;
        // (Counted as from earlier starts only where the file gave them, not this start's bits
        // the rebuild takes, `holes::with_kept`.)
        let file = add & super::holes::from_file(plan_key);
        if file != 0 {
            super::holes::note_stored(plan_key, file);
        }
    }
}

/// Notes the buffers of a stage being prepared whose ranges go on past a hole in the guest's
/// mappings (`holes`), as their binding would after the pipeline was made, and adds their bits to
/// `spec`: whether there were any. From scanned registers the bits alone (`holes::scanned`).
fn holes_ahead(spec: &mut Spec, plan_key: u64, code_hash: u64, addr: u64, plan: &Plan, resources: &[Resolved]) -> bool {
    if super::pagetable::address() == 0 {
        return false;
    }
    let fits = super::holes::fitting(plan.resources.iter().map(|r| super::holes::fits(r) && !r.runtime)) & !spec.gpu_res;
    let mut add = 0;
    for (i, r) in resources.iter().enumerate().take(64).filter(|(i, _)| fits >> i & 1 != 0) {
        if let Resolved::Buffer(v) = r {
            // (One the mirror serves is placed there up to the hole by its binding, which notes
            // nothing. Noted here, a program read a buffer through the page table that no binding
            // had ever sent there.)
            let written = plan.resources[i].written;
            if v.byte_size().is_some_and(|n| super::exec::goes_past_a_hole(v.base, n, written) && {
                let mirror = super::exec::bound_from_mirror(v.base, n);
                static LINES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if LINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                    crate::info!("gpu: program {addr:#x}: resource {i}, {:#x}+{n:#x}, has a hole before its pipeline is made: {}", v.base, if mirror { "the mirror serves it" } else { "read through the page table" });
                }
                !mirror
            }) {
                add |= 1 << i;
                if super::holes::is_scanned() {
                    continue;
                }
                // (Whether the program reads anything else through the page table isn't known
                // before its translation: only a count of the status line.)
                super::holes::note(addr, code_hash, i, true);
                super::holes::keep(plan_key, code_hash, i);
            }
        }
    }
    if add == 0 {
        return false;
    }
    super::holes::AHEAD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    spec.gpu_res |= add;
    spec.pt_linear = false;
    true
}

/// [`stored_holes`]'s bits: those of `stored` that fit the plan and `gpu_res` lacks, none
/// without the page table.
fn stored_holes_bits(gpu_res: u64, stored: u64, plan: &Plan, table: bool) -> u64 {
    if !table {
        return 0;
    }
    stored & super::holes::fitting(plan.resources.iter().map(|r| super::holes::fits(r) && !r.runtime)) & !gpu_res
}

#[test]
fn stored_hole_bits_are_taken_only_where_they_fit_the_plan() {
    let res = |kind, written, runtime| rdna::analysis::Resource {
        kind,
        dwords: Vec::new(),
        written,
        read: true,
        formatted: false,
        atomic: false,
        table: None,
        extent: None,
        layout: rdna::analysis::TableLayout { start: 0, stride: 0, add: 0, count: None, r128: false },
        dim: 0,
        runtime,
        open: false,
        picked: false,
    };
    let plan = Plan { resources: vec![res(ResKind::Buffer, false, false), res(ResKind::Buffer, true, false), res(ResKind::Image, false, false), res(ResKind::Buffer, false, true), res(ResKind::Buffer, false, false), rdna::analysis::Resource { atomic: true, ..res(ResKind::Buffer, true, false) }], ..Plan::default() };
    // (A buffer the program stores to: where the backend's stores go past a hole, `holes::fits`.)
    let written = if super::holes::written_too() { 0b10 } else { 0 };
    assert_eq!(stored_holes_bits(0, 0b111111 | 1 << 51, &plan, true), 0b10001 | written, "an image, a run-time buffer, one used with atomics or one the plan hasn't: read as bound");
    assert_eq!(stored_holes_bits(0b1, 0b10001, &plan, true), 0b10000, "only what the mask lacks");
    assert_eq!(stored_holes_bits(0, 0b10001, &plan, false), 0, "no page table: none");
    assert_eq!(stored_holes_bits(0, 0, &plan, true), 0);
}

/// `translate_for_spec` while the program at `addr` is still the one with `code_hash`.
pub(crate) fn translate_code_at(addr: u64, code_hash: u64, key_spec: Spec) -> Result<Arc<Translated>, String> {
    if stage_plan(addr, key_spec.user_sgprs, key_spec.user_base)?.2 != code_hash {
        return Err("another program is there now".into());
    }
    translate_for_spec(addr, key_spec)
}

/// The key spec of a program's run-time variant (`with_fmt_rt`) from that of any of its
/// translations: formatted buffers read their format when they run. None: it has none keyed by it.
pub(crate) fn run_time_spec(spec: &Spec) -> Option<Spec> {
    let mut rt = spec.clone();
    for r in rt.resources.iter_mut() {
        if let ResSpec::Buffer { format, dst_sel } = r
            && *format != translate::FORMAT_RT
            && translate::rt_format_entry(*format as u16) != 0
        {
            (*format, *dst_sel) = (translate::FORMAT_RT, 0);
        }
    }
    (rt != *spec).then_some(rt)
}

/// `run_time_spec` with the empty slots of formatted buffers too (no format: the run-time decode
/// reads 0 there): the key a program's guess has (`guess_compute_spec`). `spec` itself when it has
/// no formatted buffer.
pub(crate) fn run_time_key(spec: &Spec, insts: &[rdna::Inst], plan: &Plan) -> Spec {
    let mut rt = run_time_spec(spec).unwrap_or_else(|| spec.clone());
    let formats = format_resources(insts, plan);
    for (i, r) in rt.resources.iter_mut().enumerate() {
        if matches!(r, ResSpec::Buffer { format: 0, dst_sel: 0 }) && reads_format(formats, plan, i) {
            *r = ResSpec::Buffer { format: translate::FORMAT_RT, dst_sel: 0 };
        }
    }
    rt
}

#[test]
fn a_run_time_key_takes_in_every_formatted_buffer() {
    use rdna::analysis::{analyze, Prov, Resource};
    // `buffer_load_dword` and `buffer_load_format_x` of two V#s in user data, and as many more of
    // each that the last ones lie past the 64th.
    let words = [0xe030_2000u32, 0x8000_0000, 0xe000_2000, 0x8001_0100, 0xbf81_0000];
    let insts = rdna::decode_program(&words).unwrap();
    let mut plan = analyze(&insts, 8, 0);
    let (raw, typed) = (plan.resources[0].clone(), plan.resources[1].clone());
    assert!(!raw.formatted && typed.formatted);
    plan.resources.extend((0..68).map(|k| Resource { dwords: vec![Prov::Const(k)], ..if k % 2 == 0 { raw.clone() } else { typed.clone() } }));
    let formats = 1 << 1 | 1 << 63;
    assert!(!reads_format(formats, &plan, 68) && reads_format(formats, &plan, 69) && !reads_format(1 << 1, &plan, 69));
    // (By the instructions alone, whose resources are the first two.)
    let empty = Spec { resources: vec![ResSpec::Buffer { format: 0, dst_sel: 0 }; 2], ..Spec::compute([8, 8, 1]) };
    let rt = ResSpec::Buffer { format: translate::FORMAT_RT, dst_sel: 0 };
    assert_eq!(run_time_key(&empty, &insts, &plan).resources, [empty.resources[0].clone(), rt.clone()], "an empty slot, and no raw one");
    let bound = Spec { resources: vec![empty.resources[0].clone(), ResSpec::Buffer { format: 20, dst_sel: 516 }], ..empty.clone() };
    assert_eq!(run_time_key(&bound, &insts, &plan), run_time_key(&empty, &insts, &plan), "one variant, bound or not");
}

#[test]
fn run_time_variants_follow_the_spec_alone() {
    let image = ResSpec::Image { dim: ImageDim::D2, class: rdna::translate::NumClass::Float, depth: false, order: 0 };
    let raw = ResSpec::Buffer { format: 0, dst_sel: 0 };
    let of = |resources: Vec<ResSpec>| Spec { resources, ..Spec::compute([8, 8, 1]) };
    assert_eq!(run_time_spec(&of(vec![raw.clone(), image.clone(), image.clone()])), None, "nothing keyed by a format: no variant");
    let typed = (1u32..255).find(|&f| translate::rt_format_entry(f as u16) != 0).expect("a format read at run time");
    let rt = run_time_spec(&of(vec![ResSpec::Buffer { format: typed as _, dst_sel: 0xFAC }, image.clone()])).expect("a variant");
    assert_eq!(rt.resources, [ResSpec::Buffer { format: translate::FORMAT_RT, dst_sel: 0 }, image], "its images stay as they were bound");
    assert_eq!(run_time_spec(&rt), None, "its own variant");
}

/// The wave size by the code alone: 64 lanes unless it saves EXEC in 32 bits.
fn wave64_by_code(insts: &[rdna::Inst]) -> bool {
    !insts.iter().any(|i| i.name().is_some_and(|n| n.ends_with("_saveexec_b32") || n.ends_with("_wrexec_b32")))
}

/// The learned lists a program's dispatches most likely key it with (`Spec::learn`), by what the
/// program shows: a table whose entry comes from any of a buffer's records is learned as soon as
/// that has more than are looked at (`prepare`), as 310 of 380 of GTA VI's such programs had. (Not
/// `Learn::Tables`: 90 of Yōtei's programs with a table nothing lists had all of it bound.)
pub(super) fn guess_learn(plan: &Plan) -> translate::Learn {
    use translate::Learn;
    let pool = |i: usize| {
        let res = &plan.resources[i];
        res.kind == ResKind::ImageTable
            && translate::learned_table(plan, i, Learn::Pools(0))
            && res.table.and_then(|pc| plan.table_picks.get(&pc)).is_some_and(|l| !l.by_branch())
    };
    if super::tune::learn_tables() > 1 && (0..plan.resources.len()).any(pool) { Learn::Pools(0) } else { Learn::No }
}

/// The translation spec of a compute program at `addr` guessed from its
/// shader object (`gpu::precompile`): the user-data count, RSRC2 and thread
/// group size it carries, and its wave size (`wave64`; None: by the code);
/// images by their instructions' dimension as float views, those sampled
/// with a depth comparison as depth views; buffers as `prepare` keys them
/// (unknown for format accesses).
pub(crate) fn guess_compute_spec(addr: u64, insts: &[rdna::Inst], plan: &Plan, code_hash: u64, rsrc2: u32, local: [u32; 3], wave64: Option<bool>) -> Spec {
    let wave64 = wave64.unwrap_or_else(|| wave64_by_code(insts));
    let fmt = format_resources(insts, plan);
    let user_sgprs = ((rsrc2 >> 1) & 0x1F).min(16) as u16;
    let plan_key = code_hash ^ (user_sgprs as u64) << 48 ^ crate::gpu::shaders::plan_mode(code_hash);
    let cmp = super::tune::cmp_emulate().then(|| compare_images(plan_key, insts, plan)).unwrap_or(0);
    let resources = plan
        .resources
        .iter()
        .enumerate()
        .map(|(r, res)| match res.kind {
            // (Stored ones too since 2026-11-18: `FORMAT_RT` packs stores, so the
            // guess no longer picks the commonest format of the stores' width.)
            ResKind::Buffer if reads_format(fmt, plan, r) => ResSpec::Buffer { format: translate::FORMAT_RT, dst_sel: 0 },
            ResKind::Buffer => ResSpec::Buffer { format: 0, dst_sel: 0 },
            ResKind::Global => ResSpec::Global,
            ResKind::Sampler => ResSpec::Sampler,
            ResKind::Image | ResKind::ImageTable | ResKind::RuntimeImage => {
                let dim = insts
                    .iter()
                    .find(|i| i.enc == rdna::Enc::Mimg && plan.inst_res.get(&i.pc).is_some_and(|x| x.0 == r))
                    .map(|i| match i.mimg_dim() {
                        // (Tables' textures are keyed 2D, `key_table_spec`.)
                        0 if res.kind == ResKind::ImageTable && !res.written && dim_by_instructions() && table_dim_keys() => ImageDim::D2,
                        0 => ImageDim::D1,
                        1 => ImageDim::D2,
                        2 if !res.written && res.kind == ResKind::Image => ImageDim::D3OrD2,
                        // (The heap's classes: 1D and multisampled read as 2D.)
                        0 | 6 if res.kind == ResKind::RuntimeImage => ImageDim::D2,
                        4 | 7 if res.kind == ResKind::RuntimeImage => ImageDim::D2Array,
                        2 => ImageDim::D3,
                        3 => ImageDim::Cube,
                        4 => ImageDim::D1Array,
                        5 => ImageDim::D2Array,
                        6 => ImageDim::D2Msaa,
                        _ => ImageDim::D2MsaaArray,
                    })
                    .unwrap_or(ImageDim::D2);
                // As `prepare` decides: images keep depth views without
                // comparison emulation, else only the compared ones.
                let depth = match res.kind {
                    ResKind::ImageTable | ResKind::RuntimeImage => false,
                    _ if !super::tune::cmp_emulate() => true,
                    _ => r < 64 && cmp & (1 << r) != 0,
                };
                let class = if res.kind == ResKind::RuntimeImage { runtime_image_class(insts, plan, r) } else { guess_image_class(insts, plan, r) };
                ResSpec::Image { dim, class, depth, order: 0 }
            }
        })
        .collect();
    Spec { learn: guess_learn(plan), ..compute_spec(addr, code_hash, rsrc2, local, wave64, resources, batchable(addr)) }
}

/// Textures compute programs read as cubes, by what was bound: [a cube, a cube array]. A title's
/// engine makes its views one way: of four titles' 890 such slots 877 were as most before them.
static CUBES: [std::sync::atomic::AtomicU32; 2] = [const { std::sync::atomic::AtomicU32::new(0) }; 2];

/// The wave size of a compute object's dispatches, by its header's dispatch modifier: bit 15 is their
/// initiator's CS_W32_EN (2026-12-29: of ten titles' first translations none against it in starts
/// without a store). None: the header has none.
pub(crate) fn object_wave64(modifier: u32) -> Option<bool> {
    (modifier != 0).then_some(modifier & (1 << 15) == 0)
}

/// The builds a compute program's shader object asks for, the likeliest first, before any dispatch
/// was seen: the one rule for the objects a running title creates (`precompile::run`) and those the
/// launcher's preparation finds in its files (`compbench::precompile_all`).
pub(crate) fn object_builds(addr: u64, insts: &[rdna::Inst], plan: &Plan, code_hash: u64, rsrc2: u32, local: [u32; 3], modifier: u32) -> Vec<Spec> {
    let guess = guess_compute_spec(addr, insts, plan, code_hash, rsrc2, local, object_wave64(modifier));
    let open = open_as_integers(&guess, insts, plan);
    let mut builds = guess_views(guess);
    builds.extend(open);
    with_partial(builds, modifier)
}

/// The partial build beside each of `builds` for a compute object whose dispatches are sized in
/// threads: bit 5 of its dispatch modifier is their initiator's USE_THREAD_DIMENSIONS. Its programs
/// run whole until a size ends inside a workgroup and partial from then on (`mark_thread_sized`);
/// which comes first is chance (in three starts of GTA VI 40 of 47, 28 of 46 and 5 of 28 partial at
/// their first dispatch, of ~900 others none ever).
pub(super) fn with_partial(mut builds: Vec<Spec>, modifier: u32) -> Vec<Spec> {
    if modifier & (1 << 5) != 0 {
        for k in 0..builds.len() {
            let mut partial = builds[k].clone();
            make_partial(&mut partial);
            if !builds.contains(&partial) {
                builds.push(partial);
            }
        }
    }
    builds
}

/// The build with every image integer whose class nothing in the program tells (guessed Float);
/// None: it tells all.
fn open_as_integers(guess: &Spec, insts: &[rdna::Inst], plan: &Plan) -> Option<Spec> {
    let mut other = guess_views(guess.clone()).into_iter().next()?;
    let mut any = false;
    for (r, s) in other.resources.iter_mut().enumerate() {
        if let ResSpec::Image { class, .. } = s {
            if plan.resources[r].kind == ResKind::Image && image_class_by_use(insts, plan, r) == (NumClass::Float, true) {
                *class = NumClass::Uint;
                any = true;
            }
        }
    }
    any.then_some(other)
}

/// Counts what a dispatch's cubes were bound as (`CUBES`).
pub(crate) fn note_cubes(insts: &[rdna::Inst], plan: &Plan, bound: &Spec) {
    let mut seen = std::collections::HashSet::new();
    for i in insts.iter().filter(|i| i.enc == rdna::Enc::Mimg && i.mimg_dim() == 3) {
        let Some(&(r, _)) = plan.inst_res.get(&i.pc) else { continue };
        if !seen.insert(r) || !plan.resources.get(r).is_some_and(|x| x.kind == ResKind::Image && !x.written) {
            continue;
        }
        if let Some(ResSpec::Image { dim: d @ (ImageDim::Cube | ImageDim::CubeArray), .. }) = bound.resources.get(r) {
            CUBES[(*d == ImageDim::CubeArray) as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// The builds made ahead for a guess. Its compared images as colour views first, which most are bound
/// as (of the first specs of four titles' programs 245 of 279 images), then as depth views. Its cubes
/// as most of the title's so far; both ways while none was met.
pub(crate) fn guess_views(guess: Spec) -> Vec<Spec> {
    guess_views_as(guess, CUBES.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed)))
}

fn guess_views_as(guess: Spec, [cubes, arrays]: [u32; 2]) -> Vec<Spec> {
    let with = |g: &Spec, colour: bool, array: bool| {
        let mut g = g.clone();
        for r in &mut g.resources {
            if let ResSpec::Image { dim, depth, .. } = r {
                *depth &= !colour;
                if array && *dim == ImageDim::Cube {
                    *dim = ImageDim::CubeArray;
                }
            }
        }
        g
    };
    let mut views = Vec::new();
    for colour in [true, false] {
        for array in [false, true] {
            let v = with(&guess, colour, array);
            if (array && arrays < cubes || !array && arrays > cubes) && guess.resources.iter().any(|r| matches!(r, ResSpec::Image { dim: ImageDim::Cube, .. })) || views.contains(&v) {
                continue;
            }
            views.push(v);
        }
    }
    views
}

/// The preparation's other guesses of an engine program's spec (`compbench::precompile_all`):
/// image dimensions and depth views its instructions do not settle, which the descriptor decides
/// at run time (the guess report of 2026-11-13: the engine's cube instructions on cube arrays in
/// 341 learned specs, its 2D-array instructions on 2D textures in 309, compared images bound
/// with colour textures). The guess with every cube image as a cube array, with every 2D array as
/// 2D, and with both; each of those and the guess also with every depth view a colour view.
pub(crate) fn guess_dim_variants(guess: &Spec, keyed2d: u64) -> Vec<Spec> {
    // (2D arrays the dispatches key by their instructions, `keyed2d`, are not flipped.)
    let flippable = |i: usize| i >= 64 || keyed2d & (1 << i) == 0;
    let has = |d: ImageDim| guess.resources.iter().enumerate().any(|(i, r)| matches!(r, ResSpec::Image { dim, .. } if *dim == d && (d != ImageDim::D2Array || flippable(i))));
    let flip = |cube: bool, array: bool| {
        let mut s = guess.clone();
        for (i, r) in s.resources.iter_mut().enumerate() {
            if let ResSpec::Image { dim, .. } = r {
                if cube && *dim == ImageDim::Cube {
                    *dim = ImageDim::CubeArray;
                } else if array && *dim == ImageDim::D2Array && flippable(i) {
                    *dim = ImageDim::D2;
                }
            }
        }
        s
    };
    let (cube, array) = (has(ImageDim::Cube), has(ImageDim::D2Array));
    let mut v = Vec::new();
    if cube {
        v.push(flip(true, false));
    }
    if array {
        v.push(flip(false, true));
    }
    if cube && array {
        v.push(flip(true, true));
    }
    // Each also with its compared images' depth views as colour views (a compared image the
    // title binds with a colour texture: the report's depth-view differences, 141 more specs):
    // every combination of up to three of them (the fog scatter's three shadow textures came in
    // three of their eight, 2026-11-15 night), else all of them at once.
    let compared: Vec<usize> = guess.resources.iter().enumerate().filter(|(_, r)| matches!(r, ResSpec::Image { depth: true, .. })).map(|(i, _)| i).collect();
    if !compared.is_empty() {
        let mut all = vec![guess.clone()];
        all.extend(v.iter().cloned());
        let masks: Vec<u32> = if compared.len() <= 3 { (1..(1u32 << compared.len())).collect() } else { vec![(1u32 << compared.len().min(31)) - 1] };
        for s in all {
            for &m in &masks {
                let mut s = s.clone();
                for (k, &i) in compared.iter().enumerate() {
                    if m & (1 << k.min(31)) != 0 {
                        if let Some(ResSpec::Image { depth, .. }) = s.resources.get_mut(i) {
                            *depth = false;
                        }
                    }
                }
                v.push(s);
            }
        }
    }
    v
}

/// The preparation's other guess of any program's spec (`compbench::precompile_all`): images its
/// instructions address as 3D that it also writes (no `ImageDim::D3OrD2` for them), as 2D (the
/// title binds 2D textures there: 29 misses of 26 particle and material programs in a prepared
/// first session, 2026-11-13). None when it has no such image.
pub(crate) fn guess_d3_variant(guess: &Spec) -> Option<Spec> {
    if !guess.resources.iter().any(|r| matches!(r, ResSpec::Image { dim: ImageDim::D3, .. })) {
        return None;
    }
    let mut s = guess.clone();
    for r in s.resources.iter_mut() {
        if let ResSpec::Image { dim, .. } = r {
            if *dim == ImageDim::D3 {
                *dim = ImageDim::D2;
            }
        }
    }
    Some(s)
}

/// The class a stored value's last writer computes it in (`runtime_image_class`): a conversion by
/// its result (`v_cvt_f32_u32` makes a float), else by its operands' type as for loads.
fn store_class_votes(n: &str) -> (u32, u32) {
    if n.starts_with("v_cvt_f32") || n.starts_with("v_cvt_f16") || n.starts_with("v_cvt_pk") && n.contains("_f") {
        return (0, 1);
    }
    if n.starts_with("v_cvt_u32") || n.starts_with("v_cvt_i32") || n.starts_with("v_cvt_u16") || n.starts_with("v_cvt_i16") || n.starts_with("v_cvt_flr_i32") || n.starts_with("v_cvt_rpi_i32") {
        return (1, 0);
    }
    let int = n.contains("_u32") || n.contains("_i32") || n.contains("_b32") || n.contains("_u16") || n.contains("_i16") || n.contains("bfe") || n.contains("bfi") || n.contains("lshl") || n.contains("lshr") || n.contains("ashr") || n.contains("and_") || n.contains("or_") || n.contains("xor") || n.contains("perm");
    let float = !int && (n.contains("_f32") || n.contains("_f16") || n.contains("_f64"));
    (int as u32, float as u32)
}

/// The integer and float votes of what a move or select `j` (at `at`) passes on: its value
/// sources' last writers before it (within 64 instructions), followed through further moves and
/// selects up to `depth` steps (`store_class_votes`); an inline integer constant votes integer,
/// an inline float constant float.
fn passed_on_votes(insts: &[rdna::Inst], at: usize, j: &rdna::Inst, depth: u32) -> (u32, u32) {
    let n = j.name().unwrap_or("");
    let srcs: &[usize] = if n.starts_with("v_cndmask") { &[0, 1] } else { &[0] };
    let (mut iv, mut fv) = (0u32, 0u32);
    for &s in srcs {
        let o = j.src(s) as u32;
        match o {
            128..=208 => iv += 1,
            240..=248 => fv += 1,
            256..=511 => {
                let v = o - 256;
                for (back, w) in insts[..at].iter().rev().take(64).enumerate() {
                    if !matches!(w.enc, rdna::Enc::Vop1 | rdna::Enc::Vop2 | rdna::Enc::Vop3 | rdna::Enc::Vop3p) || w.vdst() as u32 != v {
                        continue;
                    }
                    let Some(wn) = w.name() else { break };
                    if wn.starts_with("v_cmp") || wn.starts_with("v_readlane") || wn.starts_with("v_readfirstlane") {
                        continue;
                    }
                    let (a, b) = if wn.starts_with("v_mov") || wn.starts_with("v_cndmask") {
                        if depth > 0 {
                            passed_on_votes(insts, at - 1 - back, w, depth - 1)
                        } else {
                            (0, 0)
                        }
                    } else {
                        store_class_votes(wn)
                    };
                    iv += a;
                    fv += b;
                    break;
                }
            }
            _ => {}
        }
    }
    (iv, fv)
}

/// The number class of the heap a run-time image is read from, whose T#s only the running program
/// knows (`ResKind::RuntimeImage`, resident tables): it decides what is drawn, so it stays the rule
/// it was when `guess_image_class` got a better one (2026-12-29).
///
/// An image's number class as its program uses it (`guess_compute_spec`; the class itself comes
/// from the descriptor's format at run time): an image the program only loads from or stores to,
/// whose loaded words feed integer operations first, or whose stored words integer operations
/// computed last (bit operations, integer arithmetic and compares, a conversion from an
/// integer), is guessed Uint; anything else Float. (The guess report:
/// the engine's images read with image_load alone were Uint in 952 specs and Float in 1,050.)
fn runtime_image_class(insts: &[rdna::Inst], plan: &Plan, r: usize) -> NumClass {
    let on_r = |i: &rdna::Inst| i.enc == rdna::Enc::Mimg && plan.inst_res.get(&i.pc).is_some_and(|x| x.0 == r);
    let mut loads = insts.iter().enumerate().filter(|(_, i)| on_r(i)).peekable();
    if loads.peek().is_none() {
        return NumClass::Float;
    }
    let (mut int_votes, mut float_votes) = (0u32, 0u32);
    // (What stored words' moves and selects pass on: decides only when nothing else voted.)
    let (mut passed_int, mut passed_float) = (0u32, 0u32);
    // (The class an instruction computes in, by its name: integer, float, or neither.)
    let class_of = |n: &str| -> (bool, bool) {
        let int = n.contains("_u32") || n.contains("_i32") || n.contains("_b32") || n.contains("_u16") || n.contains("_i16") || n.contains("bfe") || n.contains("bfi") || n.contains("lshl") || n.contains("lshr") || n.contains("ashr") || n.contains("and_") || n.contains("or_") || n.contains("xor") || n.contains("perm") || n.starts_with("v_cvt_f32_u") || n.starts_with("v_cvt_f32_i") || n.starts_with("v_cvt_f32_ubyte");
        let float = !int && (n.contains("_f32") || n.contains("_f16") || n.contains("_f64"));
        (int, float)
    };
    for (k, i) in insts.iter().enumerate().filter(|(_, i)| on_r(i)) {
        let Some(name) = i.name() else { return NumClass::Float };
        if !name.starts_with("image_load") || name.contains("d16") {
            if !name.starts_with("image_store") || name.contains("d16") {
                // Sampled or anything else: as before.
                return NumClass::Float;
            }
            // A stored image (2026-11-18): the class its stored words' last writers compute in
            // (cs 0x8026f4100 packs its four words with shifts and ors into a Uint image; guessed
            // Float, its 192,061-word program compiled at a new player's start, 2.3 s).
            let first = i.vdst() as u32;
            let count = i.mimg_dmask().count_ones().max(1);
            let mut found = 0u32;
            for (back, j) in insts[..k].iter().rev().take(64).enumerate() {
                if !matches!(j.enc, rdna::Enc::Vop1 | rdna::Enc::Vop2 | rdna::Enc::Vop3 | rdna::Enc::Vop3p) {
                    continue;
                }
                let Some(n) = j.name() else { continue };
                if n.starts_with("v_cmp") || n.starts_with("v_readlane") || n.starts_with("v_readfirstlane") {
                    continue;
                }
                let d = j.vdst() as u32;
                if d < first || d >= first + count || found & (1 << (d - first)) != 0 {
                    continue;
                }
                found |= 1 << (d - first);
                // (Moves and selects pass a value on: the values they pass vote, followed two
                // steps back (2026-11-19: the BC3 face encoder cs 0x8026ec300 stores words its
                // selects pick from bit operations; with no vote it was guessed Float, and its
                // first dispatch compiled in place).)
                if n.starts_with("v_mov") || n.starts_with("v_cndmask") {
                    let (int, float) = passed_on_votes(insts, k - 1 - back, j, 2);
                    passed_int += int;
                    passed_float += float;
                } else {
                    let (int, float) = store_class_votes(n);
                    int_votes += int;
                    float_votes += float;
                }
                if found == (1u32 << count) - 1 {
                    break;
                }
            }
            continue;
        }
        // The loaded VGPRs and the first instructions after the load that read one of them.
        let first = i.vdst() as u32;
        let count = i.mimg_dmask().count_ones().max(1);
        let reads = |j: &rdna::Inst| -> bool {
            let srcs: &[usize] = match j.enc {
                rdna::Enc::Vop1 => &[0],
                rdna::Enc::Vop2 | rdna::Enc::Vopc => &[0, 1],
                rdna::Enc::Vop3 | rdna::Enc::Vop3p => &[0, 1, 2],
                _ => &[],
            };
            srcs.iter().any(|&s| {
                let o = j.src(s) as u32;
                o >= 256 && (o - 256) >= first && (o - 256) < first + count
            })
        };
        let mut seen = 0;
        for j in insts[k + 1..].iter().take(64) {
            if !reads(j) {
                continue;
            }
            let Some(n) = j.name() else { break };
            let (int, float) = class_of(n);
            if int {
                int_votes += 1;
            } else if float {
                float_votes += 1;
            }
            seen += 1;
            if seen >= 3 {
                break;
            }
        }
    }
    if int_votes == 0 && float_votes == 0 {
        (int_votes, float_votes) = (passed_int, passed_float);
    }
    if int_votes > float_votes { NumClass::Uint } else { NumClass::Float }
}

/// Whether an instruction hands a word on as it is: what it is used as shows at its result.
fn passes_on(n: &str) -> bool {
    ["v_mov_b32", "v_movrel", "v_cndmask", "v_readfirstlane", "v_readlane", "v_writelane", "v_swap", "v_perm"].iter().any(|p| n.starts_with(p))
}

/// What an instruction computes in, by its name: Some(true) integers, Some(false) floats, None
/// neither. `result`: what it gives, else what it reads (a conversion has one of each, the result's
/// type first in its name).
fn computes_in(n: &str, result: bool) -> Option<bool> {
    let types = |n: &str| n.split('_').filter_map(|p| match (p.as_bytes().first()?, p.get(1..)?) {
        (b'u' | b'i', "8" | "16" | "24" | "32" | "64") => Some(true),
        (b'f', "16" | "32" | "64") => Some(false),
        _ => None,
    }).collect::<Vec<_>>();
    if n.starts_with("v_cvt") {
        if n.contains("ubyte") {
            return Some(!result);
        }
        // (Those named for how they round read floats: `v_cvt_rpi_i32_f32`.)
        let t = types(n);
        return if result { t.first().copied() } else { t.last().copied() };
    }
    const BITS: [&str; 18] = ["bfe", "bfi", "bfm", "bcnt", "mbcnt", "ffb", "alignbit", "alignbyte", "sad", "lshl", "lshr", "ashr", "bfrev", "_not_", "xor", "xnor", "_and_", "or_b32"];
    if BITS.iter().any(|b| n.contains(b)) || n.contains("_or3_") {
        return Some(true);
    }
    let t = types(n);
    if t.contains(&true) {
        return Some(true);
    }
    (t.contains(&false) || ["cube", "interp", "mad_mix", "fma"].iter().any(|f| n.contains(f))).then_some(false)
}

/// Source `k` of a VALU instruction as its 9-bit operand: with SDWA and DPP forms the first one is in
/// the word after it (SDWA's may be a scalar or a constant, by its S0 bit; so may its second, S1).
fn valu_source(i: &rdna::Inst, k: usize) -> u32 {
    match (i.ext, k) {
        (rdna::Ext::Sdwa(w), 0) if w & 1 << 23 != 0 => w & 0xFF,
        (rdna::Ext::Sdwa(w), 1) if w & 1 << 31 != 0 => (i.src(1) as u32) & 0xFF,
        (rdna::Ext::Sdwa(w), 0) => 256 + (w & 0xFF),
        (rdna::Ext::Dpp16(w), 0) | (rdna::Ext::Dpp8(w, _), 0) => 256 + (w & 0xFF),
        _ => i.src(k) as u32,
    }
}

/// The VGPRs of a VALU instruction's sources (with the word after it in SDWA and DPP forms).
fn vgpr_sources(i: &rdna::Inst) -> [Option<u32>; 3] {
    let n = match i.enc {
        rdna::Enc::Vop1 => 1,
        rdna::Enc::Vop2 | rdna::Enc::Vopc => 2,
        rdna::Enc::Vop3 | rdna::Enc::Vop3p => 3,
        _ => 0,
    };
    std::array::from_fn(|k| {
        if k >= n {
            return None;
        }
        valu_source(i, k).checked_sub(256)
    })
}

/// The VGPR a VALU instruction writes (none: a compare).
fn vgpr_result(i: &rdna::Inst, n: &str) -> Option<u32> {
    (matches!(i.enc, rdna::Enc::Vop1 | rdna::Enc::Vop2 | rdna::Enc::Vop3 | rdna::Enc::Vop3p) && !n.starts_with("v_cmp") && !n.starts_with("v_readfirstlane") && !n.starts_with("v_readlane")).then(|| i.vdst() as u32)
}

/// The VGPRs a load that is no image's writes, by its name.
fn loaded_words(n: &str) -> u32 {
    let wide: u32 = if n.contains("64") { 2 } else { 1 };
    let words = match n.rsplit('_').next().unwrap_or("") {
        "dwordx2" | "xy" => 2,
        "dwordx3" | "xyz" => 3,
        "dwordx4" | "xyzw" => 4,
        _ => wide,
    };
    // (Halves share registers; `ds_read2` gives two values.)
    if n.contains("d16") { words.div_ceil(2) } else if n.contains("_read2") { 2 * wide } else { words }
}

/// Whether an instruction asks if a word is all zeros or all ones: whether it was ever written, in
/// any format. (GTA VI's float textures compared so were taken for integers in 70 programs.)
fn asks_if_cleared(i: &rdna::Inst, n: &str) -> bool {
    n.starts_with("v_cmp") && ["_eq_u32", "_ne_u32", "_lg_u32", "_eq_i32", "_ne_i32", "_lg_i32"].iter().any(|c| n.contains(c)) && (0..2).any(|k| matches!(valu_source(i, k), 128 | 193))
}

/// The VGPRs an image or buffer load writes.
fn loaded_vgprs(i: &rdna::Inst, n: &str) -> Option<std::ops::Range<u32>> {
    let count = match i.enc {
        rdna::Enc::Mimg if n.contains("gather4") => 4,
        rdna::Enc::Mimg if !n.contains("store") && !n.contains("atomic") => i.mimg_dmask().count_ones().max(1),
        rdna::Enc::Mubuf | rdna::Enc::Mtbuf | rdna::Enc::Ds | rdna::Enc::Flat | rdna::Enc::Global if n.contains("load") || n.contains("_read") => loaded_words(n),
        _ => return None,
    };
    Some(i.vdst() as u32..i.vdst() as u32 + count)
}

/// Instructions looked at from a load on, and back from a store.
const USES_AFTER: usize = 600;
const USES_BEFORE: usize = 400;

/// What the words loaded into the VGPRs `regs` by `insts[k]` are read as, through moves and selects:
/// (integer, float) readers, in program order until none holds one of them. (Until 2026-12-29 the
/// first three readers of the 64 instructions after it voted, and a move counted as an integer's:
/// 75% of GTA VI's loaded images right against 95%, and 10% of its programs by size against 89%.)
fn loaded_votes(insts: &[rdna::Inst], k: usize, regs: std::ops::Range<u32>) -> (u32, u32) {
    let mut held = [false; 256];
    let mut left = 0;
    for r in regs.filter(|&r| r < 256) {
        held[r as usize] = true;
        left += 1;
    }
    let (mut int, mut float) = (0, 0);
    for i in insts[k + 1..].iter().take(USES_AFTER) {
        if left == 0 {
            break;
        }
        let Some(n) = i.name() else { continue };
        let (mut out, mut passed) = (loaded_vgprs(i, n), false);
        if n.starts_with("v_") {
            out = vgpr_result(i, n).map(|r| r..r + 1);
            if vgpr_sources(i).into_iter().flatten().any(|r| held[(r & 255) as usize]) {
                passed = passes_on(n);
                match computes_in(n, false) {
                    _ if passed || asks_if_cleared(i, n) => {}
                    Some(true) => int += 1,
                    Some(false) => float += 1,
                    None => {}
                }
            }
        }
        for r in out.into_iter().flatten().filter(|&r| r < 256) {
            let h = &mut held[r as usize];
            if *h != passed {
                *h = passed;
                left = if passed { left + 1 } else { left - 1 };
            }
        }
    }
    (int, float)
}

/// What computed the words the store `insts[k]` takes from the VGPRs `regs`, through moves and
/// selects: (integer, float) writers. A word that was loaded says nothing.
fn stored_votes(insts: &[rdna::Inst], k: usize, regs: std::ops::Range<u32>) -> (u32, u32) {
    let mut need: std::collections::HashSet<u32> = regs.collect();
    let (mut int, mut float) = (0, 0);
    for i in insts[..k].iter().rev().take(USES_BEFORE) {
        if need.is_empty() {
            break;
        }
        let Some(n) = i.name() else { continue };
        if let Some(l) = loaded_vgprs(i, n) {
            l.for_each(|r| {
                need.remove(&r);
            });
            continue;
        }
        let Some(r) = vgpr_result(i, n).filter(|r| n.starts_with("v_") && need.contains(r)) else { continue };
        if passes_on(n) {
            // (A select may write some of its lanes only: what was there before counts too.)
            if !n.starts_with("v_cndmask") {
                need.remove(&r);
            }
            need.extend(vgpr_sources(i).into_iter().flatten());
            continue;
        }
        need.remove(&r);
        match computes_in(n, true) {
            Some(true) => int += 1,
            Some(false) => float += 1,
            None => {}
        }
    }
    (int, float)
}

/// What a program does with a resource, for what its descriptor doesn't say: an empty slot, or a
/// shader object whose dispatches have not come yet (`guess_compute_spec`).
#[derive(Clone, Copy)]
pub(super) struct Use {
    /// `single_use_format`, of a buffer.
    pub format: Option<(u8, u16)>,
    /// `guess_image_class`, of an image.
    pub class: NumClass,
}

/// The class of an image by its use, unless earlier runs built its program for Float alone there
/// (`built`: bit 0 Float, bit 1 integers): stores made before 2026-12-29 have empty slots so, and
/// their builds would all be made again in the first run after an update.
fn class_as_built(used: NumClass, built: u8) -> NumClass {
    if built == 1 { NumClass::Float } else { used }
}

/// The programs a compute plan's key (`plan_mode`) can be of: (code hash, user SGPRs).
pub(crate) fn plan_key_codes(plan_key: u64) -> impl Iterator<Item = (u64, u16)> {
    [GpuLoads::Cpu, GpuLoads::Data, GpuLoads::Vsharps].into_iter().flat_map(move |m| (0..=16u16).map(move |n| (plan_key ^ (n as u64) << 48 ^ salt_of(m), n)))
}

/// Each resource's `Use`, once a plan (every thread; the preparations keep it with theirs).
pub(super) fn uses(plan_key: u64, insts: &[rdna::Inst], plan: &Plan) -> Arc<Vec<Use>> {
    static USES: [parking_lot::Mutex<Option<super::fx::Map<u64, Arc<Vec<Use>>>>>; 16] = [const { parking_lot::Mutex::new(None) }; 16];
    thread_local! {
        static MINE: std::cell::RefCell<super::fx::Map<u64, Arc<Vec<Use>>>> = std::cell::RefCell::new(super::fx::Map::default());
    }
    MINE.with(|m| {
        m.borrow_mut()
            .entry(plan_key)
            .or_insert_with(|| {
                let shard = &USES[((plan_key ^ (plan_key >> 29)) % 16) as usize];
                if let Some(v) = shard.lock().as_ref().and_then(|m| m.get(&plan_key).cloned()) {
                    return v;
                }
                let built = super::precompile::built_classes(plan_key);
                let v: Arc<Vec<Use>> = Arc::new((0..plan.resources.len()).map(|r| match plan.resources[r].kind {
                    ResKind::Buffer => Use { format: single_use_format(insts, plan, r), class: NumClass::Float },
                    ResKind::Image => Use { format: None, class: class_as_built(guess_image_class(insts, plan, r), built.get(r).copied().unwrap_or(0)) },
                    _ => Use { format: None, class: NumClass::Float },
                }).collect());
                shard.lock().get_or_insert_with(Default::default).insert(plan_key, v.clone());
                v
            })
            .clone()
    })
}

/// The format and swizzle a formatted buffer that is only loaded, one component at a time, has by
/// what its program does with the value: one 32-bit integer or one 16-bit float. None for others.
pub(crate) fn single_use_format(insts: &[rdna::Inst], plan: &Plan, r: usize) -> Option<(u8, u16)> {
    let (mut int, mut float) = (0, 0);
    let mut loads = 0;
    for (k, i) in insts.iter().enumerate().filter(|(_, i)| plan.inst_res.get(&i.pc).is_some_and(|x| x.0 == r)) {
        let n = i.name()?;
        let n = n.strip_prefix('t').unwrap_or(n);
        if !n.contains("_format_") {
            continue;
        }
        if n != "buffer_load_format_x" {
            return None;
        }
        loads += 1;
        let v = loaded_votes(insts, k, i.vdst() as u32..i.vdst() as u32 + 1);
        int += v.0;
        float += v.1;
    }
    (loads > 0).then_some(if float > int { (13, 0o1004) } else { (20, 0o1004) })
}

/// An image's number class as its program uses it (`guess_compute_spec`; the class itself comes
/// from the descriptor's format at run time): Uint where the words it loads are read as integers at
/// least as often as as floats, or those it stores were computed so (`loaded_votes`,
/// `stored_votes`), and where it counts in them (integer atomics); anything else Float. Textures
/// read with a filter are Float. Signed ones can't be told: the bits are the same.
fn guess_image_class(insts: &[rdna::Inst], plan: &Plan, r: usize) -> NumClass {
    image_class_by_use(insts, plan, r).0
}

/// `guess_image_class`, and whether nothing in the program tells: words it only copies from an image
/// to another, or constants it clears one with.
fn image_class_by_use(insts: &[rdna::Inst], plan: &Plan, r: usize) -> (NumClass, bool) {
    let (mut int, mut float) = (0, 0);
    let (mut sampled, mut touched) = (false, false);
    for (k, i) in insts.iter().enumerate().filter(|(_, i)| i.enc == rdna::Enc::Mimg && plan.inst_res.get(&i.pc).is_some_and(|x| x.0 == r)) {
        let Some(name) = i.name() else { return (NumClass::Float, false) };
        if name.contains("d16") {
            return (NumClass::Float, false);
        }
        if name.starts_with("image_atomic") {
            return (if name.contains("fmin") || name.contains("fmax") || name.contains("fcmp") { NumClass::Float } else { NumClass::Uint }, false);
        }
        let regs = i.vdst() as u32..i.vdst() as u32 + i.mimg_dmask().count_ones().max(1);
        let v = if name.starts_with("image_store") {
            stored_votes(insts, k, regs)
        } else if name.starts_with("image_load") {
            loaded_votes(insts, k, regs)
        } else if name.starts_with("image_gather4_lz") || name.starts_with("image_sample_lz") {
            // (Integer textures are read so too, unfiltered.)
            sampled = true;
            loaded_votes(insts, k, loaded_vgprs(i, name).unwrap_or(regs))
        } else if name.starts_with("image_get_resinfo") {
            continue;
        } else {
            return (NumClass::Float, false);
        };
        touched = true;
        int += v.0;
        float += v.1;
    }
    let class = if int > 0 && if sampled { float == 0 } else { int >= float } { NumClass::Uint } else { NumClass::Float };
    (class, touched && !sampled && int == 0 && float == 0)
}

/// The key spec (code base left out) `prepare_ngg` makes for the vertex
/// program at `addr` drawn with these registers and descriptors, under the
/// current switches (None while vertex dumps are on: they depend on the
/// code).
pub(crate) fn vertex_spec(addr: u64, user_sgprs: u16, wave64: bool, base_instance_sgpr: Option<u16>, resources: Vec<ResSpec>, pos_xform: u32) -> Option<Spec> {
    if super::capture::vs_dump().is_some() || super::capture::vs_dump_for(addr).is_some() {
        return None;
    }
    let _ = addr;
    Some(Spec {
        stage: Stage::Vertex,
        user_sgprs,
        user_base: 8,
        code_base: 0,
        wave64,
        ps_input_addr: 0,
        ps_inputs: Vec::new(),
        barycentric: false,
        bary_gs: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: [1, 1, 1],
        cs_rsrc2: 0,
        resources,
        binding_base: 0,
        probe: None,
        dump: None,
        force_dispatcher: super::tune::block_chain() == 0,
        dispatcher_for_loops: super::tune::block_chain() == 2,
        dom_nest: super::tune::block_chain() == 3,
        reg_vars: super::tune::reg_vars(),
        lane_guards: true,
        mip_views: super::tune::mip_views(),
        lod_stats: matches!(super::tune::lod_stats(), 3 | 4),
        lod_lean: super::tune::lod_stats() == 4,
        learn: translate::Learn::No,
        early_tests: false,
        early_ok: false,
        depth_side: Default::default(),
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        tr_set: tr_set_in_force(),
        sg_waves: false,
        sg_appends: false,
        known_active: true,
        hw_bounds: super::tune::hw_bounds_on(),
        bvh_miss: false,
        bvh_hw: false,
        base_instance_sgpr,
        sgpr_pc: super::tune::sgpr_pc().then_some(translate::sgpr_pc_offset(Stage::Vertex)),
        addresses: false,
        batched: false,
        write_marks: marks_wanted(),
        marks_untouched: !super::tune::mark_touch(),
        touch_test: touch_test_wanted(),
        mark_twice: marks_wanted() && super::tune::tr_ballast() & 1 != 0,
        touch_twice: marks_wanted() && super::tune::tr_ballast() & 4 != 0,
        part_twice: marks_wanted() && super::tune::tr_ballast() & 8 != 0,
        dep_loads: super::tune::tr_ballast() & 2 != 0,
        marks_part: marks_part_wanted(),
        marks_held: marks_held_wanted(),
        marks_lean: marks_lean_wanted(),
        sgpr_ubo: super::tune::sgpr_ubo(),
        gpu_loads: 0,
        gpu_res: 0,
        pt_linear: false,
        lds_device: false,
        pops_interlock: false,
        ms_real: super::images::ms_real(),
        wave_sg64: false,
        pair_waves: false,
        partial: false,
        outlier: vs_outlier().and_then(|t| program_hash(addr).ok().map(|h| (outlier_low(h).unwrap_or(t), outlier_named(h, addr)))),
        pos_xform,
        ngg_mesh: false,
        fused_back: 0,
        tess: 0,
    })
}

/// The key spec `prepare_ps` makes for the pixel program at `addr` drawn
/// with these registers and descriptors, under the current switches
/// (`measure`: a draw measuring LOD statistics in rotation).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pixel_spec(addr: u64, user_sgprs: u16, wave64: bool, ps_input_addr: u32, ps_inputs: Vec<PsInput>, mrt: [MrtSpec; 8], early_tests: bool, early_ok: bool, depth_side: translate::DepthSide, resources: Vec<ResSpec>, measure: bool) -> Spec {
    let lod = matches!(super::tune::lod_stats(), 3 | 4) && (early_tests || early_ok || late_stats(measure));
    Spec {
        stage: Stage::Fragment,
        user_sgprs,
        user_base: 0,
        code_base: 0,
        wave64,
        ps_input_addr,
        ps_inputs,
        barycentric: super::hal::caps().barycentric,
        bary_gs: super::hal::caps().bary_gs,
        mrt,
        cs_local_size: [1, 1, 1],
        cs_rsrc2: 0,
        resources,
        binding_base: PS_BINDING_BASE,
        probe: probe_for(addr),
        dump: None,
        force_dispatcher: super::tune::block_chain() == 0,
        dispatcher_for_loops: super::tune::block_chain() == 2,
        dom_nest: super::tune::block_chain() == 3,
        reg_vars: super::tune::reg_vars(),
        lane_guards: true,
        mip_views: super::tune::mip_views(),
        lod_stats: lod,
        lod_lean: lod && super::tune::lod_stats() == 4,
        learn: translate::Learn::No,
        early_tests,
        early_ok,
        depth_side,
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        tr_set: tr_set_in_force(),
        sg_waves: false,
        sg_appends: false,
        known_active: true,
        hw_bounds: super::tune::hw_bounds_on(),
        bvh_miss: false,
        bvh_hw: false,
        base_instance_sgpr: None,
        sgpr_pc: super::tune::sgpr_pc().then_some(translate::sgpr_pc_offset(Stage::Fragment)),
        addresses: false,
        batched: false,
        write_marks: marks_wanted(),
        marks_untouched: !super::tune::mark_touch(),
        touch_test: touch_test_wanted(),
        mark_twice: marks_wanted() && super::tune::tr_ballast() & 1 != 0,
        touch_twice: marks_wanted() && super::tune::tr_ballast() & 4 != 0,
        part_twice: marks_wanted() && super::tune::tr_ballast() & 8 != 0,
        dep_loads: super::tune::tr_ballast() & 2 != 0,
        marks_part: marks_part_wanted(),
        marks_held: marks_held_wanted(),
        marks_lean: marks_lean_wanted(),
        sgpr_ubo: super::tune::sgpr_ubo(),
        gpu_loads: 0,
        gpu_res: 0,
        pt_linear: false,
        lds_device: false,
        pops_interlock: false,
        ms_real: super::images::ms_real(),
        wave_sg64: false,
        pair_waves: false,
        partial: false,
        outlier: None,
        pos_xform: 0,
        ngg_mesh: false,
        fused_back: 0,
        tess: 0,
    }
}

/// The key spec (code base left out) `prepare_compute` makes for the
/// compute program at `addr` (code hash `code_hash`) dispatched with these
/// registers and descriptors, under the current switches.
/// (`batched`: translated for runs of consecutive dispatches, as a program
/// `batchable` is: learned with its spec, or the program's state now.)
/// The specs a learned compute spec (`compute_spec`) stands for at
/// dispatch: with compute LOD statistics in rotation (`cs_lod_rotation`)
/// most dispatches are prepared without them and one in `tune lod_cs` with
/// them (`lodstats::rotate`), so the precompile makes both, the one without
/// first (it made only the one with them from 2026-11-05 on: a variant of
/// most programs compiled at first use unless the pipeline store held it,
/// FINDINGS.md 2026-11-06); else the spec alone.
pub(crate) fn dispatch_variants(spec: Spec) -> Vec<Spec> {
    if spec.stage == Stage::Compute && spec.lod_stats && !spec.batched && cs_lod_rotation() {
        let mut rotated = spec.clone();
        rotated.lod_stats = false;
        rotated.lod_lean = false;
        vec![rotated, spec]
    } else {
        vec![spec]
    }
}

/// Those of `dispatch_variants` made ahead of use, by every way that builds ahead (the pause before
/// play and the background preparation): the one every first use has. The measuring one a dispatch
/// asks for itself, in the background, and runs the plain one until then. The background preparation
/// made both of every recipe: a second start of GTA VI on a full store built 1,213 pipelines (1,086 s
/// of threads) beside the game that no dispatch had asked for (2026-12-29). `DS_LOD_CS_WAIT=1`: both,
/// since dispatches wait for the measuring one then.
pub(crate) fn variants_ahead(spec: Spec) -> Vec<Spec> {
    ahead_of(dispatch_variants(spec), lod_cs_wait())
}

fn ahead_of(mut variants: Vec<Spec>, all: bool) -> Vec<Spec> {
    if !all {
        variants.truncate(1);
    }
    variants
}

#[cfg(test)]
#[test]
fn only_the_first_uses_variant_is_made_ahead() {
    let measuring = Spec { lod_stats: true, ..Spec::compute([8, 8, 1]) };
    let plain = Spec { lod_stats: false, ..measuring.clone() };
    let both = vec![plain.clone(), measuring];
    assert_eq!(ahead_of(both.clone(), true), both, "dispatches wait for the measuring one");
    assert_eq!(ahead_of(both, false), [plain.clone()], "the plain one, which comes first");
    assert_eq!(ahead_of(vec![plain.clone()], false), [plain]);
}

/// Its last workgroup may be partial. (Lanes off from the start: not the modes that take a subgroup's
/// lanes as all on, nor batches, whose later commands' data is copied without the size. Waves that
/// are subgroups, `Spec::wave_sg64`, stay: there EXEC starts as a ballot of the lanes inside.)
pub(super) fn make_partial(spec: &mut Spec) {
    spec.partial = true;
    spec.sg_waves = false;
    spec.sg_appends = false;
    spec.batched = false;
    spec.addresses = false;
}

pub(crate) fn compute_spec(addr: u64, code_hash: u64, rsrc2: u32, local: [u32; 3], wave64: bool, resources: Vec<ResSpec>, batched: bool) -> Spec {
    let batched = cs_batch_enabled(super::tune::batch_cs() && batched, code_hash, unbatch_tess_morph_interior());
    let mut spec = Spec {
        stage: Stage::Compute,
        user_sgprs: ((rsrc2 >> 1) & 0x1F).min(16) as u16,
        user_base: 0,
        code_base: 0,
        wave64,
        ps_input_addr: 0,
        ps_inputs: Vec::new(),
        barycentric: false,
        bary_gs: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: local,
        cs_rsrc2: rsrc2,
        resources,
        binding_base: 0,
        probe: probe_for(addr),
        dump: dump_for(addr),
        force_dispatcher: super::tune::block_chain() == 0,
        dispatcher_for_loops: super::tune::block_chain() == 2,
        dom_nest: super::tune::block_chain() == 3,
        reg_vars: super::tune::reg_vars(),
        lane_guards: true,
        mip_views: super::tune::mip_views(),
        lod_stats: matches!(super::tune::lod_stats(), 3 | 4),
        lod_lean: super::tune::lod_stats() == 4,
        learn: translate::Learn::No,
        early_tests: false,
        early_ok: false,
        depth_side: Default::default(),
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        tr_set: tr_set_in_force(),
        sg_waves: false,
        sg_appends: false,
        known_active: true,
        hw_bounds: super::tune::hw_bounds_on(),
        bvh_miss: false,
        bvh_hw: false,
        base_instance_sgpr: None,
        sgpr_pc: super::tune::sgpr_pc().then_some(translate::sgpr_pc_offset(Stage::Compute)),
        addresses: batched,
        batched,
        write_marks: marks_wanted(),
        marks_untouched: !super::tune::mark_touch(),
        touch_test: touch_test_wanted(),
        mark_twice: marks_wanted() && super::tune::tr_ballast() & 1 != 0,
        touch_twice: marks_wanted() && super::tune::tr_ballast() & 4 != 0,
        part_twice: marks_wanted() && super::tune::tr_ballast() & 8 != 0,
        dep_loads: super::tune::tr_ballast() & 2 != 0,
        marks_part: marks_part_wanted(),
        marks_held: marks_held_wanted(),
        marks_lean: marks_lean_wanted(),
        sgpr_ubo: super::tune::sgpr_ubo(),
        gpu_loads: 0,
        gpu_res: 0,
        pt_linear: false,
        lds_device: false,
        pops_interlock: false,
        ms_real: super::images::ms_real(),
        wave_sg64: false,
        pair_waves: false,
        partial: false,
        outlier: None,
        pos_xform: 0,
        ngg_mesh: false,
        fused_back: 0,
        tess: 0,
    };
    spec.lds_device = lds_in_device_memory(rsrc2);
    apply_modes(&mut spec, code_hash);
    spec
}
/// R2 (`tune r2`): what `prepare` looks up per plan (its analysis, the
/// reader's sizes, the format, store-format, 3D-or-2D and compared-image
/// masks, the latest translation), kept per thread in one direct-mapped
/// record (seven map lookups a stage before). Every field is fixed per plan
/// key except the latest translation and the sizes, which only this
/// thread's preparations change; a record evicted by another plan is made
/// again from the maps.
#[derive(Default)]
struct PlanRec {
    key: u64,
    plan: Option<std::rc::Rc<Arc<Plan>>>,
    hints: [u32; 3],
    hints_known: bool,
    fmt: Option<u64>,
    dim3: Option<u64>,
    /// `d2_resources` (2D-addressed, 2D-array-addressed).
    dim2: Option<(u64, u64)>,
    cmp: Option<u64>,
    /// The resources of `picked_whole` (a bit each, the first 64).
    whole: Option<u64>,
    /// `PickGroup::of`.
    group: Option<Option<std::rc::Rc<PickGroup>>>,
    last_tr: Option<Arc<Local<Translated>>>,
    /// The stage template number `last_tr`'s spec came from (0: unknown).
    last_tmpl: u64,
    /// `image_facts` by resource, as they were asked for.
    images: Vec<Option<ImageFacts>>,
}

/// What a plan alone says of an image or image table: worked out once and kept in its record, as
/// GTA VI's materials ask for each of theirs at each draw.
#[derive(Clone, Copy)]
pub(super) struct ImageFacts {
    /// `table_keyed`.
    keyed: Option<ImageDim>,
    sampled: bool,
    /// `table_dim`.
    dim: ImageDim,
    /// Another resource reads the same table in another dimension.
    mixed: bool,
}

/// A read-only image table's base, its entries (at most `IMAGE_TABLE_LEN`), whether they stop at the
/// first that is no usable T#, and whether the table has more than are bound (`cut`): from its V#
/// or 2-word pointer `w` (the full path's and the lean lane's, `table_entries`).
pub(super) struct TableShape {
    pub tbase: u64,
    pub n: u64,
    pub stop: bool,
    pub cut: bool,
}

/// A proven finite list can name distinct images. Workgroup-derived lists
/// remain restricted to views of the first image. Each storage binding still
/// uses the lead descriptor's format, dimensional type and component mapping.
fn written_table_compatible(t: &Tsharp, lead: &Tsharp, finite: bool) -> bool {
    t.has_address() && (finite || t.base == lead.base)
        && (t.format, t.ty, t.dst_sel) == (lead.format, lead.ty, lead.dst_sel)
}

#[test]
fn finite_storage_table_keeps_distinct_compatible_images() {
    let image = |base: u32, format: u32, ty: u32, sel: u32| Tsharp::decode(&[base, format << 20, 0, ty << 28 | sel, 0, 0, 0, 0]);
    let lead = image(0x1000, 13, 9, 0x204);
    let other = image(0x2000, 13, 9, 0x204);
    assert!(written_table_compatible(&other, &lead, true));
    assert!(!written_table_compatible(&other, &lead, false));
    assert!(written_table_compatible(&lead, &lead, false));
    for t in [image(0, 13, 9, 0x204), image(0x2000, 14, 9, 0x204),
        image(0x2000, 13, 8, 0x204), image(0x2000, 13, 9, 0x20c)] {
        assert!(!written_table_compatible(&t, &lead, true));
    }
}

pub(super) fn table_shape(res: &rdna::analysis::Resource, w: &[u32; 8]) -> TableShape {
    let len = rdna::translate::IMAGE_TABLE_LEN as u64;
    // More entries than are bound: the last one bound stands for all past it
    // (`table_index`), which are other textures.
    let mut cut = false;
    let (tbase, n, stop) = if res.dwords.len() == 2 {
        let b = w[0] as u64 | ((w[1] as u64) << 32);
        match res.extent {
            Some(e) => (b, (e as u64 / 32).min(len), false),
            None => (b, 32.min(len), true),
        }
    } else {
        let v = Vsharp::decode(w);
        let l = &res.layout;
        // Entries whose whole T# lies in the V#'s range.
        let n = v.extent().checked_sub(l.start as u64 + if l.r128 { 16 } else { 32 }).map_or(0, |room| room / l.stride as u64 + 1);
        let n = n.min(l.count.map_or(u64::MAX, |c| c as u64));
        cut = n > len;
        (v.base, n.min(len), false)
    };
    TableShape { tbase, n, stop, cut }
}

#[test]
fn r128_table_keeps_the_final_sixteen_byte_descriptor() {
    use rdna::analysis::{Prov, ResKind, Resource, TableLayout};
    let mut r = Resource { kind: ResKind::ImageTable, dwords: vec![Prov::Const(0); 4], written: false, read: true,
        formatted: false, atomic: false, table: None, extent: None,
        layout: TableLayout { start: 0x80, stride: 0x3f8, add: -0x80, count: None, r128: true },
        dim: 1, runtime: false, open: false, picked: false };
    // A byte-addressed V# ending at the second 16-byte descriptor: the following words are absent.
    let words = [0x1000, 1 << 16, 0x80 + 0x3f8 + 16, 0, 0, 0, 0, 0];
    assert_eq!(table_shape(&r, &words).n, 2);
    r.layout.r128 = false;
    assert_eq!(table_shape(&r, &words).n, 1, "an eight-word descriptor does not fit there");
}

/// The entries of a table's T#s `read` (None: no texture) that its view can hold, the others as
/// none, and the dimension and format that lead it. `res_dim`: `Resource::dim`; `stop`: as
/// `TableShape::stop`.
fn table_picks_of(read: Vec<Option<Tsharp>>, res_dim: u8, facts: ImageFacts, stop: bool) -> (Vec<Option<Tsharp>>, Option<(ImageDim, u16)>) {
    #[cfg(test)]
    let _filter_part = lean::resource_part(12);
    let ImageFacts { keyed, sampled, dim: inst, mixed } = facts;
    let want_class = sampled.then_some(rdna::translate::NumClass::Float);
    // `mixed`: a table read in several dimensions (lights' projected textures, cubes and
    // 2D ones): this resource's instructions take theirs, the others' stay null here.
    let of_kind = |d: ImageDim| match res_dim {
        3 => matches!(d, ImageDim::Cube | ImageDim::CubeArray),
        2 => matches!(d, ImageDim::D3 | ImageDim::D3OrD2),
        _ => !matches!(d, ImageDim::Cube | ImageDim::CubeArray | ImageDim::D3 | ImageDim::D3OrD2),
    };
    let fits = |t: &Tsharp| {
        let dim = t.dim();
        match keyed {
            Some(key) => keyed_table_fits(key, dim, inst),
            None => (!mixed || dim.is_some_and(of_kind)) && !(odd_null() && dim.is_some_and(|d| no_texture_of(inst, d))),
        }
    };
    let candidates = || read.iter().flatten().filter(|t| fits(t) && want_class.is_none_or(|c| num_class(t.format) == c)).map(|t| (t.dim().unwrap(), t.format));
    // The entry whose dimension and class the view takes: the first one the instructions can
    // address, else the first. (RE Requiem's reflection probes are cubes, picked from a table
    // whose record 0, what an empty probe names, is a 2D texture of one texel: led by that one,
    // every probe was bound as none.)
    let first: Option<(ImageDim, u16)> = candidates().find(|&(d, _)| addressable(inst, d)).or_else(|| candidates().next());
    // (In the list it was given: a second one of the same length was 2,500 blocks a frame in GTA VI.)
    let (mut entries, mut n) = (read, 0);
    for t in &mut entries {
        let usable = t.as_ref().is_some_and(|t| {
            let Some((fd, ff)) = first else { return false };
            fits(t) && (keyed.is_some_and(|k| k != ImageDim::Cube) || t.dim() == Some(fd)) && num_class(t.format) == want_class.unwrap_or(num_class(ff))
        });
        if !usable && stop && !(mixed && t.is_some()) {
            break;
        }
        if !usable {
            *t = None;
        }
        n += 1;
    }
    entries.truncate(n);
    (entries, first)
}

/// `table_picks_of` as it was, with a list of its own: the reference for the one in place.
#[cfg(test)]
fn table_picks_copied(read: Vec<Option<Tsharp>>, res_dim: u8, facts: ImageFacts, stop: bool) -> (Vec<Option<Tsharp>>, Option<(ImageDim, u16)>) {
    let ImageFacts { keyed, sampled, dim: inst, mixed } = facts;
    let want_class = sampled.then_some(rdna::translate::NumClass::Float);
    // `mixed`: a table read in several dimensions (lights' projected textures, cubes and
    // 2D ones): this resource's instructions take theirs, the others' stay null here.
    let of_kind = |d: ImageDim| match res_dim {
        3 => matches!(d, ImageDim::Cube | ImageDim::CubeArray),
        2 => matches!(d, ImageDim::D3 | ImageDim::D3OrD2),
        _ => !matches!(d, ImageDim::Cube | ImageDim::CubeArray | ImageDim::D3 | ImageDim::D3OrD2),
    };
    let fits = |t: &Tsharp| {
        let dim = t.dim();
        match keyed {
            Some(key) => keyed_table_fits(key, dim, inst),
            None => (!mixed || dim.is_some_and(of_kind)) && !(odd_null() && dim.is_some_and(|d| no_texture_of(inst, d))),
        }
    };
    let candidates = || read.iter().flatten().filter(|t| fits(t) && want_class.is_none_or(|c| num_class(t.format) == c)).map(|t| (t.dim().unwrap(), t.format));
    // The entry whose dimension and class the view takes: the first one the instructions can
    // address, else the first. (RE Requiem's reflection probes are cubes, picked from a table
    // whose record 0, what an empty probe names, is a 2D texture of one texel: led by that one,
    // every probe was bound as none.)
    let first: Option<(ImageDim, u16)> = candidates().find(|&(d, _)| addressable(inst, d)).or_else(|| candidates().next());
    let mut entries = Vec::with_capacity(read.len());
    for t in read {
        let usable = t.as_ref().is_some_and(|t| {
            let Some((fd, ff)) = first else { return false };
            fits(t) && (keyed.is_some_and(|k| k != ImageDim::Cube) || t.dim() == Some(fd)) && num_class(t.format) == want_class.unwrap_or(num_class(ff))
        });
        if !usable && stop && !(mixed && t.is_some()) {
            break;
        }
        entries.push(t.filter(|_| usable));
    }
    (entries, first)
}

/// Tables of all kinds of entries (none, flat, array, cube, 3D, other number classes).
#[cfg(test)]
fn mixed_tables(count: usize, len: usize) -> Vec<Vec<Option<Tsharp>>> {
    let mut x = 0x2026_1231u64;
    let mut next = move || {
        x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
        (x >> 33) as u32
    };
    (0..count)
        .map(|k| {
            (0..len)
                .map(|_| {
                    // (Some tables nearly all of one kind, as a material's are, others of everything.)
                    let odd = next() % 16 < [0, 1, 8, 16][k % 4];
                    let ty = if odd { [9, 10, 11, 13, 14][next() as usize % 5] } else { 9 };
                    let format = if odd { [71, 56, 20, 62][next() as usize % 4] } else { 71 };
                    let t = Tsharp::decode(&[0x40_0000 + 0x100 * (next() % 512), format << 20 | 3 << 30, 0x1ff | 0x7ff << 14, ty << 28 | 0xfac, 0, 0, 0, 0]);
                    (!odd || next() % 4 != 0).then_some(t)
                })
                .collect()
        })
        .collect()
}

/// The filter in place gives the list and the lead that the one with a second list gave.
#[test]
fn a_tables_entries_filtered_in_place_are_those_of_a_second_list() {
    use ImageDim::*;
    let (mut asked, mut cut, mut emptied) = (0, 0, 0);
    for read in mixed_tables(64, 40).into_iter().chain([Vec::new(), vec![None; 5]]) {
        for keyed in [None, Some(D2), Some(D2Array), Some(Cube)] {
            for (dim, res_dim) in [(D2, 0), (D2Array, 0), (D3, 2), (Cube, 3)] {
                for k in 0..8 {
                    let facts = ImageFacts { keyed, sampled: k & 1 != 0, dim, mixed: k & 2 != 0 };
                    let want = table_picks_copied(read.clone(), res_dim, facts, k & 4 != 0);
                    let got = table_picks_of(read.clone(), res_dim, facts, k & 4 != 0);
                    assert!(got == want, "{keyed:?} {dim:?} {k}");
                    asked += 1;
                    cut += (got.0.len() < read.len()) as u32;
                    emptied += got.0.iter().zip(&read).any(|(g, r)| g.is_none() && r.is_some()) as u32;
                }
            }
        }
    }
    assert!(cut > asked / 16 && emptied > asked / 16, "{cut} cut and {emptied} emptied of {asked}: not a test of either");
}

/// Race: a table's entries filtered into a second list and in place, by lot.
#[test]
#[ignore = "a race of two ways, for the numbers; run alone"]
fn race_of_table_filters() {
    let mut lot = 0x1231u64;
    for len in [4, 16, 40, 64] {
        let tables = mixed_tables(256, len);
        let facts = ImageFacts { keyed: None, sampled: true, dim: ImageDim::D2, mixed: false };
        let (mut faster, mut all) = (0, [Vec::new(), Vec::new()]);
        for _ in 0..24 {
            lot = lot.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            let mut took = [0.0; 2];
            for way in if lot >> 63 == 0 { [0, 1] } else { [1, 0] } {
                let at = std::time::Instant::now();
                for _ in 0..200 {
                    for t in &tables {
                        // (Both make the list they are given, as `table_entries` does.)
                        let read = std::hint::black_box(t).clone();
                        std::hint::black_box(if way == 0 { table_picks_copied(read, 0, facts, false) } else { table_picks_of(read, 0, facts, false) });
                    }
                }
                took[way] = at.elapsed().as_nanos() as f64 / (200 * tables.len()) as f64;
                all[way].push(took[way]);
            }
            faster += (took[1] < took[0]) as u32;
        }
        all.iter_mut().for_each(|v| v.sort_by(f64::total_cmp));
        println!("RACE filter, {len} entries: second list {:.0} ns a table, in place {:.0} (medians), in place faster in {faster} of 24", all[0][12], all[1][12]);
    }
}

fn descriptor_choice_address(v: &Vsharp, offset: u32, first: u32, words: usize) -> Option<u64> {
    let at = (offset as u64).checked_add(first as u64)?;
    if at.checked_add((4 * words) as u64)? > v.extent() { return None; }
    v.base.checked_add(at)
}

/// Complete, finite descriptor choices: unlike a learned table, every nonnull
/// candidate must be representable. Silently dropping one would change a valid
/// first-frame texture read into zero.
fn descriptor_choices(raw: Vec<[u32; 8]>, res_dim: u8, facts: ImageFacts) -> Result<(Vec<Option<Tsharp>>, ImageDim, rdna::translate::NumClass, u16), String> {
    if raw.is_empty() || raw.len() * 8 > translate::IMAGE_TABLE_LEN as usize {
        return Err("descriptor choice count exceeds the word list".into());
    }
    let mut read = Vec::with_capacity(raw.len());
    let mut order = None;
    for d in &raw {
        if *d == [0; 8] { read.push(None); continue; }
        let t = Tsharp::decode(d);
        if !t.has_address() || t.dim().is_none() || t.is_fmask() || super::images::vk_format(t.format).is_none() {
            return Err("unsupported nonnull descriptor choice".into());
        }
        let o = super::images::shader_order(t.format, t.dst_sel);
        if order.is_some_and(|old| old != o) { return Err("descriptor choices need different shader swizzles".into()); }
        order = Some(o);
        read.push(Some(t));
    }
    let (entries, first) = table_picks_of(read, res_dim, facts, false);
    if entries.iter().zip(&raw).any(|(e, d)| e.is_none() && *d != [0; 8]) {
        return Err("descriptor choice has an incompatible dimension or number class".into());
    }
    let dim = facts.keyed.map(|k| first.map_or(k, |f| keyed_table_view(k, f.0))).or(first.map(|x| x.0)).unwrap_or(facts.dim);
    let class = if facts.sampled { rdna::translate::NumClass::Float } else { first.map_or(rdna::translate::NumClass::Float, |x| num_class(x.1)) };
    Ok((entries, dim, class, order.unwrap_or(0)))
}

/// Asks for the T#s at `offsets` from `first` ahead of their reads (`tune table_ahead`). A table's
/// picks lie apart (GTA VI: 427 places read for a stage), so each read waited for memory by itself.
fn ask_ahead(first: u64, offsets: &[u32]) {
    for &o in offsets {
        crate::hostarch::ask_line(::platform::guestspace::host(first + o as u64));
    }
}

/// A read-only image table's entries, from `tbase` (`picked`: at those offsets, else `n` from
/// `tstride` apart) as `prepare` binds them, and the dimension and number class of its view: one
/// loop for the full path and the lean lane (the same reads in the same order).
#[allow(clippy::too_many_arguments)]
pub(super) fn table_entries(rd: &mut Reader, res: &rdna::analysis::Resource, i: usize, tbase: u64, tstride: u64, n: u64, stop: bool, cut: bool, picked: Option<&[u32]>, facts: ImageFacts, addr: u64, stage: Stage) -> Result<(Vec<Option<Tsharp>>, ImageDim, rdna::translate::NumClass), String> {
    if let Some(p) = picked.filter(|_| super::tune::table_ahead()) {
        ask_ahead(tbase + res.layout.first() as u64, p);
    }
    #[cfg(test)]
    let table_read_part = lean::resource_part(11);
    let mut read = pool::entries(n as usize);
    let mut null = true;
    // (Keyed by its instructions where they address it only as 2D or only as a 2D
    // array, `table_keyed`: 2D textures and 2D arrays both serve, in the keyed view.)
    let ImageFacts { keyed, sampled, dim: inst, mixed } = facts;
    let want_class = sampled.then_some(rdna::translate::NumClass::Float);
    for k in 0..n {
        let a = match &picked {
            // (The second T# of a load of two, `TableLayout::of`.)
            Some(p) => tbase + p[k as usize] as u64 + res.layout.first() as u64,
            None => tbase + tstride * k,
        };
        let mut d = [0u32; 8];
        let words = if res.layout.r128 { 4 } else { 8 };
        let ok = rd.read_into(a, &mut d[..words]);
        // (A 128-bit T#'s last four words are 0: `TableLayout::r128`.)
        if res.layout.r128 {
            d[4..].fill(0);
        }
        null &= ok && d == [0; 8];
        let t = Tsharp::decode(&d);
        if ok {
            super::lodstats::note(&t.raw);
        }
        let image = ok && t.has_address() && super::images::vk_format(t.format).is_some() && t.dim().is_some();
        if !image && stop {
            break;
        }
        read.push(image.then_some(t));
    }
    if keyed == Some(ImageDim::D2) && inst == ImageDim::D1 {
        note_dim0_table(&read, i, addr);
    }
    if keyed == Some(ImageDim::Cube) {
        note_cube_table(&read, i, addr);
    }
    #[cfg(test)]
    drop(table_read_part);
    let (mut entries, first) = table_picks_of(read, res.dim, facts, stop);
    // An index past the bound entries reads 0 and not the last one's texture. (GTA VI's
    // people, with entry 63 of its array a depth image of two channels, had yellow
    // arms.)
    if cut && picked.is_none() {
        if let Some(last) = entries.last_mut() {
            *last = None;
        }
    }
    let (dim, class) = match (keyed, first) {
        (Some(k), Some((dim, format))) => (keyed_table_view(k, dim), want_class.unwrap_or(num_class(format))),
        (Some(k), None) => (k, want_class.unwrap_or(rdna::translate::NumClass::Float)),
        (None, Some((dim, format))) => (dim, num_class(format)),
        // Nothing but null T#s, which read 0 (records without a texture, such as
        // lights that project none): the dimension is the instructions'.
        (None, None) if null || mixed || picked.is_some() => (inst, rdna::translate::NumClass::Float),
        (_, None) => return Err(format!("{:?} shader {addr:#x}: image table {i} ({tbase:#x}, {n} entries) has no usable T#", stage)),
    };
    Ok((entries, dim, class))
}

/// `image_facts` without a plan's record (the lean lane keeps them in its plan).
pub(super) fn image_facts_of(plan_key: u64, insts: &[rdna::Inst], plan: &Plan, r: usize) -> ImageFacts {
    image_facts(None, plan_key, insts, plan, r)
}

fn mixed_image_table(plan: &Plan, r: usize) -> bool {
    let res = &plan.resources[r];
    res.kind == ResKind::ImageTable && plan.resources.iter().any(|x|
        x.kind == ResKind::ImageTable && x.table == res.table && x.dwords == res.dwords
        && x.layout == res.layout && x.dim != res.dim)
}

fn image_facts(rec: Option<&mut PlanRec>, plan_key: u64, insts: &[rdna::Inst], plan: &Plan, r: usize) -> ImageFacts {
    if let Some(f) = rec.as_ref().and_then(|x| x.images.get(r).copied().flatten()) {
        return f;
    }
    let (keyed, sampled) = table_keyed(plan_key, insts, plan, r);
    let mixed = mixed_image_table(plan, r);
    let f = ImageFacts { keyed, sampled, dim: table_dim_kept(plan_key, insts, plan, r), mixed };
    if let Some(x) = rec {
        x.images.resize(plan.resources.len(), None);
        x.images[r] = Some(f);
    }
    f
}

const PLAN_REC_SLOTS: usize = 2048;

thread_local! {
    static PLAN_RECS: std::cell::RefCell<Vec<PlanRec>> = std::cell::RefCell::new(Vec::new());
}

fn plan_rec_slot(key: u64) -> usize {
    ((key ^ (key >> 23) ^ (key >> 41)) as usize) & (PLAN_REC_SLOTS - 1)
}

/// A plan's record taken out of its slot for one preparation and put back
/// when dropped (early returns included).
struct PlanRecGuard(Option<PlanRec>);

impl PlanRecGuard {
    fn take(on: bool, key: u64) -> PlanRecGuard {
        if !on {
            return PlanRecGuard(None);
        }
        let r = PLAN_RECS.with(|t| {
            let mut t = t.borrow_mut();
            if t.is_empty() {
                t.resize_with(PLAN_REC_SLOTS, PlanRec::default);
            }
            let slot = &mut t[plan_rec_slot(key)];
            if slot.key == key && slot.plan.is_some() {
                std::mem::take(slot)
            } else {
                PlanRec { key, ..PlanRec::default() }
            }
        });
        PlanRecGuard(Some(r))
    }

    fn get(&self) -> Option<&PlanRec> {
        self.0.as_ref()
    }

    fn get_mut(&mut self) -> Option<&mut PlanRec> {
        self.0.as_mut()
    }
}

impl Drop for PlanRecGuard {
    fn drop(&mut self) {
        if let Some(r) = self.0.take() {
            if r.plan.is_some() {
                PLAN_RECS.with(|t| {
                    if let Ok(mut t) = t.try_borrow_mut() {
                        if !t.is_empty() {
                            let k = plan_rec_slot(r.key);
                            t[k] = r;
                        }
                    }
                });
            }
        }
    }
}

/// `tmpl`: R2's number of the stage template `spec` comes from (0: none),
/// which the plan's latest translation is checked against (`PlanRec`).
/// What became of an `s_swappc_b64` call site when its program was prepared: linked, or why not
/// (`CALL_SITES`, the status line `call_sites_status`). Index into `CALL_WHY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CallWhy {
    Linked = 0,
    UserPast,
    Unknown,
    Loaded,
    PtrMath,
    Table,
    Computed,
    Record,
    OutOfReach,
    NoCode,
    LinkFailed,
}

const CALL_WHY: [&str; 11] = [
    "linked",
    "address from user data past what the draw gives",
    "address unknown",
    "address loaded from memory",
    "address from pointer arithmetic",
    "address from a table at a run-time offset",
    "address computed",
    "address from a buffer record",
    "callee out of reach (past 2 GiB, and it asks for its own address)",
    "no code at the callee",
    "link failed",
];

/// A call's target from the provenance of its address's low and high dwords and the draw's user
/// data, or why it is not known before the draw: only user words and constants are.
fn call_target(lo: &Prov, hi: &Prov, user: &[u32]) -> Result<u64, CallWhy> {
    let eval = |p: &Prov| match p {
        Prov::User(i) => user.get(*i as usize).copied().ok_or(CallWhy::UserPast),
        Prov::Const(c) => Ok(*c),
        Prov::Unknown => Err(CallWhy::Unknown),
        Prov::Mem(..) => Err(CallWhy::Loaded),
        Prov::PtrLo(..) | Prov::PtrHi(..) => Err(CallWhy::PtrMath),
        Prov::Table(..) => Err(CallWhy::Table),
        Prov::Expr(_) => Err(CallWhy::Computed),
        Prov::Record(_) => Err(CallWhy::Record),
    };
    Ok(eval(lo)? as u64 | (eval(hi)? as u64) << 32)
}

/// Each call site's last outcome, by program address and pc; and the programs whose
/// `s_swappc_b64` instructions the analysis did not all reach: (programs, calls not reached).
static CALL_SITES: Mutex<Option<HashMap<(u64, u32), CallWhy>>> = Mutex::new(None);
static CALLS_UNREACHED: Mutex<Option<(std::collections::HashSet<u64>, usize)>> = Mutex::new(None);

fn note_call(addr: u64, pc: u32, why: CallWhy) {
    let mut g = CALL_SITES.lock();
    let m = g.get_or_insert_with(HashMap::new);
    if m.get(&(addr, pc)) != Some(&why) {
        m.insert((addr, pc), why);
    }
}

/// The status line of call sites: how many, by outcome; calls the analysis never reaches.
pub fn call_sites_status() -> String {
    let mut n = [0usize; 11];
    let mut programs = std::collections::HashSet::new();
    if let Some(m) = CALL_SITES.lock().as_ref() {
        for (&(addr, _), &w) in m {
            n[w as usize] += 1;
            programs.insert(addr);
        }
    }
    let (up, uc) = CALLS_UNREACHED.lock().as_ref().map_or((0, 0), |(s, c)| (s.len(), *c));
    if programs.is_empty() && uc == 0 {
        return String::new();
    }
    let skipped: Vec<String> = (1..11).filter(|&i| n[i] != 0).map(|i| format!("{} {}", n[i], CALL_WHY[i])).collect();
    format!(
        "    calls (s_swappc_b64): {} sites in {} programs, {} linked, skipped: {}; calls the analysis never reaches: {uc} in {up} programs\n",
        n.iter().sum::<usize>(),
        programs.len(),
        n[0],
        if skipped.is_empty() { "none".to_string() } else { skipped.join(", ") }
    )
}

#[cfg(test)]
mod call_site_tests {
    use super::*;

    /// A call's target comes from user words and constants only; every other address says why not.
    #[test]
    fn a_call_target_is_known_from_user_words_and_constants_only() {
        let user = [0x1000_0000, 0x0000_0001];
        assert_eq!(call_target(&Prov::User(0), &Prov::User(1), &user), Ok(0x1_1000_0000));
        assert_eq!(call_target(&Prov::User(0), &Prov::Const(2), &user), Ok(0x2_1000_0000));
        assert_eq!(call_target(&Prov::User(0), &Prov::User(2), &user), Err(CallWhy::UserPast));
        assert_eq!(call_target(&Prov::Unknown, &Prov::User(1), &user), Err(CallWhy::Unknown));
        assert_eq!(call_target(&Prov::Table(8, 0), &Prov::Table(8, 1), &user), Err(CallWhy::Table));
        assert_eq!(call_target(&Prov::User(0), &Prov::Unknown, &user), Err(CallWhy::Unknown), "the high half counts too");
        assert_eq!(CALL_WHY.len(), CallWhy::LinkFailed as usize + 1);
    }
}

/// The program with its callees linked, for the reference interpreter (`emucheck`).
pub(super) fn with_callees(addr: u64, insts: Arc<Vec<rdna::Inst>>, code_hash: u64, user: &[u32], spec: &Spec) -> Arc<Vec<rdna::Inst>> {
    let linked = link_calls(addr, Arc::new(Local(insts)), code_hash, user, spec).0.0.clone();
    // (The functions' code beside the program's, for offline work: `<address>-<place>.bin`.)
    if let Some(dir) = crate::run_dir().filter(|_| linked.iter().any(|i| i.pc >= rdna::pcflow::FAR_BASE)) {
        for i in linked.iter() {
            let Some(at) = rdna::pcflow::bound_call(i) else { continue };
            let text: String = linked.iter().filter(|x| x.pc >= at && x.pc < at + rdna::pcflow::FAR_STEP).map(|x| format!("{:06x}: {} | {:08x} {:08x} {:x?}\n", x.pc - at, rdna::disasm(x), x.w0, x.w1, x.lit)).collect();
            let _ = std::fs::write(dir.join("shaders").join(format!("{addr:012x}-{at:x}.txt")), text);
        }
    }
    linked
}

/// A called function's own code, for linking away from its address: up to its return (what follows
/// in memory is other functions), decoded once per code (`hash`). None when it asks for its own
/// address or does not fit its place.
fn far_callee(words: &[u32], hash: u64) -> Option<Arc<Vec<rdna::Inst>>> {
    static KNOWN: Mutex<Option<HashMap<u64, Option<Arc<Vec<rdna::Inst>>>>>> = Mutex::new(None);
    if let Some(k) = KNOWN.lock().as_ref().and_then(|m| m.get(&hash).cloned()) {
        return k;
    }
    let callee = rdna::decode_program(words).ok().and_then(|all| {
        let own = rdna::pcflow::ends_at_jump(&all, |i| i.name() == Some("s_setpc_b64"));
        let fits = own.last().is_some_and(|i| i.pc + 16 <= rdna::pcflow::FAR_STEP);
        (fits && !own.iter().any(|i| i.name() == Some("s_getpc_b64"))).then(|| Arc::new(own.to_vec()))
    });
    KNOWN.lock().get_or_insert_with(HashMap::new).insert(hash, callee.clone());
    callee
}

/// Whether calls to far functions are replaced by the functions (`rdna::pcflow::inline_calls`);
/// `DS_CALLS_IN_PLACE=0`: never.
fn calls_in_place() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("DS_CALLS_IN_PLACE").is_ok_and(|v| v == "0"))
}

/// The user words that name the functions a program calls, by the hash of the program as it runs
/// (linked or not, `link_calls`): commands that differ in one of them may run other programs.
static CALL_WORDS: Mutex<Option<HashMap<u64, std::collections::BTreeSet<u16>>>> = Mutex::new(None);
/// Whether `CALL_WORDS` has any program.
static CALL_WORDS_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn note_call_words(hash: u64, calls: &[(u32, Prov, Prov)]) {
    let words = calls.iter().flat_map(|c| [&c.1, &c.2]).filter_map(|p| if let Prov::User(i) = p { Some(*i as u16) } else { None });
    CALL_WORDS.lock().get_or_insert_with(HashMap::new).entry(hash).or_default().extend(words);
    CALL_WORDS_ANY.store(true, std::sync::atomic::Ordering::Release);
}

/// `lean::picked_line`, for `status`.
pub(crate) fn picked_line() -> String {
    lean::picked_line()
}

/// Whether two commands of the program with hash `code_hash` (`Prepared::code_hash`) name the same
/// functions to call: always, for a program without calls.
fn same_calls(code_hash: u64, a: &[u32], b: &[u32]) -> bool {
    if !CALL_WORDS_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return true;
    }
    CALL_WORDS.lock().as_ref().and_then(|m| m.get(&code_hash)).is_none_or(|w| w.iter().all(|&i| a.get(i as usize) == b.get(i as usize)))
}

/// The program with the callees of its `s_swappc_b64` calls linked in (`rdna::pcflow::link`),
/// where a call's target address comes from the user data (or constants) and is code; its hash then
/// also covers the callees' code and, within 2 GiB of the program, their addresses, so plans and
/// translations are kept per linked program. Callees further away are linked at places of their
/// own, each call tied to its callee (`rdna::pcflow::bind_call`): where the title keeps them is no
/// part of the hash. Programs without calls come back unchanged (the
/// check cached per program hash). (An R2 template keeps the callee linked when it was made.)
fn link_calls(addr: u64, insts: Arc<Local<Vec<rdna::Inst>>>, code_hash: u64, user: &[u32], spec: &Spec) -> (Arc<Local<Vec<rdna::Inst>>>, u64) {
    use std::cell::RefCell;
    type Calls = std::rc::Rc<Vec<(u32, Prov, Prov)>>;
    thread_local! {
        static CALLS: RefCell<HashMap<(u64, u16, u16), Calls>> = RefCell::new(HashMap::new());
    }
    // By the key, the wave size and the user data's layout (`CALL_WORDS` is noted once for each).
    type Linked = HashMap<(u64, bool, u16, u16), (Arc<Vec<rdna::Inst>>, u64)>;
    static LINKED: Mutex<Option<Linked>> = Mutex::new(None);
    static NOTED: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
    let ckey = (code_hash, spec.user_sgprs, spec.user_base);
    let calls = CALLS.with(|c| {
        c.borrow_mut()
            .entry(ckey)
            .or_insert_with(|| {
                if !insts.iter().any(|i| i.name() == Some("s_swappc_b64")) {
                    return Calls::default();
                }
                let calls = rdna::analysis::analyze(&insts, spec.user_sgprs, spec.user_base).calls;
                let all = insts.iter().filter(|i| i.name() == Some("s_swappc_b64")).count();
                let mut g = CALLS_UNREACHED.lock();
                let (set, n) = g.get_or_insert_with(Default::default);
                if all > calls.len() && set.insert(code_hash) {
                    *n += all - calls.len();
                }
                drop(g);
                note_call_words(code_hash, &calls);
                std::rc::Rc::new(calls)
            })
            .clone()
    });
    if calls.is_empty() {
        return (insts, code_hash);
    }
    let mut parts: Vec<(i64, &'static [u32])> = Vec::new();
    let mut far_parts: Vec<(i64, Arc<Vec<rdna::Inst>>)> = Vec::new();
    let mut linked_pcs: Vec<u32> = Vec::new();
    // Callees out of a pc's reach with their places, and the calls tied to them.
    let mut far: Vec<(u64, u32)> = Vec::new();
    let mut ties: Vec<(u32, u32)> = Vec::new();
    let mut key = code_hash;
    for (pc, lo, hi) in calls.iter() {
        let target = match call_target(lo, hi, user) {
            Ok(t) => t,
            Err(why) => {
                note_call(addr, *pc, why);
                continue;
            }
        };
        let off = target.wrapping_sub(addr) as i64;
        if !(i32::MIN as i64..=i32::MAX as i64).contains(&off) {
            use rdna::pcflow::{FAR_BASE, FAR_STEP};
            let at = match far.iter().find(|f| f.0 == target) {
                Some(f) => f.1,
                None => {
                    let Some(words) = code_slice(target) else {
                        note_call(addr, *pc, CallWhy::NoCode);
                        continue;
                    };
                    let hash = hash_words(words);
                    let Some(callee) = far_callee(words, hash).filter(|_| far.len() < 64) else {
                        note_call(addr, *pc, CallWhy::OutOfReach);
                        continue;
                    };
                    let at = FAR_BASE + far.len() as u32 * FAR_STEP;
                    far.push((target, at));
                    if NOTED.lock().get_or_insert_with(Default::default).insert((addr, target)) {
                        crate::info!("{:?} shader {addr:#x}: s_swappc_b64 at {pc:#x} calls {target:#x} ({} instructions): linked from afar", spec.stage, callee.len());
                    }
                    far_parts.push((at as i64, callee));
                    key = farkept::with_function(key, hash);
                    at
                }
            };
            ties.push((*pc, at));
            key = farkept::with_call(key, *pc, at);
            linked_pcs.push(*pc);
            continue;
        }
        if parts.iter().any(|p| p.0 == off) {
            linked_pcs.push(*pc);
            continue;
        }
        let Some(words) = code_slice(target) else {
            note_call(addr, *pc, CallWhy::NoCode);
            continue;
        };
        linked_pcs.push(*pc);
        parts.push((off, words));
        key = key.rotate_left(7) ^ target ^ hash_words(words).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        if NOTED.lock().get_or_insert_with(Default::default).insert((addr, target)) {
            crate::info!("{:?} shader {addr:#x}: s_swappc_b64 at {pc:#x} calls {target:#x} ({} words): linked", spec.stage, words.len());
        }
    }
    if parts.is_empty() && far_parts.is_empty() {
        return (insts, code_hash);
    }
    let lkey = (key, spec.wave64, spec.user_sgprs, spec.user_base);
    if let Some((p, own)) = LINKED.lock().as_ref().and_then(|m| m.get(&lkey).cloned()) {
        linked_pcs.iter().for_each(|&pc| note_call(addr, pc, CallWhy::Linked));
        return (Arc::new(Local(p)), own);
    }
    let linked = rdna::pcflow::link(&insts, &parts).and_then(|v| {
        let refs: Vec<(i64, &[rdna::Inst])> = far_parts.iter().map(|(at, c)| (*at, &c[..])).collect();
        rdna::pcflow::link_decoded(&v, &refs)
    });
    match linked {
        Ok(mut v) => {
            for &(pc, at) in &ties {
                rdna::pcflow::bind_call(&mut v, pc, at);
            }
            // (Another program with another hash: its pcs are its own.)
            let mut own = key;
            if !ties.is_empty() && calls_in_place() {
                match rdna::pcflow::inline_calls(&v, spec.wave64) {
                    Ok(whole) => {
                        crate::info!("{:?} shader {addr:#x}: {} calls replaced by their functions ({} instructions, {} with them)", spec.stage, ties.len(), insts.len(), whole.len());
                        v = whole;
                        own = key ^ farkept::IN_PLACE;
                    }
                    Err(why) => crate::info!("{:?} shader {addr:#x}: its calls stay calls: {why}", spec.stage),
                }
            }
            let v = Arc::new(v);
            // (A program whose functions all lie out of reach is named by its code and theirs alone,
            // wherever they are: the preparation of the next start can make it ahead.)
            if parts.is_empty() && own != key {
                farkept::note(addr, code_hash, spec.wave64, &far, &ties, own, &v);
            }
            note_call_words(own, &calls);
            LINKED.lock().get_or_insert_with(HashMap::new).insert(lkey, (v.clone(), own));
            linked_pcs.iter().for_each(|&pc| note_call(addr, pc, CallWhy::Linked));
            (Arc::new(Local(v)), own)
        }
        Err(e) => {
            linked_pcs.iter().for_each(|&pc| note_call(addr, pc, CallWhy::LinkFailed));
            crate::warn!("{:?} shader {addr:#x}: callee not linked: {}", spec.stage, e.0);
            (insts, code_hash)
        }
    }
}

/// A stage's read-only image tables on both paths (`prepare`, the lean lane): which entries each
/// binds (listed whole, named by the draw's records, or learned), and what of that its data says.
pub(super) struct StageTables<'a> {
    plan: &'a Plan,
    plan_key: u64,
    addr: u64,
    stage: Stage,
    user: &'a [u32],
    /// All its tables' picks at once (`PickGroup`): asked for at the first table that needs its own.
    group: Option<&'a PickGroup>,
    group_key: Option<Option<(Vec<u64>, u64)>>,
    group_had: Option<Arc<GroupPicks>>,
    group_new: Vec<TablePicks>,
    /// Tables bound by a list of offsets.
    pub(super) picks: Vec<(usize, Vec<u32>)>,
    /// Tables with more entries than are bound: the offsets learned (`tablelearn`) and the table's
    /// number.
    learned: Vec<(usize, Vec<u32>, u32)>,
    /// How often its learned tables have grown (`Learn::growth`).
    growth: u8,
    /// Learned tables its program has (`tablelearn::tables_of`), counted at the first that asks.
    learned_tables: Option<u32>,
    bound_whole: Vec<usize>,
    /// `Spec::learn` as its tables ask for it; whole after `finish`.
    pub(super) learn: translate::Learn,
}

impl<'a> StageTables<'a> {
    pub(super) fn new(plan: &'a Plan, plan_key: u64, addr: u64, stage: Stage, user: &'a [u32], group: Option<&'a PickGroup>, learn: translate::Learn) -> Self {
        StageTables {
            plan, plan_key, addr, stage, user, group, learn,
            group_key: None, group_had: None, group_new: Vec::new(), picks: Vec::new(), learned: Vec::new(), growth: 0, learned_tables: None, bound_whole: Vec::new(),
        }
    }

    /// Table `i`, whose V# or pointer is `w`: its entries, dimension and class. `tl0`: when it
    /// began (`TABLE_LAPS`; 0: not timed).
    pub(super) fn table(&mut self, rd: &mut Reader<'a>, i: usize, w: &[u32; 8], shape: TableShape, tl0: u64, facts: ImageFacts, bounded: Option<bool>) -> Result<(Vec<Option<Tsharp>>, ImageDim, rdna::translate::NumClass), String> {
        #[cfg(test)]
        let group_part = lean::resource_part(6);
        let (plan, user) = (self.plan, self.user);
        let res = &plan.resources[i];
        let TableShape { mut tbase, n, stop, cut } = shape;
        let tstride = res.layout.stride as u64;
        // Entries that a draw's records name, wherever they lie in the table (a title's
        // thousands of textures).
        let pick = res.table.and_then(|pc| plan.table_picks.get(&pc));
        // A pick a branch bounds (`BufLoad::by_branch`, a ring of descriptors): learned as
        // before under `tune pick_base` 0. (`bounded`: the lean plan asked it once.)
        let by_branch = bounded.unwrap_or_else(|| pick.is_some_and(|l| l.by_branch()));
        debug_assert_eq!(by_branch, pick.is_some_and(|l| l.by_branch()));
        let pick = pick.filter(|_| !by_branch || super::tune::pick_base() != 0);
        // (The offset of entry `k` as the program's load has it; none: before any of its.)
        let l = &res.layout;
        let offset = |k: u64| u32::try_from(l.start as i64 + l.stride as i64 * k as i64 - l.first() as i32 as i64).ok();
        // A table with no more entries than are bound is listed whole: what its records
        // name may be more than was followed (records the GPU writes, or too many).
        let whole = res.dwords.len() == 4 && !res.written && !cut;
        let load = res.table.unwrap_or(0);
        if let (Some(g), Some(_), false, None) = (self.group, pick, whole, &self.group_key) {
            let k = rd.group_key(g, self.plan_key, user).map(|k| {
                let mut h = super::fx::FxHasher::default();
                k.hash(&mut h);
                (k, h.finish())
            });
            self.group_had = k.as_ref().and_then(|(k, h)| rd.group_known(k, *h));
            rd.walked = (k.is_some() && self.group_had.is_none()).then(Default::default);
            self.group_key = Some(k);
        }
        #[cfg(test)]
        drop(group_part);
        #[cfg(test)]
        let picks_part = lean::resource_part(7);
        let tl1 = if tl0 != 0 { crate::hostarch::cycles() } else { 0 };
        let had = self.group_had.as_ref().and_then(|g| g.table(load));
        // (Of more records than are looked at: those the program was seen to read.)
        let pool = !by_branch
            && !whole
            && super::tune::learn_tables() > 1
            && translate::learned_table(plan, i, translate::Learn::Pools(0))
            && pick.is_some_and(|l| had.map_or_else(|| rd.record_count(l, user), |t| t.records) > RECORDS);
        let read_from = rd.reads.len();
        let picked = pick.filter(|_| !pool).map(|l| match whole {
            true => {
                let mut p = pool::picks(n as usize);
                p.extend((0..n).filter_map(offset));
                p
            }
            false => match had {
                Some(t) if super::tune::group_picks() < 2 => pool::picks_of(&t.picks),
                _ => {
                    let p = rd.record_picks((self.plan_key, load), if res.layout.r128 { 16 } else { 32 }, l, user);
                    if had.is_some_and(|t| t.picks != p) {
                        GROUP_STATS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    if rd.walked.is_some() && !self.group_new.iter().any(|t| t.load == load) {
                        self.group_new.push(TablePicks { load, records: rd.record_count(l, user), picks: p.clone() });
                    }
                    p
                }
            },
        });
        let picked = match picked {
            Some(p) if by_branch => base_picks(self.addr, i, p, &rd.reads[read_from.min(rd.reads.len())..]),
            p => p,
        };
        // (Its list is a learned one's: an offset not in it reads the empty last entry.)
        if by_branch && picked.is_some() && self.learn == translate::Learn::No {
            self.learn = translate::Learn::Tables(0);
        }
        let learn = translate::learned_table(plan, i, translate::Learn::Tables(0));
        let mut number = 0;
        let picked = match picked {
            None if pool || cut && learn && super::tune::learn_tables() > 0 => {
                let v = Vsharp::decode(w);
                let entries = v.extent().checked_sub(l.start as u64 + if l.r128 { 16 } else { 32 }).map_or(0, |room| room / l.stride as u64 + 1);
                let room = v.extent().saturating_sub(l.first() as u64);
                let count = &mut self.learned_tables;
                let all = (super::tune::learn_tables() > 2).then(|| super::tablelearn::whole(entries, || *count.get_or_insert_with(|| super::tablelearn::tables_of(plan)), room, if l.r128 { 16 } else { 32 }, offset)).flatten();
                // (Whole: number 0, a lane that misses its entry reads past the table.)
                let (k, p, g) = match all {
                    Some(p) => (0, p, 1),
                    None => {
                        // (Where this draw's part of a ring of descriptors starts.)
                        let near = res.table.filter(|_| super::tune::table_base()).and_then(|pc| plan.table_bases.get(&pc)).and_then(|p| rd.eval(p, user));
                        super::tablelearn::list((self.plan_key, i as u32), v.base + l.first() as u64, room, near, (entries, offset), super::tablelearn::most_growth(plan, self.stage))
                    }
                };
                number = k;
                self.growth = self.growth.max(g);
                if pool {
                    self.learn = translate::Learn::Pools(0);
                } else if self.learn == translate::Learn::No {
                    self.learn = translate::Learn::Tables(0);
                }
                Some(p)
            }
            p => p,
        };
        let tl2 = if tl0 != 0 { crate::hostarch::cycles() } else { 0 };
        if tl0 != 0 {
            let h = picked.as_ref().map_or(0, |p| {
                let mut h = super::fx::FxHasher::default();
                p.hash(&mut h);
                h.finish() | 1
            });
            let same = LAST_PICKS.with(|m| m.borrow_mut().insert((self.plan_key, load), h) == Some(h));
            TABLE_LAPS[4].fetch_add(same as u64, std::sync::atomic::Ordering::Relaxed);
            TABLE_LAPS[5].fetch_add((pick.is_some() && !whole) as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let n = picked.as_ref().map_or(n, |p| p.len() as u64);
        if picked.is_some() {
            tbase = Vsharp::decode(w).base;
        }
        #[cfg(test)]
        drop(picks_part);
        #[cfg(test)]
        let entries_part = lean::resource_part(8);
        let (entries, dim, class) = table_entries(rd, res, i, tbase, tstride, n, stop, cut, picked.as_deref(), facts, self.addr, self.stage)?;
        #[cfg(test)]
        drop(entries_part);
        #[cfg(test)]
        let _tail_part = lean::resource_part(9);
        if tl0 != 0 {
            use std::sync::atomic::Ordering::Relaxed;
            let tl3 = crate::hostarch::cycles();
            TABLE_LAPS[0].fetch_add(tl1.wrapping_sub(tl0), Relaxed);
            TABLE_LAPS[1].fetch_add(tl2.wrapping_sub(tl1), Relaxed);
            TABLE_LAPS[2].fetch_add(tl3.wrapping_sub(tl2), Relaxed);
            TABLE_LAPS[3].fetch_add(1, Relaxed);
            TABLE_LAPS[6].fetch_add(entries.len() as u64, Relaxed);
        }
        // (Of a pick a branch bounds, misses are counted: `tablelearn::watch`.)
        if by_branch && number == 0 && picked.is_some() {
            number = super::tablelearn::watch((self.plan_key, i as u32), self.addr);
        }
        match picked {
            Some(p) if learn || pool => self.learn_list(i, p, number),
            Some(p) => self.pick_list(i, p),
            None if learn => self.bound_whole.push(i),
            None => {}
        }
        Ok((entries, dim, class))
    }

    /// The offsets that table `i` binds (`picks`).
    pub(super) fn pick_list(&mut self, i: usize, p: Vec<u32>) {
        if self.picks.capacity() == 0 {
            self.picks = pool::picked(8);
        }
        self.picks.push((i, p));
    }

    fn learn_list(&mut self, i: usize, p: Vec<u32>, number: u32) {
        if self.learned.capacity() == 0 {
            self.learned = pool::learned(8);
        }
        self.learned.push((i, p, number));
    }

    /// Its lists are written: back to where they came from.
    pub(super) fn give_back(&mut self) {
        pool::put_table_lists(std::mem::take(&mut self.picks), std::mem::take(&mut self.learned));
    }

    /// After the last table.
    pub(super) fn finish(&mut self, rd: &mut Reader<'a>, resources: &mut [Resolved]) {
        // (One length for all of a program's: that of its longest.)
        self.learn = self.learn.grown(self.growth);
        if self.learn != translate::Learn::No {
            for k in 0..self.picks.len() {
                let (i, p) = &self.picks[k];
                if translate::learned_table(self.plan, *i, self.learn) {
                    let (i, p) = (*i, pool::picks_of(p));
                    self.learn_list(i, p, 0);
                }
            }
            for i in std::mem::take(&mut self.bound_whole) {
                let l = &self.plan.resources[i].layout;
                let Some(Resolved::ImageTable(e)) = resources.get_mut(i) else { continue };
                // (Entries before the first that a load can reach have no offset.)
                let at = |k: usize| l.start as i64 + l.stride as i64 * k as i64 - l.first() as i32 as i64;
                let from = (0..e.len()).find(|&k| at(k) >= 0).unwrap_or(e.len());
                let mut p = pool::picks(e.len() - from);
                p.extend((from..e.len()).map(|k| at(k) as u32));
                e.drain(..from);
                self.learn_list(i, p, 0);
            }
        }
        if let (Some(Some((key, hash))), Some(walked), false) = (self.group_key.take(), rd.walked.take(), self.group_new.is_empty()) {
            group_put(key, hash, walked, std::mem::take(&mut self.group_new));
        }
    }

    /// The learned tables' lists behind the stage's data, as the translation of `plan` reads them.
    pub(super) fn write_lists(&self, sgpr_data: &mut Vec<u32>, plan: &Plan) {
        if self.learn != translate::Learn::No {
            sgpr_data.resize((translate::sgpr_data_dwords(plan) + translate::learn_dwords(plan, self.learn)) as usize, 0);
            for (r, p, number) in &self.learned {
                let Some(at) = translate::learn_info_offset(plan, *r, self.learn) else { continue };
                let len = self.learn.len() as usize;
                let list = &mut sgpr_data[at as usize..][..len + 1];
                list.fill(u32::MAX);
                list[..p.len()].copy_from_slice(p);
                list[len] = *number;
            }
        }
    }
}

fn prepare(addr: u64, insts: Arc<Local<Vec<rdna::Inst>>>, code_hash: u64, user: &[u32], spec: &mut Spec, tmpl: u64) -> Result<Prepared, String> {
    let (insts, code_hash) = link_calls(addr, insts, code_hash, user, spec);
    // (Only the programs that trace: every other key stays as it was.)
    let tracing = traces(code_hash, &insts);
    // (`DS_BVH_MISS`: the answer is "nothing hit", whoever would have tested.)
    spec.bvh_miss = tracing && bvh_miss(addr);
    ray_modes(spec, tracing);
    if tracing {
        // (Named once each way: the profile's lines give programs by address.)
        static NAMED: Mutex<std::collections::BTreeSet<(u64, bool, bool)>> = Mutex::new(std::collections::BTreeSet::new());
        if NAMED.lock().insert((addr, spec.bvh_hw, spec.bvh_miss)) {
            crate::info!("gpu: {:?} program {addr:#x} (code {code_hash:#x}) tests rays: {}", spec.stage, if spec.bvh_miss { "not at all, nothing is hit" } else if spec.bvh_hw { "the card's instruction" } else { "in arithmetic" });
        }
    }
    let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::ShaderPrepare);
    // Diagnostics (DS_PROFILE_GPU with DS_PROFILE_REPEATS=1: hashing every
    // word read and a global set per preparation inflate the prepare times
    // the profile reports): the inputs that would key a cached preparation.
    static REPEAT_STATS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let repeat_stats = *REPEAT_STATS.get_or_init(|| std::env::var("DS_PROFILE_REPEATS").ok().as_deref() == Some("1"));
    let repeat_key = (repeat_stats && super::exec::profiling_on()).then(|| {
        let mut h = super::fx::FxHasher::default();
        h.write_u64(addr);
        h.write_u64(code_hash);
        for &w in &user[..(spec.user_sgprs as usize).min(user.len())] {
            h.write_u32(w);
        }
        spec.hash(&mut h);
        h.finish()
    });
    // The plan depends only on the program and the user-data layout (data
    // loads read by the CPU).
    let plan_key = code_hash ^ (spec.user_sgprs as u64) << 48 ^ (spec.user_base as u64) << 56 ^ crate::gpu::shaders::plan_mode(code_hash);
    // R2: this plan's per-thread record (`PlanRec`), put back on return.
    let mut rec = PlanRecGuard::take(super::tune::r2(), plan_key);
    let cached = rec.get().and_then(|r| r.plan.clone()).or_else(|| LOCAL_PLANS.with(|c| c.borrow().get(&plan_key).cloned())).or_else(|| {
        let p = std::rc::Rc::new(PLANS.lock().as_ref().and_then(|m| m.get(&plan_key).cloned())?);
        LOCAL_PLANS.with(|c| c.borrow_mut().insert(plan_key, p.clone()));
        Some(p)
    });
    let mut analysed = None;
    let plan = match cached {
        Some(p) => p,
        None => {
            if let Some(why) = super::refusals::known(plan_key) {
                return Err(format!("{:?} shader {addr:#x} (code {code_hash:#x}): {why}", spec.stage));
            }
            let p = plan_once(plan_key, || {
                let t0 = std::time::Instant::now();
                let _waits = super::shaderpause::recording_waits();
                let p = rdna::analysis::analyze_opts(&insts, spec.user_sgprs, spec.user_base, salted(plan_key, code_hash, spec.user_sgprs, spec.user_base), gpu_lengths());
                analysed = Some(t0.elapsed());
                let ms = t0.elapsed().as_millis();
                if ms >= 100 {
                    crate::info!("{:?} shader {addr:#x}: analysis took {ms} ms ({} instructions)", spec.stage, insts.len());
                }
                p
            });
            let p = std::rc::Rc::new(p);
            LOCAL_PLANS.with(|c| c.borrow_mut().insert(plan_key, p.clone()));
            p
        }
    };
    if let Some(r) = rec.get_mut() {
        if r.plan.is_none() {
            r.plan = Some(plan.clone());
        }
    }
    if let Some(why) = refused(&plan) {
        if let Some(took) = analysed {
            super::refusals::note(plan_key, took, &why);
        }
        // (The refused program saved once, as `capture::save_program` allows: development
        // checkouts or DS_CAPTURE_CODE=1.)
        static SAVED: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
        let saved = if SAVED.lock().get_or_insert_with(Default::default).insert(addr) { super::capture::save_program(addr).map(|f| format!("; program saved to {}", f.display())).unwrap_or_default() } else { String::new() };
        return Err(format!("{:?} shader {addr:#x} (code {code_hash:#x}): {}{saved}", spec.stage, why));
    }
    // Bits past a hole the plan doesn't read as buffers it doesn't write (`holes`: the same code
    // under another user-data layout numbers its resources otherwise): read as bound.
    let misfit = holes_now(addr, code_hash) & spec.gpu_res & !super::holes::fitting(plan.resources.iter().map(super::holes::fits));
    if misfit != 0 {
        spec.gpu_res &= !misfit;
        super::holes::misfit(addr, misfit);
    }
    stored_holes(spec, plan_key, &plan);
    if !plan.flats.is_empty() && VERTEX_WORDS_OF.with(|c| c.get()) != plan_key {
        return Err(VERTEX_WORDS_MISSING.into());
    }
    if spec.stage == Stage::Fragment && plan.resources.iter().any(|r| r.kind == ResKind::ImageTable && !r.written) {
        prep_lap_tables();
    }
    prep_lap(3);
    prep_lap(4);
    let map_gen = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let images_gen = super::images::GPU_IMAGES_GEN.load(std::sync::atomic::Ordering::Acquire);
    let sizes = match rec.get() {
        Some(r) if r.hints_known => r.hints,
        _ => READ_HINTS.with(|h| h.borrow().get(&plan_key).copied().unwrap_or([0; 3])),
    };
    // All its tables' picks at once (`PickGroup`): asked for at the first table that needs its own.
    let group = match rec.get_mut() {
        Some(r) if super::tune::group_picks() > 0 && !plan.table_picks.is_empty() => r.group.get_or_insert_with(|| PickGroup::of(&plan).map(std::rc::Rc::new)).clone(),
        _ => None,
    };
    let mut tables = StageTables::new(&plan, plan_key, addr, spec.stage, user, group.as_deref(), spec.learn);
    // (The last table's V#, where it lies: a stage's tables are mostly the same one.)
    let mut table_at: Option<(u64, [u32; 8])> = None;
    let mut rd = Reader::with_sizes(addr, sizes);
    if rec.get().is_some() {
        rd.load_spans();
    }
    let mut resources = pool::resolved(plan.resources.len());
    let mut res_addrs = pool::addrs(plan.resources.len());
    let mut dim_checks = Vec::new();
    spec.resources.clear();
    spec.resources.reserve(plan.resources.len());
    let fmt_mask = if plan.resources.iter().any(|r| r.kind == ResKind::Buffer) {
        match rec.get_mut() {
            Some(r) => *r.fmt.get_or_insert_with(|| LOCAL_FORMATS.with(|c| *c.borrow_mut().entry(plan_key).or_insert_with(|| shared_scan(1, plan_key, || format_resources(&insts, &plan))))),
            None => LOCAL_FORMATS.with(|c| *c.borrow_mut().entry(plan_key).or_insert_with(|| shared_scan(1, plan_key, || format_resources(&insts, &plan)))),
        }
    } else {
        0
    };
    let fmt_wide = if fmt_mask != 0 && spec.stage == Stage::Compute { LOCAL_WIDE.with(|c| *c.borrow_mut().entry(plan_key).or_insert_with(|| shared_scan(WIDE_SCAN, plan_key, || wide_formats(&insts, &plan)))) } else { 0 };
    // Buffers specialized to their one format (a bit per resource, all past 62 one):
    // `fmt_run_time` while their translation is missing.
    let mut specialized = 0u64;
    // The offsets of the entries of picked tables, by resource (`translate::pick_info_offset`).
    spec.learn = translate::Learn::No;
    let many = formats_at_run_time(plan.resources.len(), odd_null());
    for (i, res) in plan.resources.iter().enumerate() {
        let mut w = [0u32; 8];
        let src = match res.dwords.first() {
            Some(Prov::Mem(ptr, off)) => rd.chain(plan.chain_ids.get(plan.loads.len() + i).copied().unwrap_or(u32::MAX), ptr, user).map(|b| b + *off as u64),
            _ => None,
        };
        res_addrs.push(src);
        // A descriptor in consecutive words: one block read.
        let n = res.dwords.len().min(8);
        let table = res.kind == ResKind::ImageTable && n == 4;
        let block = plan.blocks.get(i).copied().unwrap_or(false)
            && src.is_some_and(|b| {
                if let Some((_, v)) = table_at.filter(|&(a, _)| table && a == b) {
                    w = v;
                    return true;
                }
                let ok = rd.read_into(b, &mut w[..n]);
                if ok && table {
                    table_at = Some((b, w));
                }
                ok
            });
        // (A T# picked from an array by the draw's constants, `resource_words`.)
        let picked = res.kind == ResKind::Image && matches!(res.dwords[0], Prov::Expr(_));
        let whole = if !picked || low_bit(i) == 0 {
            None
        } else {
            // (Fixed for a plan: comparing the dwords' expressions cost each draw more than the read.)
            rec.get_mut().map(|r| *r.whole.get_or_insert_with(|| plan.resources.iter().enumerate().filter(|(_, r)| picked_whole(&r.dwords)).fold(0, |m, (k, _)| m | low_bit(k))) & low_bit(i) != 0)
        };
        // (A run-time image's T# is read by the program itself, from the heap: `rtimages`.)
        if res.kind == ResKind::RuntimeImage {
            let dim = insts.iter().find(|x| x.enc == rdna::Enc::Mimg && plan.inst_res.get(&x.pc).is_some_and(|y| y.0 == i)).map(|x| x.mimg_dim()).unwrap_or(1);
            let dim = match dim {
                5 => ImageDim::D2Array,
                2 => ImageDim::D3,
                3 => ImageDim::Cube,
                _ => ImageDim::D2,
            };
            spec.resources.push(ResSpec::Image { dim, class: runtime_image_class(&insts, &plan, i), depth: false, order: 0 });
            resources.push(Resolved::Image(Tsharp::decode(&[0; 8])));
            continue;
        }
        if !block {
            if let Err(k) = resource_words(&mut rd, &plan, i, whole, user, &mut w) {
                return Err(format!("{:?} shader {addr:#x}: resource {i} dword {k} unresolvable ({:?})", spec.stage, res.dwords[k]));
            }
        }
        match res.kind {
            // (Taken before its words are read, above.)
            ResKind::RuntimeImage => return Err(format!("{:?} shader {addr:#x}: run-time image {i} reached the resolved ones", spec.stage)),
            ResKind::Buffer => {
                let mut v = Vsharp::decode(&w);
                if reads_format(fmt_mask, &plan, i) && !res.runtime {
                    note_odd_format(spec.stage, addr, code_hash, i, &v, &res.dwords);
                }
                if res.picked {
                    note_picked(code_hash, addr, i, &v);
                }
                if res.open {
                    v.num_records = open_records(addr, &plan, i, user, v.stride as u32);
                } else if count_in_doubt(&v) {
                    v.num_records = believed_count(addr, &plan, i, user, &v);
                }
                // Raw accesses do not read the format and swizzle (see
                // `format_resources`).
                // (Compute stages: read from the V# when the program runs
                // where the decoder can; +4.7% at four walk places,
                // FINDINGS.md 2026-11-02 late afternoon. Stored buffers too
                // since 2026-11-18: `rdna::translate::FORMAT_RT` packs
                // stores.)
                let (format, dst_sel) = if res.runtime {
                    // (Its V# is in the program's registers, format included.)
                    if res.formatted { (translate::FORMAT_RT, 0) } else { (0, 0) }
                } else if !reads_format(fmt_mask, &plan, i) {
                    (0, 0)
                } else if many && spec.stage == Stage::Compute && decodes_at_run_time(v.format) {
                    (translate::FORMAT_RT, 0)
                } else if spec.stage == Stage::Compute && translate::rt_format_entry(v.format as u16) != 0 {
                    if fmt_census_on() {
                        fmt_census_note(code_hash, addr, i, v.format as u16, v.dst_sel as u16);
                    }
                    // (Specialized while its program and resource see one
                    // format: GPU busy -1.5% at the vista and -1.9% at Doran,
                    // frames +0.6-0.7%, FINDINGS.md 2026-11-06.)
                    if single_format(code_hash, i, v.format, v.dst_sel) {
                        specialized |= 1 << i.min(63);
                        (v.format, v.dst_sel)
                    } else {
                        (translate::FORMAT_RT, 0)
                    }
                } else if let Some((format, dst_sel)) = (spec.stage == Stage::Compute).then(|| null_format(code_hash, i, &v, fmt_wide, || uses(plan_key, &insts, &plan)[i].format)).flatten() {
                    if format != translate::FORMAT_RT {
                        specialized |= 1 << i.min(63);
                    }
                    (format, dst_sel)
                } else {
                    (v.format, v.dst_sel)
                };
                spec.resources.push(ResSpec::Buffer { format, dst_sel });
                resources.push(Resolved::Buffer(v));
            }
            ResKind::Global => {
                spec.resources.push(ResSpec::Global);
                resources.push(Resolved::Global(w[0] as u64 | ((w[1] as u64) << 32), res.extent.map(|e| e as u64)));
            }
            ResKind::Image => {
                let mut t = Tsharp::decode(&w);
                let dim_info = image_dim_key(plan_key, &insts, &plan, i, spec.stage);
                if image_dim_check() {
                    let facts = image_facts(rec.get_mut(), plan_key, &insts, &plan, i);
                    keep_image_dim_check(&mut dim_checks, i, t, dim_info, legacy_image_bound(&t, facts, picked));
                }
                let dim_key = image_binding_key(dim_info, t.dim());
                if res.dwords.len() == 4 {
                    R128_IMAGES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if t.has_address() && t.dim().is_some() {
                        R128_IMAGES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                // A null T# (no address, or a type that is no image's: an unused slot the title
                // left zero) reads 0, as on the hardware; it is bound with its instructions'
                // dimension. So is any entry picked from a table that the program does not reach
                // (a material without this texture), whatever its words. Written images still
                // need a real one.
                let null = !t.has_address() || t.dim().is_none();
                // A multisampled target's sample map also reads 0 (`Tsharp::is_fmask`).
                if !res.written && (null || t.is_fmask() || picked && super::images::vk_format(t.format).is_none()) {
                    t = Tsharp::decode(&[0; 8]);
                    let inst = image_facts(rec.get_mut(), plan_key, &insts, &plan, i).dim;
                    let (dim, class) = image_null_shape(plan_key, i, inst, dim_key, null_class(spec.stage, plan_key, &insts, &plan, i));
                    spec.resources.push(ResSpec::Image { dim, class, depth: true, order: 0 });
                    resources.push(Resolved::Image(t));
                    continue;
                }
                // A written null T# drops its stores on the hardware (GTA 6's scene resolve,
                // cs 0x1075ec7a00, leaves an optional output slot zero): bound as a null storage
                // view where null descriptors are allowed (robustness2), with its instructions'
                // dimension. Refused before, the whole dispatch was skipped and the frame after
                // it went black.
                if res.written && null && super::hal::caps().null_images {
                    if NULL_STORES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                        crate::info!("shaders: {:?} shader {addr:#x} writes image resource {i} through a null T# (type {}): bound as a null storage view, its stores dropped", spec.stage, t.ty);
                    }
                    t = Tsharp::decode(&[0; 8]);
                    spec.resources.push(ResSpec::Image { dim: image_facts(rec.get_mut(), plan_key, &insts, &plan, i).dim, class: null_class(spec.stage, plan_key, &insts, &plan, i), depth: true, order: 0 });
                    resources.push(Resolved::Image(t));
                    continue;
                }
                let dim = t.dim().ok_or_else(|| format!("{:?} shader {addr:#x}: image resource {i} has type {}", spec.stage, t.ty))?;
                // (Every image, where `d2_resources` knows the first 64.)
                let mut by_inst = None;
                if !res.written && odd_null() {
                    let ImageFacts { keyed, dim: inst, .. } = image_facts(rec.get_mut(), plan_key, &insts, &plan, i);
                    let shape = match (dim_key, keyed) {
                        (Some(k), _) => dim_fits_strict(k.inst, dim),
                        (_, Some(_)) => matches!(dim, ImageDim::D2 | ImageDim::D2Array),
                        (_, None) => !no_texture_of(inst, dim),
                    };
                    if !shape || super::images::vk_format(t.format).is_none() {
                        ODD_NULLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let (dim, class) = image_null_shape(plan_key, i, inst, dim_key, null_class(spec.stage, plan_key, &insts, &plan, i));
                        spec.resources.push(ResSpec::Image { dim, class, depth: true, order: 0 });
                        resources.push(Resolved::Image(Tsharp::decode(&[0; 8])));
                        continue;
                    }
                    by_inst = keyed;
                }
                let dim = by_inst.unwrap_or(dim);
                // (Compute: addressed as 3D by its instructions, sampled, a
                // 2D or 3D texture: one translation for both, FINDINGS.md
                // 2026-11-02 evening.)
                let dim = if spec.stage == Stage::Compute
                    && matches!(t.ty, 9 | 10)
                    && !res.written
                    && match rec.get_mut() {
                        Some(r) => *r.dim3.get_or_insert_with(|| LOCAL_DIM3.with(|c| *c.borrow_mut().entry(plan_key).or_insert_with(|| d3_resources(&insts, &plan)))),
                        None => LOCAL_DIM3.with(|c| *c.borrow_mut().entry(plan_key).or_insert_with(|| d3_resources(&insts, &plan))),
                    } & low_bit(i)
                        != 0
                {
                    ImageDim::D3OrD2
                } else {
                    dim
                };
                // (A sampled or loaded 2D or 2D-array texture keyed by the dimension
                // its instructions address, `d2_resources`; the binding's view follows the key.)
                let dim = if matches!(dim, ImageDim::D2 | ImageDim::D2Array) && !res.written && dim_by_instructions() {
                    let (only2d, only2da) = match rec.get_mut() {
                        Some(r) => *r.dim2.get_or_insert_with(|| LOCAL_DIM2.with(|c| *c.borrow_mut().entry(plan_key).or_insert_with(|| d2_resources(&insts, &plan)))),
                        None => LOCAL_DIM2.with(|c| *c.borrow_mut().entry(plan_key).or_insert_with(|| d2_resources(&insts, &plan))),
                    };
                    let bit = low_bit(i);
                    if only2da & bit != 0 {
                        ImageDim::D2Array
                    } else if only2d & bit != 0 {
                        ImageDim::D2
                    } else {
                        dim
                    }
                } else {
                    dim
                };
                let dim = dim_key.map_or(dim, |k| image_key_dim(k, dim));
                super::lodstats::note(&t.raw);
                // `depth` is decided below for all images at once.
                let order = if res.written { super::images::shader_order(t.format, t.dst_sel) } else { 0 };
                spec.resources.push(ResSpec::Image { dim, class: num_class(t.format), depth: true, order });
                resources.push(Resolved::Image(t));
            }
            ResKind::Sampler => {
                spec.resources.push(sampler_spec(w[0]));
                resources.push(Resolved::Sampler([w[0], w[1], w[2], w[3]]));
            }
            // A table that is written: the views of the image that its list's first record names, and
            // no others (the words past the list's end would name textures this program does not
            // write). GTA VI's terrain clears and moves the levels of its page table so, a level
            // per workgroup layer.
            ResKind::ImageTable if res.written => {
                let v = Vsharp::decode(&w);
                let size = if res.layout.r128 { 16 } else { 32 };
                let tbase = v.base;
                let unlisted = || format!("{:?} shader {addr:#x}: image table {i} is written without a list of its entries", spec.stage);
                let pc = res.table.ok_or_else(unlisted)?;
                let unnamed = || format!("{:?} shader {addr:#x}: written image table {i} names no entry", spec.stage);
                // (Each workgroup's own, by its number: one of the SGPRs that follow the user data,
                // `COMPUTE_PGM_RSRC2`'s TGID_X_EN to TGID_Z_EN. The first workgroup's is always run.)
                let ids = (spec.cs_rsrc2 >> 7 & 7).count_ones() as u16;
                let by_group = plan.group_tables.get(&pc).is_some_and(|&s| spec.stage == Stage::Compute && s < spec.user_base + spec.user_sgprs + ids);
                let (mut at, lead) = match plan.table_picks.get(&pc) {
                    Some(l) => {
                        let at = rd.record_picks((plan_key, pc), size, l, user);
                        match l.place(size, &mut ExprReader { rd: &mut rd, user, record: FIRST_RECORD }) {
                            Some(Some(p)) => (at, p),
                            _ => return Err(unnamed()),
                        }
                    }
                    None if plan.finite_tables.contains_key(&pc) => {
                        let at = plan.finite_tables[&pc].clone();
                        if at.is_empty() || at.len() > rdna::translate::IMAGE_TABLE_LEN as usize { return Err(unlisted()); }
                        let first = at[0];
                        (at, first)
                    }
                    None if by_group => {
                        let (from, step) = (res.layout.start - res.layout.first(), res.layout.stride);
                        let last = v.extent().checked_sub(res.layout.start as u64 + size as u64).ok_or_else(unnamed)? / step as u64;
                        let at: Vec<u32> = (0..=last.min(rdna::translate::IMAGE_TABLE_LEN as u64 - 1)).map(|k| from + step * k as u32).collect();
                        (at, from)
                    }
                    None => return Err(unlisted()),
                };
                let mut load = |p: u32| {
                    let mut d = [0u32; 8];
                    let words = if res.layout.r128 { 4 } else { 8 };
                    rd.read_into(tbase + p as u64 + res.layout.first() as u64, &mut d[..words]).then(|| Tsharp::decode(&d))
                };
                let t0 = load(lead).filter(|t| t.has_address() && super::images::vk_format(t.format).is_some()).ok_or_else(|| format!("{:?} shader {addr:#x}: written image table {i} has no usable T#", spec.stage))?;
                let dim = t0.dim().ok_or_else(|| format!("{:?} shader {addr:#x}: written image table {i} has type {}", spec.stage, t0.ty))?;
                let named = at.len();
                let mut entries = Vec::with_capacity(at.len());
                at.retain(|&p| match load(p) {
                    Some(t) if written_table_compatible(&t, &t0, plan.finite_tables.contains_key(&pc)) => {
                        entries.push(Some(t));
                        true
                    }
                    _ => false,
                });
                static SEEN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
                let mut seen = SEEN.lock();
                if !seen.contains(&addr) {
                    seen.push(addr);
                    if by_group && entries.len() < named {
                        crate::warn!("shaders: {addr:#x}: image table {i} has {named} workgroups' images, {} of them the first one's: stores to the others are left out", entries.len());
                    }
                    let levels: Vec<u32> = entries.iter().flatten().map(|t: &Tsharp| t.base_level).collect();
                    crate::info!("shaders: {addr:#x} writes image table {i}: {:#x} {}x{} format {}, levels {levels:?} of {named} entries named", t0.base, t0.width, t0.height, t0.format);
                }
                drop(seen);
                spec.resources.push(ResSpec::Image { dim, class: num_class(t0.format), depth: false, order: super::images::shader_order(t0.format, t0.dst_sel) });
                resources.push(Resolved::ImageTable(entries));
                tables.pick_list(i, at);
            }
            ResKind::ImageTable if res.table.is_some_and(|pc| plan.table_choices.contains_key(&pc)) => {
                let at = &plan.table_choices[&res.table.unwrap()];
                let v = Vsharp::decode(&w);
                let words = if res.layout.r128 { 4 } else { 8 };
                let mut raw = Vec::with_capacity(at.len());
                for &offset in at {
                    let a = descriptor_choice_address(&v, offset, res.layout.first(), words)
                        .ok_or_else(|| format!("shader {addr:#x}: descriptor choice is outside its buffer"))?;
                    let mut d = [0u32; 8];
                    if !rd.read_into(a, &mut d[..words]) { return Err(format!("shader {addr:#x}: descriptor choice is unreadable")); }
                    raw.push(d);
                }
                let facts = image_facts(rec.get_mut(), plan_key, &insts, &plan, i);
                let (entries, dim, class, order) = descriptor_choices(raw, res.dim, facts)?;
                spec.resources.push(ResSpec::Image { dim, class, depth: false, order });
                resources.push(Resolved::ImageTable(entries));
                tables.pick_list(i, at.clone());
            }
            ResKind::ImageTable => {
                let tl0 = if prep_laps_on() { crate::hostarch::cycles() } else { 0 };
                // Entries of 32 bytes (T#s) from the table's base: a V#'s
                // range, or from a pointer (a T#-sized s_load at a run-time
                // offset) as many as the analysis saw loaded at constant
                // offsets, else up to the first entry that is no usable T#
                // (at most 32: the title's waterfall loops select entries by
                // a 32-bit mask).
                let TableShape { tbase, n, stop, cut } = table_shape(res, &w);
                let tbase = tbase + res.layout.start as u64;
                #[cfg(gpu_vulkan)]
                // The resident heap currently reads eight words; four-word entries use the CPU table reader.
                if super::rtimages::resident_accepting() && cut && !res.written && !res.layout.r128 && res.dwords.len() == 4 && res.layout.stride >= 32
                    && plan.runtime_samplers.is_empty()
                    && !insts.iter().any(|x| x.enc == rdna::Enc::Mimg && x.w0 & (1 << 15) != 0)
                    && !insts.iter().any(|x| x.enc == rdna::Enc::Mimg && plan.inst_res.get(&x.pc).is_some_and(|&(r, _)| plan.resources[r].kind == ResKind::ImageTable) && (x.mimg_dim() == 3 || x.mimg_dim() >= 6))
                    && plan.resources.iter().filter(|r| r.kind == ResKind::ImageTable).all(|r| !r.written && !r.layout.r128 && r.dwords.len() == 4 && r.layout.stride >= 32 && !r.table.and_then(|pc| plan.table_picks.get(&pc)).is_some_and(|p| p.by_branch()))
                {
                    let v = Vsharp::decode(&w);
                    let base = v.base.checked_add(res.layout.start as u64).ok_or("resident table base overflow")?;
                    let count = v.extent().checked_sub(res.layout.start as u64 + 32).map_or(0, |n| n / res.layout.stride as u64 + 1);
                    let count = u32::try_from(count).map_err(|_| "resident table count overflow")?;
                    let table = super::residenttables::Table::new(base, count, res.layout.stride)?;
                    let dim = insts.iter().find(|x| x.enc == rdna::Enc::Mimg && plan.inst_res.get(&x.pc).is_some_and(|y| y.0 == i)).map(|x| x.mimg_dim()).unwrap_or(1);
                    let dim = match dim { 0 => ImageDim::D1, 2 => ImageDim::D3, 4 => ImageDim::D1Array, 5 => ImageDim::D2Array, _ => ImageDim::D2 };
                    let class = runtime_image_class(&insts, &plan, i);
                    spec.resources.push(ResSpec::ResidentImage { dim, class });
                    resources.push(Resolved::ResidentTable { base: table.base(), count: table.count(), stride: table.stride(), class: translate::runtime_heap_class(dim, class) });
                    continue;
                }

                let facts = image_facts(rec.get_mut(), plan_key, &insts, &plan, i);
                let (entries, dim, class) = tables.table(&mut rd, i, &w, TableShape { tbase, n, stop, cut }, tl0, facts, None)?;
                spec.resources.push(ResSpec::Image { dim, class, depth: false, order: 0 });
                resources.push(Resolved::ImageTable(entries));
            }
        }
    }
    tables.finish(&mut rd, &mut resources);
    spec.learn = tables.learn;
    prep_lap(5);
    let res_reads = rd.reads.len();
    // Depth views keep the hardware comparison, color views emulate it: the
    // image cache decides, for the images comparison instructions sample
    // (the others' translation does not depend on it).
    let mut cmp_images = 0u64;
    let mut cmp_depth = 0u64;
    if super::tune::cmp_emulate() && resources.iter().any(|r| matches!(r, Resolved::Image(_))) {
        cmp_images = match rec.get_mut() {
            Some(r) => *r.cmp.get_or_insert_with(|| compare_images(plan_key, &insts, &plan)),
            None => compare_images(plan_key, &insts, &plan),
        };
        for (r, s) in resources.iter().zip(spec.resources.iter_mut()) {
            if let (Resolved::Image(_), ResSpec::Image { depth, .. }) = (r, s) {
                *depth = false;
            }
        }
        if cmp_images != 0 {
            for (i, (r, s)) in resources.iter().zip(spec.resources.iter_mut()).enumerate() {
                if let (Resolved::Image(t), ResSpec::Image { depth, .. }) = (r, s) {
                    if i < 64 && cmp_images & (1 << i) != 0 {
                        *depth = super::images::depth_view(t);
                        if *depth {
                            cmp_depth |= 1 << i;
                        }
                    }
                }
            }
        }
    }
    prep_lap(6);
    // Translations do not depend on the program's address (see
    // translate::code_base_offset): copies of a program share one, and its
    // pipeline (the Vulkan pipeline cache finds it again in the next run).
    static BY_ADDRESS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let by_address = *BY_ADDRESS.get_or_init(|| std::env::var_os("DS_WAVEMASK").is_some() || std::env::var_os("DS_LOCKSTEP_OFF").is_some() || std::env::var_os("DS_TR_PICK").is_some());
    let base = spec.code_base;
    if !by_address {
        spec.code_base = 0;
    }
    // (Under R2 a spec from the template the latest translation's spec came
    // from equals it but for its resources: those alone are compared.)
    let mut tmpl = tmpl;
    let last_hit = match rec.get() {
        Some(r) => r
            .last_tr
            .as_ref()
            .filter(|t| {
                if tmpl != 0 && r.last_tmpl == tmpl {
                    let same = t.spec.resources == spec.resources && t.spec.learn == spec.learn;
                    if r2_check() {
                        R2_CHECKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if same != (t.spec == *spec) && R2_CHECKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40 {
                            crate::info!("r2 check: {:?} {addr:#x}: the translation found by the template's number ({same}) differs from the full comparison", spec.stage);
                        }
                    }
                    same
                } else {
                    t.spec == *spec
                }
            })
            .cloned(),
        None => LAST_TRANSLATIONS.with(|c| c.borrow().get(&plan_key).filter(|t| t.spec == *spec).cloned()),
    };
    let from_last = last_hit.is_some();
    // Another spec than the plan's last one, so maybe one nothing is made for yet: a buffer with a
    // hole now is read through the page table from this pipeline on. Found by the binding alone
    // (which still finds the holes that come later) the pipeline made here was used once.
    if !from_last && holes_ahead(spec, plan_key, code_hash, addr, &plan, &resources) {
        // (Not what the template says any more.)
        tmpl = 0;
    }
    let (fast, fast_hit) = match last_hit {
        Some(t) => (0, Some(t)),
        None => {
            let fast = {
                let mut h = super::fx::FxHasher::default();
                spec.hash(&mut h);
                h.finish()
            };
            (fast, FAST_TRANSLATIONS.with(|c| c.borrow().get(&(plan_key, fast)).filter(|t| t.spec == *spec).cloned()))
        }
    };
    let key_spec = if fast_hit.is_none() { Some(spec.clone()) } else { None };
    let spec_hash = match &key_spec {
        Some(ks) => {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            ks.hash(&mut h);
            h.finish()
        }
        None => 0,
    };
    spec.code_base = base;
    let tr = if let Some(t) = fast_hit {
        t
    } else {
        // (A specialized key being made in the background is missing until
        // its pipeline is made too.)
        let pending = specialized != 0 && fmt_pending(plan_key, spec_hash);
        let cached = if pending {
            None
        } else {
            LOCAL_TRANSLATIONS.with(|c| c.borrow().get(&(plan_key, spec_hash)).cloned()).or_else(|| {
                let t = TRANSLATIONS.lock().as_ref().and_then(|m| m.get(&(plan_key, spec_hash)).cloned())?;
                LOCAL_TRANSLATIONS.with(|c| c.borrow_mut().insert((plan_key, spec_hash), t.clone()));
                Some(t)
            })
        };
        // A first use of a specialized key: the run-time variant runs while
        // the specialized translation and pipeline are made in the
        // background, when its own pipeline is made (instead of the command
        // processor stopping for them: 370-570 ms per particle program,
        // FINDINGS.md 2026-11-06 morning).
        let run_time = match (&cached, &key_spec) {
            (None, Some(ks)) if specialized != 0 && spec.stage == Stage::Compute && !fmt_failed(plan_key, spec_hash) => fmt_run_time(ks, plan_key, addr, &insts, &plan, spec.code_base),
            _ => None,
        };
        if let (Some(_), Some(ks)) = (&run_time, &key_spec) {
            FMT_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if !pending {
                let queued = fmt_later(FmtJob { addr, insts: insts.0.clone(), plan: (*plan).clone(), plan_key, spec_hash, spec: spec.clone(), key_spec: ks.clone() });
                if queued && super::precompile::learning() {
                    super::precompile::first_translation(addr, &insts, &plan, code_hash, ks);
                }
            }
        } else if cached.is_none() && specialized != 0 && spec.stage == Stage::Compute {
            FMT_STATS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let t = match (cached, run_time) {
            (Some(t), _) | (None, Some(t)) => t,
            (None, None) => {
                if spec.stage == Stage::Compute && super::precompile::learning() {
                    if let Some(ks) = &key_spec {
                        super::precompile::first_translation(addr, &insts, &plan, code_hash, ks);
                    }
                }
                let t = translate_kept(addr, &insts, &plan, plan_key, spec_hash, spec, key_spec.clone().unwrap_or_else(|| spec.clone()))?;
                LOCAL_TRANSLATIONS.with(|c| c.borrow_mut().insert((plan_key, spec_hash), t.clone()));
                t
            }
        };
        // This thread's handle on it.
        let t = Arc::new(Local(t));
        if key_spec.as_ref().is_some_and(|ks| *ks == t.spec) {
            FAST_TRANSLATIONS.with(|c| c.borrow_mut().insert((plan_key, fast), t.clone()));
        }
        t
    };
    if let Some(r) = rec.get_mut() {
        // (Whole specs compared equal: the template's number holds for it.)
        r.last_tmpl = tmpl;
    }
    if !from_last {
        match rec.get_mut() {
            Some(r) => r.last_tr = Some(tr.clone()),
            None => {
                LAST_TRANSLATIONS.with(|c| c.borrow_mut().insert(plan_key, tr.clone()));
            }
        }
    }
    prep_lap(7);
    // Scalar-load data, resolved now.
    let mut sgpr_data = pool::words((translate::sgpr_data_dwords(&tr.plan) as usize).max(translate::SGPR_DATA_USER as usize));
    sgpr_data.extend_from_slice(user);
    sgpr_data.resize(translate::SGPR_DATA_USER as usize, 0);
    let mut data_loads = pool::loads(tr.plan.load_data.iter().filter(|&&d| d).count());
    for (j, l) in tr.plan.loads.iter().enumerate() {
        let base = rd.chain(tr.plan.chain_ids.get(j).copied().unwrap_or(u32::MAX), &l.ptr, user);
        let start = sgpr_data.len();
        sgpr_data.resize(start + l.dwords as usize, 0);
        let Some(b) = base else { continue };
        let word = rd.words.len();
        if !rd.read_into(b + l.offset as u64, &mut sgpr_data[start..]) {
            for k in 0..l.dwords as usize {
                sgpr_data[start + k] = rd.u32(b + l.offset as u64 + 4 * k as u64).unwrap_or(0);
            }
        }
        if tr.plan.load_data.get(j).copied().unwrap_or(false) && rd.words.len() == word + l.dwords as usize {
            data_loads.push(DataLoad { sgpr: start as u32, addr: b + l.offset as u64, dwords: l.dwords, word: word as u32 });
        }
    }
    sgpr_data.resize(translate::sgpr_data_dwords(&tr.plan) as usize, 0);
    let cb = translate::code_base_offset(&tr.plan) as usize;
    sgpr_data[cb] = addr as u32;
    sgpr_data[cb + 1] = (addr >> 32) as u32;
    // Resource info blocks are filled when binding; until then no index
    // range check applies.
    let ri = translate::res_info_offset(&tr.plan) as usize;
    for k in 0..tr.plan.resources.len() {
        sgpr_data[ri + translate::RES_INFO_DWORDS as usize * k + 3] = u32::MAX;
    }
    for (r, p) in &tables.picks {
        let Some(at) = translate::pick_info_offset(&tr.plan, *r) else { continue };
        let list = &mut sgpr_data[at as usize..][..translate::IMAGE_TABLE_LEN as usize];
        if tr.plan.resources[*r].table.is_some_and(|pc| tr.plan.table_choices.contains_key(&pc)) {
            // The shader compares all eight live words, not a possibly aliased
            // base address. Empty entries are explicit all-zero descriptors.
            list.fill(0);
            let Resolved::ImageTable(entries) = &resources[*r] else { return Err("descriptor choices have no image array".into()) };
            for (k, entry) in entries.iter().enumerate() {
                if let Some(t) = entry { list[k * 8..k * 8 + 8].copy_from_slice(&t.raw); }
            }
        } else {
            // (Past the last one: never at or below an offset.)
            list.fill(u32::MAX);
            list[..p.len()].copy_from_slice(p);
        }
    }
    tables.write_lists(&mut sgpr_data, &tr.plan);
    tables.give_back();
    // (The V#s bound for those the program picks.)
    for (k, r) in resources.iter().enumerate() {
        if let (Some(at), Resolved::Buffer(v)) = (translate::picked_info_offset(&tr.plan, k), r) {
            sgpr_data[at as usize..at as usize + 2].copy_from_slice(&v.raw[..2]);
        }
    }
    // LOD information of the sampled images (hardware LOD statistics).
    for (k, r) in resources.iter().enumerate() {
        match r {
            Resolved::Image(t) => sgpr_data[ri + translate::RES_INFO_DWORDS as usize * k] = super::lodstats::info(t),
            Resolved::ImageTable(entries) => {
                let at = translate::table_lod_offset(&tr.plan, k, spec.learn) as usize;
                for (j, t) in entries.iter().enumerate().take(translate::table_len(&tr.plan, k, spec.learn) as usize) {
                    sgpr_data[at + j] = t.as_ref().map(super::lodstats::info).unwrap_or(0);
                }
            }
            _ => {}
        }
    }
    // A tessellation pass whose user SGPRs leave no room for its parameters: they follow the
    // data (`Tess::appended`, `translate::tess_params_at`).
    let (params, n) = tess_appended(spec);
    if n > 0 {
        let at = translate::tess_params_at(&tr.plan, spec.learn) as usize;
        sgpr_data.resize(sgpr_data.len().max(at + n), 0);
        sgpr_data[at..at + n].copy_from_slice(&params[..n]);
    }
    prep_lap(8);
    prep_lap_volume(rd.words.len(), rd.reads.len(), rd.ptrs.len(), resources.len());
    if super::slotcensus::on() {
        super::slotcensus::note_reads(&rd.reads);
    }
    if armed_census_on() {
        armed_census(spec.stage, &rd.reads, res_reads);
    }
    // The reader's references into the translation's plan end here.
    let used = [rd.reads.len() as u32, rd.words.len() as u32, rd.ptrs.len() as u32];
    match rec.get_mut() {
        Some(r) => {
            r.hints = used;
            r.hints_known = true;
        }
        None if used != sizes => {
            READ_HINTS.with(|h| h.borrow_mut().insert(plan_key, used));
        }
        None => {}
    }
    if rd.span_gen != u64::MAX {
        rd.save_spans();
    }
    let Reader { reads, words, unread, chain_vals, .. } = rd;
    pool::put_addrs(chain_vals);
    let prepared = Prepared {
        stage: spec.stage,
        addr,
        found: Arc::new(Found { insts, tr, resources, res_addrs, reads, words, unread, data_loads, dim_checks }),
        sgpr_data,
        user: UserData::new(user),
        map_gen,
        images_gen,
        cmp_images,
        cmp_depth,
        code_hash,
        ahead: 1,
    };
    if let Some(k) = repeat_key {
        let tr = &prepared.tr;
        let bytes = note_repeat(spec.stage, k, &prepared.reads);
        let deps = user_deps(&tr.plan);
        let mut h = super::fx::FxHasher::default();
        h.write_u64(addr);
        h.write_u64(code_hash);
        for (i, &w) in user.iter().enumerate().take(32) {
            if deps & (1 << i) != 0 {
                h.write_u32(w);
            }
        }
        spec.hash(&mut h);
        note_repeat_deps(spec.stage, h.finish(), bytes);
    }
    prep_lap(9);
    prep_lap_end();
    Ok(prepared)
}

/// `DS_PC_CENSUS=1` (diagnosis, 2026-12-11): each program using instructions that move the
/// program counter (s_swappc_b64, s_setpc_b64, s_getpc_b64, s_call_b64), once: its sites
/// with the six instructions before each, and the program saved (`capture::save_program`):
/// how the title's shaders call subroutines, before the translator lowers them.
fn pc_census(addr: u64, stage: impl std::fmt::Debug, insts: &[rdna::Inst]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SEEN: parking_lot::Mutex<Option<std::collections::HashSet<u64>>> = parking_lot::Mutex::new(None);
    if !*ON.get_or_init(|| std::env::var("DS_PC_CENSUS").ok().as_deref() == Some("1")) {
        return;
    }
    let pc_op = |i: &rdna::Inst| matches!(i.base_name().unwrap_or(""), "s_swappc_b64" | "s_setpc_b64" | "s_call_b64");
    if !insts.iter().any(pc_op) || !SEEN.lock().get_or_insert_with(Default::default).insert(addr) {
        return;
    }
    let mut lines = Vec::new();
    for (k, i) in insts.iter().enumerate() {
        if pc_op(i) {
            let from = k.saturating_sub(6);
            lines.push(insts[from..=k].iter().map(rdna::disasm).collect::<Vec<_>>().join(" | "));
        }
    }
    let saved = super::capture::save_program(addr).map(|f| format!("; saved to {}", f.display())).unwrap_or_default();
    crate::info!("pc census: {stage:?} shader {addr:#x}: {} instructions, {} sites{saved}\n    {}", insts.len(), lines.len(), lines.join("\n    "));
}

#[test]
fn a_plan_goes_by_its_key() {
    let (code, users, base) = (0x1234_5678_9abc_def0u64, 16u16, 8u16);
    let key = code ^ (users as u64) << 48 ^ (base as u64) << 56;
    assert_eq!(salted(key, code, users, base), GpuLoads::Cpu);
    assert_eq!(salted(key ^ salt_of(GpuLoads::Vsharps), code, users, base), GpuLoads::Vsharps);
    assert_eq!(salted(key ^ loads_salt(), code, users, base), GpuLoads::Data);
    // (No program waits here: a hash comes back as it is.)
    assert_eq!(unsalted(code), code);
}

/// A vertex stage prepared ahead reads its registers from a snapshot; one it reads outside the
/// list voids the preparation, and with it every pipeline made ahead of its draw.
#[test]
fn a_vertex_snapshot_holds_what_its_preparation_reads() {
    struct Live;
    impl RegRead for Live {
        fn sh(&self, i: u32) -> u32 {
            i
        }
        fn ctx(&self, a: u32) -> u32 {
            a
        }
    }
    let r = StageRegs::capture(StageKind::Vertex, &Live);
    for a in [VGT_SHADER_STAGES_EN, 0x28818, 0x28810, 0x2843C] {
        assert_eq!(r.ctx(a), a);
    }
    assert!(!r.missed.load(std::sync::atomic::Ordering::Relaxed));
}

/// `Spec::ps_input_addr` from the context registers: SPI_PS_INPUT_ADDR with the front-face input's
/// form beside it (`translate::PS_FRONT_FACE_ALL_BITS`), where the input is read.
fn ps_input_addr(ctx: &dyn Fn(u32) -> u32) -> u32 {
    ps_input_addr_with(ctx, super::images::ms_real())
}

/// `ps_input_addr` with `tune msaa_real` given (`ms`).
fn ps_input_addr_with(ctx: &dyn Fn(u32) -> u32, ms: bool) -> u32 {
    let addr = ctx(SPI_PS_INPUT_ADDR);
    let addr = if addr & 1 << 12 != 0 && ctx(SPI_BARYC_CNTL) & 1 << 24 != 0 { addr | translate::PS_FRONT_FACE_ALL_BITS } else { addr };
    // (With `tune msaa_real`, a program reading ANCILLARY gets the sample only where the draw
    // iterates its samples, `translate::PS_ITER_SAMPLES`: otherwise once a pixel, sample 0.)
    if addr & 1 << 13 != 0 && ms {
        let iter = iterates_samples(ctx(PA_SC_MODE_CNTL_1), ctx(DB_EQAA));
        PS_ANCILLARY_ITER[iter as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if iter {
            return addr | translate::PS_ITER_SAMPLES;
        }
    }
    addr
}

const PA_SC_MODE_CNTL_1: u32 = 0x28A4C;
const DB_EQAA: u32 = 0x28804;

/// Whether a draw's pixel programs run once a sample: PA_SC_MODE_CNTL_1 PS_ITER_SAMPLE (bit 16,
/// the switch) with DB_EQAA PS_ITER_SAMPLES (bits 4-6, log2 of the samples iterated) not 0. (MW4
/// keeps PS_ITER_SAMPLES at 2 in every 4x draw and turns the switch on and off by draw.)
pub(crate) fn iterates_samples(mode_cntl_1: u32, eqaa: u32) -> bool {
    mode_cntl_1 >> 16 & 1 != 0 && eqaa >> 4 & 7 != 0
}

/// Pixel-program preparations reading ANCILLARY with `tune msaa_real`, [once a pixel, once a
/// sample] (`iterates_samples`).
pub(crate) static PS_ANCILLARY_ITER: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(test)]
mod front_face_tests {
    use super::*;

    /// The register by its number: at another (0x2878C, CB_BLEND3_CONTROL) the mark never came.
    #[test]
    fn all_bits_come_from_spi_baryc_cntl() {
        let regs = |reads: u32, baryc: u32| move |a: u32| match a {
            0x286D0 => reads,
            0x286E0 => baryc,
            _ => 0,
        };
        let marked = |reads, baryc| ps_input_addr(&regs(reads, baryc)) & translate::PS_FRONT_FACE_ALL_BITS != 0;
        assert!(marked(0x1702, 1 << 24));
        assert!(!marked(0x1702, 0));
        assert!(!marked(0x0702, 1 << 24), "the input isn't read");
    }
}

#[cfg(all(test, unix))]
mod code_copy_tests {
    /// Program words unmapped between the look and the copy: the copy fails, the thread lives.
    #[test]
    fn words_unmapped_before_their_copy_are_refused_not_faulted_on() {
        let page = 4096usize;
        let p = unsafe { libc::mmap(std::ptr::null_mut(), page, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        assert_ne!(p, libc::MAP_FAILED);
        let words: &'static [u32] = unsafe { std::slice::from_raw_parts_mut(p.cast::<u32>(), 16) };
        unsafe { std::ptr::copy_nonoverlapping([0xBF81_0000u32; 16].as_ptr(), p.cast::<u32>(), 16) };
        assert_eq!(super::copy_words(p as u64, words).as_deref(), Some(&[0xBF81_0000u32; 16][..]));
        // (Not unmapped yet: another test's thread was given the free page before the copy, and its
        // zeros were read. The copy fails alike on a page nothing may read.)
        assert_eq!(unsafe { libc::mprotect(p, page, libc::PROT_NONE) }, 0);
        assert_eq!(super::copy_words(p as u64, words), None);
        assert_eq!(unsafe { libc::munmap(p, page) }, 0);
    }
}

#[cfg(test)]
mod table_shape_tests {
    use super::*;

    fn program() -> (Vec<rdna::Inst>, Plan) {
        let insts = rdna::decode_program(&[
            0x7e100300, 0x7e4c0280, 0x7e4e0280, 0x7e500280, 0x7e180508,
            0x8f0c850c, 0xf42c0502, 0x18000000,
            (0x3c << 26) | (0xf << 8), 0x00051e26, 0xbf810000,
        ]).unwrap();
        let plan = rdna::analysis::analyze(&insts, 12, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        (insts, plan)
    }

    #[test]
    fn complete_descriptor_choices_keep_every_candidate_or_refuse() {
        let texture = |a: u32, format: u32, ty: u32| [a, format << 20, 0, (ty << 28) | 0xfac, 0, 0, 0, 0];
        let facts = ImageFacts { keyed: Some(ImageDim::D2), sampled: true, dim: ImageDim::D2, mixed: false };
        let short = Vsharp::decode(&[0x1000, 0, 16, 0, 0, 0, 0, 0]);
        let full = Vsharp::decode(&[0x1000, 0, 32, 0, 0, 0, 0, 0]);
        assert_eq!(descriptor_choice_address(&short, 0, 0, 4), Some(0x1000));
        assert_eq!(descriptor_choice_address(&short, 0, 0, 8), None);
        assert_eq!(descriptor_choice_address(&short, 0, 16, 4), None);
        assert_eq!(descriptor_choice_address(&full, 0, 16, 4), Some(0x1010), "second R128 entry of an eight-word load");
        assert_eq!(descriptor_choice_address(&full, 4, 0, 8), None);
        let a = texture(0x100000, 56, 9);
        let b = texture(0x200000, 56, 9);
        let (entries, dim, class, _) = descriptor_choices(vec![a, b, [0; 8]], 1, facts).unwrap();
        assert_eq!(dim, ImageDim::D2);
        assert_eq!(class, translate::NumClass::Float);
        assert_eq!(entries.iter().map(|t| t.map(|t| t.raw)).collect::<Vec<_>>(), [Some(a), Some(b), None]);
        // Every candidate is checked, including later words of another view at
        // the same address and an unsupported candidate after a valid one.
        let mut view = a;
        view[5] = 1;
        assert_eq!(descriptor_choices(vec![a, view], 1, facts).unwrap().0[1].unwrap().raw, view);
        for bad in [texture(0x300000, 511, 9), texture(0x300000, 60, 9), texture(0x300000, 56, 11), texture(0, 56, 9)] {
            assert!(descriptor_choices(vec![a, bad], 1, facts).is_err(), "{bad:x?}");
        }
        assert!(descriptor_choices(Vec::new(), 1, facts).is_err());
        assert!(descriptor_choices(vec![a; 9], 1, facts).is_err());
        assert!(descriptor_choices(vec![[0; 8]; 8], 1, facts).is_ok());
    }

    #[test]
    fn one_dim_tables_keep_one_key_whatever_the_first_entry() {
        let (insts, plan) = program();
        let r = plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).unwrap();
        assert_eq!(table_keyed(0x10000000000001, &insts, &plan, r).0, Some(ImageDim::D2));
        let mut keys = Vec::new();
        for dim in [ImageDim::D1, ImageDim::D2, ImageDim::Cube] {
            let mut spec = Spec::from_words("s1 c 12 0 0 0 614c01e1 1,1,1 0 0 - - - - 1 0 0 - 0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0 - -").unwrap();
            spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0 }).collect();
            spec.resources[r] = ResSpec::Image { dim, class: translate::NumClass::Float, depth: false, order: 0 };
            key_learned_spec(0x10000000000001, &insts, &plan, &mut spec);
            assert!(matches!(spec.resources[r], ResSpec::Image { dim: ImageDim::D2, .. }));
            keys.push(spec.to_words());
        }
        assert!(keys.windows(2).all(|w| w[0] == w[1]));
        assert_eq!(table_keyed_dim(1, false), None, "reference policy");
        assert_eq!(table_keyed_dim(3, true), None, "mixed instructions");
        assert_eq!(table_keyed_dim(0, true), None, "no instruction");
        assert_eq!(table_keyed_dim(8, true), None, "cube policy needs its own proof");
        assert_ne!(table_policy_set(0, true), table_policy_set(0, false), "A/B policies have separate serialized keys");
        let hash = |s: &Spec| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        let mut reference = Spec::compute([1, 1, 1]);
        reference.tr_set = table_policy_set(reference.tr_set, false);
        let mut keyed = reference.clone();
        keyed.tr_set = table_policy_set(keyed.tr_set, true);
        assert_ne!(hash(&reference), hash(&keyed), "the real store hash must separate A/B policies too");
    }

    #[test]
    fn one_dim_tables_with_other_dimensions_keep_their_original_rule() {
        let (insts, mut plan) = program();
        let r = plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).unwrap();
        let mut other = plan.resources[r].clone();
        other.dim = 1;
        plan.resources.push(other);
        assert!(mixed_image_table(&plan, r));
        assert_eq!(table_keyed(0x10000000000003, &insts, &plan, r).0, None);
    }

    /// Optional captured plaintext inputs, kept outside the repository: prove normalization
    /// on the very programs whose field-by-field variants were observed.
    #[test]
    #[ignore = "requires an external captured table-shape fixture"]
    fn captured_one_dim_table_variants_have_identical_keys() {
        let root = std::path::PathBuf::from(std::env::var_os("PRISM_TABLE_SHAPE_FIXTURE").expect("fixture directory"));
        let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("key-pairs.json")).unwrap()).unwrap();
        for case in cases.as_array().unwrap() {
            let hash = u64::from_str_radix(case["code"].as_str().unwrap(), 16).unwrap();
            let bytes = std::fs::read(root.join(format!("{hash:016x}.bin"))).unwrap();
            let words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            assert_eq!(hash_words(&words), hash);
            let insts = rdna::decode_program(&words).unwrap();
            let r = case["resource"].as_u64().unwrap() as usize;
            // Resource indices and resource vectors belong to this captured analysis mode.
            // GPU-load analysis may reorder them: feeding it the CPU vector tests another
            // binding, not another path through this same specialization.
            {
                let gpu_loads = case["gpu_loads"].as_bool().expect("captured analysis mode");
                let mut before = Spec::from_words(case["before"].as_str().unwrap()).unwrap();
                let mut after = Spec::from_words(case["after"].as_str().unwrap()).unwrap();
                let plan = rdna::analysis::analyze_opts(&insts, before.user_sgprs, before.user_base, gpu_loads, false);
                assert_eq!(plan.resources[r].kind, ResKind::ImageTable);
                assert!(!plan.resources[r].written);
                let dims = image_dim_masks(&insts, &plan);
                assert_eq!(dims[r], 1, "{hash:016x} slot{r}: every instruction uses DIM0");
                key_learned_spec(hash, &insts, &plan, &mut before);
                key_learned_spec(hash, &insts, &plan, &mut after);
                assert_eq!(before.to_words(), after.to_words(), "same program{hash:016x}, gpu_loads{gpu_loads}");
                assert!(matches!(after.resources[r], ResSpec::Image { dim: ImageDim::D2, .. }));
                eprintln!("captured table key: {hash:016x} slot{r} gpu_loads{gpu_loads}, D1/D2 variants identical");
            }
        }
    }

    #[test]
    fn a_table_sampled_as_cubes_alone_binds_cubes_alone() {
        let texture = |ty: u32| Tsharp::decode(&[0x2214_c000, 0x0380_0000, 0, (ty << 28) | 0x0090_0fac, 0, 0x0070_0000, 0, 0]);
        let (one, flat, cube) = (texture(8), texture(9), texture(11));
        assert!(cubes_alone(8) && ![0, 1, 2, 9, 10, 40].iter().any(|&m| cubes_alone(m)), "one other instruction keeps the old rule");
        let run = |keyed, read: &[Option<Tsharp>], stop| {
            let facts = ImageFacts { keyed, sampled: true, dim: ImageDim::Cube, mixed: false };
            let (e, first) = table_picks_of(read.to_vec(), 3, facts, stop);
            (e.iter().map(Option::is_some).collect::<Vec<_>>(), first.map(|f| f.0))
        };
        let key = Some(ImageDim::Cube);
        // Without a cube: the first texture led and named the version; keyed, all are none.
        assert_eq!(run(None, &[Some(one), None], false), (vec![true, false], Some(ImageDim::D1)));
        assert_eq!(run(None, &[Some(flat), None], false), (vec![true, false], Some(ImageDim::D2)));
        assert_eq!(run(key, &[Some(one), Some(flat), None], false), (vec![false; 3], None));
        // With one: the same as before, in both ways of ending.
        for stop in [false, true] {
            for read in [vec![Some(flat), Some(cube), None], vec![Some(cube), Some(one), Some(cube)], vec![Some(cube); 3]] {
                assert_eq!(run(key, &read, stop), run(None, &read, stop), "{stop}");
            }
        }
        assert_eq!((keyed_table_view(ImageDim::Cube, ImageDim::CubeArray), keyed_table_view(ImageDim::D2, ImageDim::D1)), (ImageDim::CubeArray, ImageDim::D2));
    }

    #[test]
    fn one_dim_tables_keep_both_one_and_two_dimensional_entries() {
        let texture = |ty: u32| Tsharp::decode(&[0x2214_c000, 0x0380_0000, 0, (ty << 28) | 0x0090_0fac, 0, 0x0070_0000, 0, 0]);
        let (one, flat, cube, array) = (texture(8), texture(9), texture(11), texture(12));
        assert_eq!((one.dim(), flat.dim(), cube.dim()), (Some(ImageDim::D1), Some(ImageDim::D2), Some(ImageDim::Cube)));
        let facts = ImageFacts { keyed: Some(ImageDim::D2), sampled: false, dim: ImageDim::D1, mixed: false };
        let (entries, first) = table_picks_of(vec![Some(flat), Some(one), Some(cube), None, Some(array)], 0, facts, false);
        assert_eq!(entries.iter().map(|t| t.map(|t| t.base)).collect::<Vec<_>>(), [Some(flat.base), Some(one.base), None, None, None]);
        assert_eq!(first.map(|f| f.0), Some(ImageDim::D2));
        let (entries, first) = table_picks_of(vec![Some(flat), Some(cube)], 0, facts, false);
        assert_eq!(entries.iter().map(|t| t.map(|t| t.base)).collect::<Vec<_>>(), [Some(flat.base), None]);
        assert_eq!(first.map(|f| f.0), Some(ImageDim::D2));
    }
}

#[cfg(all(test, gpu_vulkan))]
pub(crate) fn one_dim_table_test_entries(read: Vec<Option<Tsharp>>) -> Vec<Option<Tsharp>> {
    table_picks_of(read, 0, ImageFacts { keyed: Some(ImageDim::D2), sampled: false, dim: ImageDim::D1, mixed: false }, false).0
}

#[test]
fn the_use_of_loaded_and_stored_words_names_an_images_class() {
    let name = |n: &str| (computes_in(n, false), computes_in(n, true));
    assert_eq!(name("v_cvt_f32_u32"), (Some(true), Some(false)));
    assert_eq!(name("v_cvt_u32_f32"), (Some(false), Some(true)));
    assert_eq!(name("v_cvt_f32_ubyte1"), (Some(true), Some(false)));
    assert_eq!((name("v_lshrrev_b32").0, name("v_and_or_b32").0, name("v_mad_f32").0, name("v_mul_u32_u24").0), (Some(true), Some(true), Some(false), Some(true)));
    assert!(passes_on("v_mov_b32") && passes_on("v_cndmask_b32") && !passes_on("v_and_b32"));
    // v_mov_b32 v2, v1; then v2 read by an integer addition or a float one: a move is no vote.
    let mov = 0x7e00_0200u32 | 2 << 17 | 0x101;
    let (int, float) = (0x25 << 25 | 3 << 17 | 2 << 9 | 0x102u32, 0x03 << 25 | 3 << 17 | 2 << 9 | 0x102u32);
    let votes = |words: &[u32]| {
        let insts = rdna::decode_program(&[words, &[0xbf81_0000]].concat()).unwrap();
        (loaded_votes(&insts, 0, 1..2), stored_votes(&insts, words.len(), 3..4))
    };
    // (The first is the load's place.)
    assert_eq!(votes(&[0xbf80_0000, mov, int]), ((1, 0), (1, 0)));
    assert_eq!(votes(&[0xbf80_0000, mov, float]), ((0, 1), (0, 1)));
    // Overwritten before it is read: no vote.
    let over = 0x7e00_0200u32 | 1 << 17 | 0x80;
    assert_eq!(votes(&[0xbf80_0000, over, 0x25 << 25 | 3 << 17 | 1 << 9 | 0x101]).0, (0, 0));
}

#[test]
fn a_guess_is_built_for_cubes_as_the_title_binds_them() {
    let image = |dim, depth| ResSpec::Image { dim, class: NumClass::Float, depth, order: 0 };
    let guess = compute_spec(0, 1, 0, [8, 8, 1], false, vec![image(ImageDim::Cube, true), image(ImageDim::D2, false)], false);
    let dims = |n| guess_views_as(guess.clone(), n).iter().map(|s| match s.resources[0] { ResSpec::Image { dim, depth, .. } => (dim, depth), _ => unreachable!() }).collect::<Vec<_>>();
    use ImageDim::*;
    assert_eq!(dims([0, 0]), [(Cube, false), (CubeArray, false), (Cube, true), (CubeArray, true)]);
    assert_eq!(dims([5, 1]), [(Cube, false), (Cube, true)]);
    assert_eq!(dims([1, 5]), [(CubeArray, false), (CubeArray, true)]);
    let flat = compute_spec(0, 1, 0, [8, 8, 1], false, vec![image(ImageDim::D2, false)], false);
    for n in [[0, 0], [1, 5], [5, 1]] {
        assert_eq!(guess_views_as(flat.clone(), n), [flat.clone()], "nothing to choose: one build");
    }
}

#[test]
fn a_program_sized_in_threads_gets_both_builds() {
    let whole = Spec { batched: true, sg_waves: true, ..Spec::compute([8, 8, 1]) };
    assert_eq!(with_partial(vec![whole.clone()], 0x8041), [whole.clone()]);
    let both = with_partial(vec![whole.clone()], 0x8061);
    assert!(both.len() == 2 && both[0] == whole && both[1].partial && !both[1].batched && !both[1].sg_waves);
    assert_eq!(with_partial(both.clone(), 0x8061), both, "each once");
}

#[test]
fn a_load_gives_as_many_registers_as_its_name_says() {
    let of = |n| loaded_words(n);
    assert_eq!([of("buffer_load_dword"), of("buffer_load_dwordx2"), of("buffer_load_dwordx3"), of("global_load_dwordx4")], [1, 2, 3, 4]);
    assert_eq!([of("buffer_load_format_x"), of("tbuffer_load_format_xyzw"), of("buffer_load_format_d16_xyz"), of("buffer_load_ubyte")], [1, 4, 2, 1]);
    assert_eq!([of("ds_read_b32"), of("ds_read2_b32"), of("ds_read_b64"), of("ds_read2_b64")], [1, 2, 2, 4]);
}

#[test]
fn a_test_for_cleared_words_says_nothing_of_their_class() {
    // v_cmp_ne_u32 vcc, src0, v1 (VOPC): src0 -1, 0, 7.
    let insts = |src0: u32| rdna::decode_program(&[0x7c00_0000 | 0xc5 << 17 | 1 << 9 | src0, 0xbf81_0000]).unwrap();
    let asks = |v: &[rdna::Inst]| asks_if_cleared(&v[0], v[0].name().unwrap());
    assert!(asks(&insts(193)), "{:?}", insts(193)[0].name());
    assert!(asks(&insts(128)));
    assert!(!asks(&insts(135)));
    // The same in SDWA form: S0 makes 193 the constant, without it it is a register.
    let sdwa = |w: u32| rdna::decode_program(&[0x7c00_0000 | 0xc5 << 17 | 1 << 9 | 249, w, 0xbf81_0000]).unwrap();
    assert!(asks(&sdwa(193 | 1 << 23)) && !asks(&sdwa(193)));
    assert_eq!((vgpr_sources(&sdwa(193 | 1 << 23)[0])[0], vgpr_sources(&sdwa(193)[0])[0]), (None, Some(193)));
}

#[test]
fn an_empty_slot_built_as_float_before_stays_float() {
    use NumClass::*;
    assert_eq!((class_as_built(Uint, 0), class_as_built(Uint, 1), class_as_built(Uint, 2), class_as_built(Uint, 3)), (Uint, Float, Uint, Uint));
    assert_eq!(class_as_built(Float, 2), Float);
    let code = 0x1234_5678_9abc_def0u64;
    for m in [GpuLoads::Cpu, GpuLoads::Data, GpuLoads::Vsharps] {
        assert!(plan_key_codes(code ^ 13 << 48 ^ salt_of(m)).any(|c| c == (code, 13)));
    }
}

#[test]
fn a_guess_takes_the_learned_lists_its_tables_need() {
    // A program without tables: nothing learned, whatever the switch says.
    let insts = rdna::decode_program(&[0xbf81_0000]).unwrap();
    assert_eq!(guess_learn(&rdna::analysis::analyze(&insts, 0, 0)), translate::Learn::No);
}

#[test]
fn a_header_without_a_dispatch_modifier_leaves_the_wave_size_open() {
    assert_eq!((object_wave64(0), object_wave64(0x8001), object_wave64(0x0001)), (None, Some(false), Some(true)));
}

/// The lists of image tables come back to the thread that gives them back (`pool`, `tune prep_pool`
/// 2), emptied, and a long one is not kept.
#[test]
fn a_tables_lists_are_used_again() {
    std::thread::spawn(|| {
        let p = pool::picks_of(&[3, 5, 8]);
        let (at, mut e) = (p.as_ptr(), pool::entries(40));
        e.resize(40, None);
        let entries = e.as_ptr();
        pool::put_table_lists(vec![(1, p)], vec![(2, Vec::with_capacity(4096), 7)]);
        pool::put_resolved(vec![Resolved::Sampler([0; 4]), Resolved::ImageTable(e)]);
        let (p, e) = (pool::picks_of(&[9, 9]), pool::entries(40));
        assert_eq!((p.as_ptr(), &p[..], e.as_ptr(), e.len()), (at, &[9, 9][..], entries, 0));
        assert!(pool::picks(0).capacity() < 4096);
    })
    .join()
    .unwrap();
}

/// Race of the image tables' lists alone (`tune prep_pool` 2 against 1): 8 threads prepare stages of
/// 4 tables (12, 30, 64 and 5 T#s, the offsets of each as a copied list) and drop them 24 stages
/// later, as a recorder whose commands are bound does. Both must answer the same.
#[cfg(all(test, target_os = "linux"))]
#[test]
#[ignore = "a race; run alone"]
fn race_table_lists() {
    use rdna::analysis::{Prov, Resource};
    crate::hle::kernel::time::init();
    crate::mem::reserve_guest_range().unwrap();
    const ALL: u64 = 1 << 12;
    let base = crate::mem::GUEST_BASE + 0x1000_0000;
    let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ;
    crate::mem::MEM.lock().map(base, ALL * 32, crate::mem::VmaKind::Internal, prot, 0, 0, "textures").unwrap();
    for i in 0..ALL {
        let at = ::platform::guestspace::host(base + i * 32) as *mut [u32; 8];
        unsafe { at.write_volatile([0x1_0000 + i as u32, 56 << 20, 0, 9 << 28 | 0xFAC, 0, 0, 0, 0]) };
    }
    let res = Resource { kind: ResKind::ImageTable, dwords: vec![Prov::Const(0); 4], written: false, read: true, formatted: false, atomic: false, table: None,
        extent: None, layout: Default::default(), dim: 1, runtime: false, open: false, picked: false };
    let facts = ImageFacts { keyed: Some(ImageDim::D2), sampled: true, dim: ImageDim::D2, mixed: false };
    let lists: Vec<Vec<u32>> = (0..256u32).map(|k| (0..[12, 30, 64, 5][k as usize % 4]).map(|j| (k * 37 + j * 5) % ALL as u32 * 32).collect()).collect();
    // (`read`: whole tables are read and decoded; else their lists are filled from ready ones, which
    // leaves only what the lists themselves cost.)
    let ready: Vec<Vec<Option<Tsharp>>> = lists
        .iter()
        .map(|p| table_entries(&mut Reader::new(0), &res, 0, base, 32, p.len() as u64, false, true, Some(p), facts, 0, Stage::Fragment).unwrap().0)
        .collect();
    let race = |kept: u64, read: bool, threads: usize| -> (f64, u64) {
        super::tune::set("prep_pool", kept);
        let all = parking_lot::Mutex::new((0.0, 0u64));
        std::thread::scope(|s| {
            for _ in 0..threads {
                let (all, res, lists, ready) = (&all, &res, &lists, &ready);
                s.spawn(move || {
                    const STAGES: usize = 3000;
                    let (mut held, mut sum) = (std::collections::VecDeque::new(), 0u64);
                    let mut t = std::time::Instant::now();
                    for r in 0..STAGES + 200 {
                        // (The first stages fill the store.)
                        if r == 200 {
                            t = std::time::Instant::now();
                        }
                        let (mut resources, mut picked) = (pool::resolved(4), pool::picked(8));
                        for k in 0..4 {
                            let at = (r * 4 + k) % lists.len();
                            let p = pool::picks_of(&lists[at]);
                            let e = if read {
                                table_entries(&mut Reader::new(0), res, 0, base, 32, p.len() as u64, false, true, Some(&p), facts, 0, Stage::Fragment).unwrap().0
                            } else {
                                let mut e = pool::entries(p.len());
                                e.extend_from_slice(&ready[at]);
                                e
                            };
                            sum = sum.wrapping_mul(31).wrapping_add(e[e.len() - 1].map_or(0, |t| t.raw[0] as u64) + p[p.len() - 1] as u64);
                            resources.push(Resolved::ImageTable(e));
                            picked.push((k, p));
                        }
                        pool::put_table_lists(picked, Vec::new());
                        held.push_back(resources);
                        if held.len() > 24 {
                            pool::put_resolved(held.pop_front().unwrap());
                        }
                    }
                    let ns = t.elapsed().as_nanos() as f64 / STAGES as f64;
                    let mut a = all.lock();
                    *a = (a.0 + ns / threads as f64, a.1.wrapping_add(sum));
                });
            }
        });
        all.into_inner()
    };
    const PAIRS: usize = 60;
    let mut lot = 0x9E37_79B9_7F4A_7C15u64;
    for (read, threads) in [(false, 1), (false, 8), (true, 1), (true, 8)] {
        let (mut won, mut times) = (0, [Vec::new(), Vec::new()]);
        for p in 0..PAIRS + 4 {
            lot ^= lot << 13;
            lot ^= lot >> 7;
            lot ^= lot << 17;
            let mut r = [(0.0, 0); 2];
            for kept in if lot >> 40 & 1 == 0 { [0, 1] } else { [1, 0] } {
                r[kept] = race(1 + kept as u64, read, threads);
            }
            assert_eq!(r[0].1, r[1].1, "the same textures");
            // (The first pairs warm up.)
            if p >= 4 {
                won += (r[1].0 < r[0].0) as u32;
                (0..2).for_each(|k| times[k].push(r[k].0));
            }
        }
        times.iter_mut().for_each(|t| t.sort_by(f64::total_cmp));
        let of = |k: usize| format!("{:.0} (half of them {:.0} to {:.0})", times[k][PAIRS / 2], times[k][PAIRS / 4], times[k][PAIRS * 3 / 4]);
        println!("RACE {}, {threads} threads, ns a stage of 4 tables: asked for anew {} | kept {} | {won} of {PAIRS}", if read { "whole tables" } else { "the lists alone" }, of(0), of(1));
    }
    super::tune::set("prep_pool", 2);
}

/// Race of `tune table_ahead` alone: 8 threads make tables of 12 T#s picked from textures of three
/// sizes in all, from ones the processor's caches hold to ones they do not; off and on in turns.
/// Both must answer the same.
#[cfg(all(test, target_os = "linux"))]
#[test]
#[ignore = "a race; run alone"]
fn race_table_ahead() {
    use rdna::analysis::{Prov, Resource};
    crate::hle::kernel::time::init();
    crate::mem::reserve_guest_range().unwrap();
    const MOST: u64 = 1 << 23;
    let base = crate::mem::GUEST_BASE + 0x1000_0000;
    let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ;
    crate::mem::MEM.lock().map(base, MOST * 32, crate::mem::VmaKind::Internal, prot, 0, 0, "textures").unwrap();
    for i in 0..MOST {
        let at = ::platform::guestspace::host(base + i * 32) as *mut [u32; 8];
        unsafe { at.write_volatile([0x1_0000 + i as u32, 56 << 20, 0, 9 << 28 | 0xFAC, 0, 0, 0, 0]) };
    }
    let res = Resource { kind: ResKind::ImageTable, dwords: vec![Prov::Const(0); 4], written: false, read: true, formatted: false, atomic: false, table: None,
        extent: None, layout: Default::default(), dim: 1, runtime: false, open: false, picked: false };
    let facts = ImageFacts { keyed: Some(ImageDim::D2), sampled: true, dim: ImageDim::D2, mixed: false };
    let race = |on: bool, count: u64| -> f64 {
        super::tune::set("table_ahead", on as u64);
        let sum = parking_lot::Mutex::new(0.0);
        std::thread::scope(|s| {
            for n in 0..8u64 {
                let (sum, res) = (&sum, &res);
                s.spawn(move || {
                    const ROUNDS: u64 = 30_000;
                    let (mut x, mut ns) = (n * 0x1234_5678_9ABC + 0xF00D + count, 0u64);
                    let mut rd = Reader::new(0);
                    for r in 0..ROUNDS {
                        if r % 8 == 0 {
                            rd = Reader::new(0);
                        }
                        let list: [u32; 12] = std::array::from_fn(|_| {
                            x ^= x << 13;
                            x ^= x >> 7;
                            x ^= x << 17;
                            ((x >> 20) % count * 32) as u32
                        });
                        let t = std::time::Instant::now();
                        let (e, ..) = table_entries(&mut rd, res, 0, base, 32, 12, false, true, Some(&list), facts, 0, Stage::Fragment).unwrap();
                        ns += t.elapsed().as_nanos() as u64;
                        assert!(e.iter().zip(&list).all(|(e, l)| e.is_some_and(|t| t.raw[0] == 0x1_0000 + l / 32)), "the same textures");
                    }
                    *sum.lock() += ns as f64 / ROUNDS as f64 / 8.0;
                });
            }
        });
        sum.into_inner()
    };
    println!("textures in all | off, ns a table of 12 | on | pairs won");
    for count in [1u64 << 12, 1 << 17, 1 << 20, MOST] {
        race(true, count);
        let (mut v, mut won) = ([0.0; 2], 0);
        for p in 0..6 {
            let mut r = [0.0; 2];
            for on in if p % 2 == 0 { [0, 1] } else { [1, 0] } {
                r[on] = race(on == 1, count);
                v[on] += r[on] / 6.0;
            }
            won += (r[1] < r[0]) as u32;
        }
        println!("{} KiB | {:.0} | {:.0} | {won} of 6", count * 32 / 1024, v[0], v[1]);
    }
    super::tune::set("table_ahead", 1);
}

/// Asking ahead changes no answer (`tune table_ahead`): the same entries and the same reads, also
/// of a table that names memory nothing is mapped at, which is asked for without a fault.
#[cfg(all(test, target_os = "linux"))]
#[test]
fn a_table_asked_for_ahead_answers_the_same() {
    use rdna::analysis::{Prov, Resource};
    crate::hle::kernel::time::init();
    crate::mem::reserve_guest_range().unwrap();
    let base = crate::mem::GUEST_BASE + 0x3000_0000;
    let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ;
    crate::mem::MEM.lock().map(base, crate::mem::PAGE, crate::mem::VmaKind::Internal, prot, 0, 0, "textures").unwrap();
    for i in 0..64 {
        let at = ::platform::guestspace::host(base + i * 32) as *mut [u32; 8];
        unsafe { at.write_volatile([0x1_0000 + i as u32, 56 << 20, 0, 9 << 28 | 0xFAC, 0, 0, 0, 0]) };
    }
    let res = Resource { kind: ResKind::ImageTable, dwords: vec![Prov::Const(0); 4], written: false, read: true, formatted: false, atomic: false, table: None,
        extent: None, layout: Default::default(), dim: 1, runtime: false, open: false, picked: false };
    let facts = ImageFacts { keyed: Some(ImageDim::D2), sampled: true, dim: ImageDim::D2, mixed: false };
    // (The last lies 512 MiB on, where nothing is.)
    let offsets = [40 * 32, 3 * 32, 17 * 32, 0x2000_0000u32];
    let answer = |on: u64| {
        super::tune::set("table_ahead", on);
        let mut rd = Reader::new(0);
        let (e, ..) = table_entries(&mut rd, &res, 0, base, 32, 4, false, true, Some(&offsets), facts, 0, Stage::Fragment).unwrap();
        (e.iter().map(|t| t.as_ref().map(|t| t.raw)).collect::<Vec<_>>(), rd.reads.clone(), rd.words.clone(), rd.unread.clone())
    };
    let (off, on) = (answer(0), answer(1));
    assert_eq!(off, on);
    assert_eq!(on.0.iter().map(|t| t.map(|t| t[0])).collect::<Vec<_>>(), [Some(0x1_0028), Some(0x1_0003), Some(0x1_0011), None]);
}

#[cfg(test)]
pub(super) fn profile_pick_shapes() -> [usize; 4] {
    let mut out = [0; 4];
    for shard in &GROUP_PICKS {
        let g = shard.lock();
        for entry in g.map.values() {
            let reads = &entry.read.reads;
            out[0] += 1;
            out[1] += (!reads.is_empty() && reads.iter().all(|r| r.1 == 4)) as usize;
            out[2] += reads.len();
            out[3] += reads.iter().filter(|r| r.1 == 4).count();
        }
    }
    out
}
/// The programs that wait for data: each thread's copy follows the shared set.
#[cfg(test)]
mod data_waiters {
    use super::*;

    fn add(code: u64) {
        DATA_WAITERS.write().insert(code, 0);
        DATA_WAITERS_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    #[test]
    fn a_threads_copy_follows_the_set() {
        let (a, b) = (0x5eed_0001_dead_beef, 0x5eed_0002_dead_beef);
        assert!(!waits_for_data(a) && !waits_for_data(b));
        add(a);
        assert!(waits_for_data(a) && !waits_for_data(b));
        // Another thread adds one; this one, which has a copy already, sees it too.
        std::thread::spawn(move || {
            assert!(waits_for_data(a));
            add(b);
        }).join().unwrap();
        assert!(waits_for_data(a) && waits_for_data(b));
        DATA_WAITERS.write().retain(|&k, _| k != a && k != b);
        DATA_WAITERS_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        assert!(!waits_for_data(a) && !waits_for_data(b));
    }

    #[test]
    #[ignore]
    fn race_of_waiter_questions() {
        let codes: Vec<u64> = (1..=400u64).map(|k| k.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
        codes.iter().step_by(4).for_each(|&c| add(c));
        let tree = |c: u64| DATA_WAITERS.read().contains_key(&c);
        for threads in [1usize, 8] {
            let (mut won, mut was, mut is, mut lot) = (0, vec![], vec![], 0x2545_f491_4f6c_dd1du64);
            for _ in 0..60 {
                lot ^= lot << 13; lot ^= lot >> 7; lot ^= lot << 17;
                let begin = (lot >> 40) as usize & 1;
                let mut t = [0.0; 2];
                for w in [begin, 1 - begin] {
                    let ns: f64 = std::thread::scope(|s| {
                        let all: Vec<_> = (0..threads).map(|_| s.spawn(|| {
                            waits_for_data(codes[0]);
                            let at = std::time::Instant::now();
                            let mut yes = 0u32;
                            for _ in 0..250 { for &c in &codes { yes += std::hint::black_box(if w == 1 { waits_for_data(c) } else { tree(c) }) as u32; } }
                            assert_eq!(yes, 250 * 100);
                            at.elapsed().as_nanos() as f64 / 100_000.0
                        })).collect();
                        all.into_iter().map(|h| h.join().unwrap()).sum::<f64>() / threads as f64
                    });
                    t[w] = ns;
                }
                won += (t[1] < t[0]) as u32;
                was.push(t[0]);
                is.push(t[1]);
            }
            let mid = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
            println!("RACE waiters, {threads} threads: lock and tree {:.1} ns, own copy {:.1} ns a question, faster in {won} of 60", mid(&mut was), mid(&mut is));
        }
    }
}
