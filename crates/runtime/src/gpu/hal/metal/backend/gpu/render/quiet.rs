//! Vertex pipelines without the emulator's own memory writes.
//!
//! A program that reads guest memory through the page table reports the pages it missed
//! (`rdna::translate::mem::paging`): a few stores and an atomic, behind a branch hardly ever taken.
//! On Apple GPUs a vertex function that may write memory runs far slower whatever it writes: NBA
//! 2K27's arena view (35 M vertices a frame) took 133 ms of GPU time a frame with eighteen reports
//! in its two heavy programs, 127 with one, 90 with none (M4 Max, 2026-12-28).
//!
//! So a pipeline whose vertex program writes nothing of the title's, once it has drawn many
//! vertices, gets a second state made from the same program without those writes, on a thread of its
//! own. Its draws use that one, but for those that may well miss a page (geometry this pipeline has
//! not drawn before, and every draw for some frames after pages came in) and one in
//! `tune metal_quiet`, in turn: what is missed all the same is reported some frames later.
//!
//! A pipeline with a mesh stage because its pixel stage reads all three vertices' values
//! (`rdna::translate::mesh`) gets a vertex pipeline for its second state where the pixel stage only
//! interpolates what it makes of them (`rdna::translate::corners`), for triangle lists: 111 to 84 ms
//! in the same view with both. Any other keeps the mesh stage, without its reports.

use super::*;
use crate::gpu::{capture, pagetable, tune};
use objc2_foundation::NSCopying;
use std::sync::atomic::{AtomicBool, AtomicU32};

/// Vertices a pipeline draws before it is worth a second state.
fn worth() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_METAL_QUIET_WORTH").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 20))
}
/// Draws of new geometry that report.
const NEW_DRAWS: u64 = 8;
/// Frames in which every draw reports after pages came in.
const AFTER_PAGES: u64 = 8;
/// Places for geometry seen (a crowd's program draws some 430 lists a frame).
const SEEN: usize = 4096;

pub(super) struct Quiet {
    /// The vertex (or mesh) stage without its reports, made when it is wanted.
    stages: Stages,
    name: String,
    desc: Desc,
    /// Of what else makes the pipeline (its key in the store).
    rest: u64,
    vertices: AtomicU64,
    asked: AtomicBool,
    made: OnceLock<Arc<Gfx>>,
    turns: Turns,
}
unsafe impl Send for Quiet {}
unsafe impl Sync for Quiet {}

/// Gives the vertex (or mesh) stage, and the pixel stage where it is another one. Of a pipeline with
/// a mesh stage: as a vertex pipeline (true), or still with the mesh stage.
pub(super) type Stages = Box<dyn Fn(bool) -> Result<(shader::Msl, Option<shader::Msl>), String> + Send + Sync>;

/// What the pipeline is made from, but for its vertex (or mesh) function. (A mesh pipeline's as a
/// vertex pipeline too, without the pixel function.)
pub(super) enum Desc {
    Vertex(Retained<MTLRenderPipelineDescriptor>),
    Mesh(Retained<MTLMeshRenderPipelineDescriptor>, Retained<MTLRenderPipelineDescriptor>),
}

impl Quiet {
    /// For a pipeline whose vertex program `words` writes nothing of the title's. None: it writes
    /// nothing at all, or something that can't be taken out.
    pub fn new(words: &[u32], name: &str, desc: &Retained<MTLRenderPipelineDescriptor>, rest: u64) -> Option<Quiet> {
        let words = shader::without_address_writes(words)?;
        Some(Self::of(Box::new(move |_| Ok((msl(&words)?, None))), name, Desc::Vertex(desc.copy()), rest))
    }

    pub fn of(stages: Stages, name: &str, desc: Desc, rest: u64) -> Quiet {
        Quiet {
            stages,
            name: format!("{} (no reports)", name),
            desc,
            rest,
            vertices: AtomicU64::new(0),
            asked: AtomicBool::new(false),
            made: OnceLock::new(),
            turns: Turns::default(),
        }
    }

    fn make(&self, g: &Gfx) -> Result<Arc<Gfx>, String> {
        let store = super::super::super::super::store::global();
        let hash = super::super::super::super::store::hash_bytes;
        if let Desc::Mesh(_, d) = &self.desc {
            match self.without_mesh(g, d) {
                Ok(g) => return Ok(g),
                Err(e) => {
                    MESHES[0].fetch_add(1, Ordering::Relaxed);
                    crate::debug!("metal: {} keeps its mesh stage: {e}", self.name);
                }
            }
        }
        let m = (self.stages)(false)?.0;
        let f = function(&*lib(&m.source, &m.entry, &self.name)?, &m.entry)?;
        let key = hash(&[m.source.as_bytes(), m.entry.as_bytes(), &self.rest.to_le_bytes()]);
        let state = match &self.desc {
            Desc::Vertex(d) => {
                d.setVertexFunction(Some(&f));
                store.render_pipeline(key, d)?
            }
            Desc::Mesh(d, _) => {
                unsafe { d.setMeshFunction(Some(&f)) };
                store.mesh_pipeline(key, d)?
            }
        };
        MADE.fetch_add(1, Ordering::Relaxed);
        Ok(Arc::new(Gfx { state, vlayout: m.layout, vpush: m.push_constants, flayout: g.flayout.clone(), quiet: None, notes: None, ..*g }))
    }

    /// A vertex stage in the mesh stage's place, where the pixel stage allows
    /// (`rdna::translate::corners`; `DS_METAL_CORNERS=0`: never).
    fn without_mesh(&self, g: &Gfx, d: &MTLRenderPipelineDescriptor) -> Result<Arc<Gfx>, String> {
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("DS_METAL_CORNERS").as_deref() != Ok("0")) {
            return Err("DS_METAL_CORNERS=0".into());
        }
        let store = super::super::super::super::store::global();
        let (m, p) = (self.stages)(true)?;
        let p = p.ok_or("no pixel stage")?;
        let vf = function(&*lib(&m.source, &m.entry, &self.name)?, &m.entry)?;
        let ff = function(&*lib(&p.source, &p.entry, &self.name)?, &p.entry)?;
        d.setVertexFunction(Some(&vf));
        d.setFragmentFunction(Some(&ff));
        let key = super::super::super::super::store::hash_bytes(&[m.source.as_bytes(), m.entry.as_bytes(), p.source.as_bytes(), p.entry.as_bytes(), &self.rest.to_le_bytes()]);
        let state = store.render_pipeline(key, d)?;
        MADE.fetch_add(1, Ordering::Relaxed);
        MESHES[1].fetch_add(1, Ordering::Relaxed);
        let vimages = m.layout.slots.iter().any(|s| s.image.is_some());
        Ok(Arc::new(Gfx { state, route: Route::Vertex, vlayout: m.layout, vpush: m.push_constants, flayout: p.layout, fpush: p.push_constants, vimages, quiet: None, notes: None, ..*g }))
    }
}

/// Which of a pipeline's draws report.
pub(super) struct Turns {
    turn: AtomicU32,
    /// Geometry drawn, by its hash: the hash, and in the low bits its draws that still report.
    seen: Box<[AtomicU64]>,
}

impl Default for Turns {
    fn default() -> Turns {
        Turns { turn: AtomicU32::new(0), seen: (0..SEEN).map(|_| AtomicU64::new(0)).collect() }
    }
}

impl Turns {
    /// Why this draw reports: its geometry is new (1), pages just came in (2), its turn, one draw in
    /// `every` (3). None: it doesn't.
    pub(super) fn why(&self, geometry: u64, every: u64) -> Option<usize> {
        let geometry = (geometry + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // (By the frame too: a frame of a multiple of `every` draws would have the same ones report.)
        let turn = self.turn.fetch_add(1, Ordering::Relaxed) as u64 + capture::flips();
        match (self.known(geometry), pages_came(), turn % every) {
            (false, _, _) => Some(1),
            (_, true, _) => Some(2),
            (_, _, 0) => Some(3),
            _ => None,
        }
    }

    /// Whether this draw's geometry was drawn often enough before by this pipeline.
    fn known(&self, geometry: u64) -> bool {
        let tag = geometry & !0xFF | 0x80;
        let at = &self.seen[(geometry >> 40) as usize % SEEN];
        let v = at.load(Ordering::Relaxed);
        let left = if v & !0x7F == tag { v & 0x7F } else { NEW_DRAWS };
        if left > 0 {
            at.store(tag | (left - 1), Ordering::Relaxed);
        }
        left == 0
    }
}

/// Second states made; draws of pipelines that have one, and those of them that reported: new
/// geometry, pages just in, their turn.
static MADE: AtomicU64 = AtomicU64::new(0);
static DRAWS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Pipelines with a mesh stage among them: those that keep it, those that need none.
static MESHES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Draws of pipelines without a second state: whose vertex program writes nothing, writes and can't
/// have one, and has none yet.
static LEFT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The frame times line's part, a frame ("" while there are none).
pub fn clause(flips: u64) -> String {
    let [all, new, pages, turn] = DRAWS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / flips.max(1) as f64);
    let [none, writing, waiting] = LEFT.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / flips.max(1) as f64);
    if all == 0.0 {
        return String::new();
    }
    format!("; {} vertex pipelines without page reports: {all:.0} draws a frame, reporting {new:.0} as new, {pages:.0} after pages came in, {turn:.0} in turn; others {none:.0} that write nothing, {writing:.0} that write, {waiting:.0} without a second state yet; of those with a mesh stage {} keep it, {} don't", MADE.load(Ordering::Relaxed), MESHES[0].load(Ordering::Relaxed), MESHES[1].load(Ordering::Relaxed))
}

/// Whether pages came in lately ([`AFTER_PAGES`]).
fn pages_came() -> bool {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static UNTIL: AtomicU64 = AtomicU64::new(0);
    let (n, now) = (pagetable::page_ins(), capture::flips());
    if LAST.load(Ordering::Relaxed) != n {
        LAST.store(n, Ordering::Relaxed);
        UNTIL.store(now + AFTER_PAGES, Ordering::Relaxed);
    }
    now < UNTIL.load(Ordering::Relaxed)
}

/// The pipeline to draw `vertices` with in place of `g`, if not `g` itself. `geometry`: what tells
/// this draw's mesh from another's: how many indices it has. (Not where they are: they may be a copy
/// made for the frame. Nor its instances, which come and go with the view.)
pub(super) fn pick(g: &Arc<Gfx>, vertices: u64, geometry: u64) -> Option<Arc<Gfx>> {
    // (Tests say which state they draw with: one that compares the two must not get the second as
    // its reference.)
    #[cfg(test)]
    if !ALWAYS.get() {
        return None;
    } else {
        let q = g.quiet.as_ref().expect("a pipeline with a second state");
        PICKED.set(PICKED.get() + 1);
        return Some(q.made.get_or_init(|| q.make(g).unwrap()).clone());
    }
    let Some(q) = g.quiet.as_ref() else {
        LEFT[if g.tells { 1 } else { 0 }].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let every = tune::metal_quiet();
    if every == 0 {
        return None;
    }
    let Some(made) = q.made.get() else {
        if q.vertices.fetch_add(vertices, Ordering::Relaxed) + vertices > worth() && !q.asked.swap(true, Ordering::Relaxed) {
            ask(g.clone());
        }
        LEFT[2].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    DRAWS[0].fetch_add(1, Ordering::Relaxed);
    let Some(why) = q.turns.why(geometry, every) else { return Some(made.clone()) };
    DRAWS[why].fetch_add(1, Ordering::Relaxed);
    None
}

/// Lowers the calling thread to utility QoS: nothing waits for these states, and they must not take a
/// performance core from the threads that make the frame. The shader compiler (a process of its own)
/// works at the class of the thread that asks.
fn utility() {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos: u32, relative: i32) -> i32;
    }
    const QOS_CLASS_UTILITY: u32 = 0x11;
    let r = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) };
    if r != 0 {
        once!("metal: the thread for the states without page reports keeps its priority ({r})");
    }
}

/// Has the second state of `g` made.
fn ask(g: Arc<Gfx>) {
    later(Box::new(move || {
        let q = g.quiet.as_ref().unwrap();
        let _permit = crate::gpu::compile::driver_permit();
        match q.make(&g) {
            Ok(made) => drop(q.made.set(made)),
            Err(e) => once!("metal: no state without page reports for {}: {e}", q.name),
        }
    }));
}

/// Something to make on the thread for what nothing waits for.
pub(super) type Job = Box<dyn FnOnce() + Send>;

/// Has `job` done there, after those before it.
pub(super) fn later(job: Job) {
    static TO: OnceLock<Mutex<std::sync::mpsc::Sender<Job>>> = OnceLock::new();
    let to = TO.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let run = move || {
            utility();
            for job in rx {
                objc2::rc::autoreleasepool(|_| job());
            }
        };
        if let Err(e) = std::thread::Builder::new().name("metal-quiet".into()).stack_size(16 << 20).spawn(run) {
            once!("metal: no thread for the states without page reports: {e}");
        }
        Mutex::new(tx)
    });
    to.lock().unwrap().send(job).ok();
}

#[cfg(test)]
thread_local! {
    /// This thread's draws all use the second state, made at once; how many did.
    pub(super) static ALWAYS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static PICKED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    pub(super) static VERTEX: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
