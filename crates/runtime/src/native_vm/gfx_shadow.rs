//! G4a shadow draws (`DS_NATIVE_GFX=shadow`, with `DS_NATIVE_VM=1`). A fully admitted draw
//! (census verdicts: state, NGG and pixel programs) runs natively on the guest's own memory,
//! through the mirror's same-VA VM. Its colour targets are private linear buffers of the
//! targets' sizes, and depth and stencil are off. The translated path still draws the frame and
//! nothing reads the shadow targets, so this checks live execution only: no fault, end label
//! written, pixels written (dwords that differ from the 0xAB fill). Each (ES, PS) program pair
//! runs once.
//!
//! One draw at a time: submit, wait up to 2 s, check for faults. `DS_NATIVE_GFX_SHADOW_MAX`
//! (default 4) caps the draws per run. A timeout or fault stops shadow draws for the rest of the
//! run.

use super::*;
use crate::gpu::images;
use backend_amd::pm4::gfx::{attr_ring_descriptor, preamble_gfx11, ATTR_RING_BYTES, GFX12_RING_BYTES};
use backend_amd::pm4::reemit::{self, ColorTarget, Program, State};
use backend_amd::pm4::Ib;
use backend_amd::program::{aco, graphics};
use backend_amd::queue::{Engine, GpuBuf, Queue};
use parking_lot::Mutex;
use rdna::reenc::{DescriptorSnapshots, Descriptors, GraphicsLaunch, GraphicsStage, NativeGfx};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

mod gfx12_verify;
pub(crate) mod gfx12_piece;

/// One stage's inputs, as the census read them at the draw.
#[derive(Clone)]
pub struct StageIn {
    pub words: Arc<Vec<u32>>,
    pub launch: GraphicsLaunch,
    pub user: Vec<u32>,
    pub buffers: Vec<Option<[u32; 4]>>,
    pub samplers: Vec<Option<[u32; 4]>>,
    pub images: Vec<Option<[u32; 8]>>,
    /// Read-only guest buffers whose descriptor words are already fixed in
    /// captured user SGPRs or shader constants, and no other memory effects.
    pub color_only: bool,
    /// A pixel program whose images come from the host image table (read-only views leased
    /// with the draw's colour target).
    pub host_images: bool,
    /// Host table resources the program writes (storage views), by resource index.
    pub writable: Vec<bool>,
    /// Read-only global bases at constant offsets: (address, bytes read).
    pub globals: Vec<(u64, u64)>,
}

/// The draw: guest registers (nonzero ctx/SH/UCONFIG), stages, colour targets (index, INFO,
/// ATTRIB2) and the draw arguments.
pub struct DrawIn {
    pub regs: Vec<(u32, u32)>,
    pub es: StageIn,
    pub ps: StageIn,
    /// (index, CB_COLOR_INFO, ATTRIB2, guest base, CB_COLOR_VIEW).
    pub targets: Vec<(u32, u32, u32, u64, u32)>,
    /// A bound depth or stencil plane has a test or clear enabled: replacement refuses it.
    pub depth: bool,
    /// A depth target the native draw takes instead (base, width, height, guest SW_MODE):
    /// Z_32_FLOAT, no stencil, one layer and level, no clear.
    /// (base, width, height, depth swizzle, stencil plane (base, swizzle)).
    pub depth_target: Option<(u64, u32, u32, u32, Option<(u64, u32)>)>,
    pub count: u32,
    pub instances: u32,
    /// Index buffer address, size of one index (bytes), indices the buffer holds.
    pub index: Option<(u64, u32, u32)>,
    /// CB_COLORn_DCC_BASE of the single target when it has DCC_ENABLE (else 0).
    pub dcc_meta: u64,
    /// Set by the caller after its flush and the translated path's own target bookkeeping
    /// (`images::target`, `claim_meta`): no held work and no pending fast clear on the metadata.
    pub meta_idle: bool,
    /// Host table: (table slot = resource index, prepared sampled view), set by the caller before
    /// its flush for a `host_images` pixel program.
    pub samples: Vec<crate::gpu::images::PreparedNativeSample>,
    /// The table slot (resource index) of each of `samples`.
    pub sample_slots: Vec<usize>,
    /// Storage views of the writable table resources, prepared like `samples`.
    pub storage: Vec<crate::gpu::images::PreparedNativeStorage>,
    /// The table slot of each of `storage`.
    pub storage_slots: Vec<usize>,
    /// DB_RENDER_CONTROL clears of the whole native depth target: (DB_DEPTH_CLEAR bits,
    /// DB_STENCIL_CLEAR) to fill the planes with before the draw, which runs without them.
    pub depth_clear: Option<(Option<u32>, Option<u8>)>,
    /// Set by the caller when it submitted the translated batch without waiting: the
    /// handoff waits on this point (`images::export_draw_queued`).
    pub queued: Option<u64>,
    /// GFX12 (main): the exact colour target the typed verifier prepared.
    pub colour_target: Option<images::PreparedNativeColourTarget>,
}

/// A copy without the prepared sampled and storage views (preparations are not duplicable):
/// a cloned host-table draw fails the "views not prepared" check instead of replacing.
impl Clone for DrawIn {
    fn clone(&self) -> Self {
        DrawIn {
            regs: self.regs.clone(),
            es: self.es.clone(),
            ps: self.ps.clone(),
            targets: self.targets.clone(),
            depth: self.depth.clone(),
            depth_target: self.depth_target.clone(),
            count: self.count.clone(),
            instances: self.instances.clone(),
            index: self.index.clone(),
            dcc_meta: self.dcc_meta.clone(),
            meta_idle: self.meta_idle.clone(),
            samples: Vec::new(),
            sample_slots: Vec::new(),
            storage: Vec::new(),
            storage_slots: Vec::new(),
            depth_clear: self.depth_clear.clone(),
            queued: self.queued.clone(),
            colour_target: self.colour_target.clone(),
        }
    }
}

struct Shadow {
    q: Queue,
    gfx12: bool,
    code: GpuBuf,
    code_slots: graphics::CodeSlots,
    ring: GpuBuf,
    label: GpuBuf,
    /// Shadow targets by size in bytes.
    rts: Vec<GpuBuf>,
    /// The host image table (one draw at a time: each replacement waits for its completion).
    table: GpuBuf,
    done: u32,
    /// Composite pieces: code regions (draw region r: ES at r * PIECE_CODE, PS 64 KiB after),
    /// made on first use, and per region the queue point of the last piece that used it
    /// (the code and table regions are rewritten only once that point completed).
    piece_code: Option<GpuBuf>,
    piece_seq: [u64; PIECE_DRAWS as usize],
    piece_next: usize,
}

/// Program pairs (ES, PS code address) already shadowed: each pair runs once.
static SEEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
const SENTINEL: u8 = 0xAB;

static SHADOW: Mutex<Option<Shadow>> = Mutex::new(None);

/// One draw's host image table (at most 2048 32-byte slots), and how many draws one native
/// submission holds: draw k of a piece uses the table region at k * TABLE_BYTES.
const TABLE_BYTES: u64 = 64 << 10;
pub(crate) const PIECE_DRAWS: u64 = 16;
/// One piece draw's code region: ES, then PS at 64 KiB.
const PIECE_CODE: u64 = 0x20000;

/// A replacement refused by the caller before `replace` (logged per reason, first 4 then
/// powers of two); false, the translated draw runs.
/// Title coverage (replace mode): every non-predicated draw, and per draw that stays
/// translated one reason (hex values blanked). Logged every 300 flips as
/// `native gfx title: X of Y draws native`.
struct Tally {
    draws: u64,
    native: u64,
    /// Draws neither path executes (no attachment write, no memory write): not in `draws`.
    noop: u64,
    reasons: std::collections::HashMap<String, u64>,
    flip: u64,
}

static TALLY: Mutex<Option<Tally>> = Mutex::new(None);

fn blank_hex(why: &str) -> String {
    let mut out = String::with_capacity(why.len());
    let b = why.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'0' && i + 1 < b.len() && b[i + 1] == b'x' {
            out.push('X');
            i += 2;
            while i < b.len() && b[i].is_ascii_hexdigit() {
                i += 1;
            }
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out.chars().take(120).collect()
}

/// One non-predicated draw in replace mode; logs the coverage line every 300 flips.
/// The draw's colour and depth targets, as one key.
pub fn targets_key(d: &DrawIn) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (&d.targets, d.depth_target).hash(&mut h);
    h.finish()
}

/// (Measure for batching: runs of replaced draws with the same targets and the same sealed
/// point, i.e. no translated work recorded between them. Logged with the tally.)
static RUN: Mutex<((u64, Option<u64>), u64, [u64; 6])> = Mutex::new(((0, None), 0, [0; 6]));

pub fn note_run(ok: bool, key: (u64, Option<u64>)) {
    let mut g = RUN.lock();
    let bucket = |n: u64| match n { 0 => None, 1 => Some(0), 2 => Some(1), 3..=4 => Some(2), 5..=8 => Some(3), 9..=16 => Some(4), _ => Some(5) };
    if ok && g.1 > 0 && g.0 == key && key.1.is_some() {
        g.1 += 1;
        return;
    }
    if let Some(b) = bucket(g.1) {
        g.2[b] += g.1;
    }
    (g.0, g.1) = (key, ok as u64);
}

fn run_line() -> String {
    let h = RUN.lock().2;
    format!("replaced draws by run length: 1 {}, 2 {}, 3-4 {}, 5-8 {}, 9-16 {}, 17+ {}", h[0], h[1], h[2], h[3], h[4], h[5])
}

pub fn count_draw() {
    let flip = crate::gpu::capture::flips();
    let mut g = TALLY.lock();
    let t = g.get_or_insert_with(|| Tally { draws: 0, native: 0, noop: 0, reasons: Default::default(), flip });
    t.draws += 1;
    if flip != t.flip {
        t.flip = flip;
        if flip % 300 == 0 {
            let mut top: Vec<_> = t.reasons.iter().collect();
            top.sort_by(|a, b| b.1.cmp(a.1));
            let top: Vec<String> = top.iter().take(12).map(|(w, n)| format!("{w} {n}")).collect();
            crate::info!("native gfx title (flip {flip}): {} of {} draws native ({:.1}%), {} no-op draws both paths skip; refusals: {}", t.native, t.draws, 100.0 * t.native as f64 / t.draws.max(1) as f64, t.noop, top.join("; "));
            crate::info!("native gfx cost (flip {flip}): {}; {}", cost_line(), run_line());
        }
    }
}

/// Refused candidates by identity (`candidate_key`): the flip until which they skip the
/// native route, and why they were refused. A refusal costs the seal, syncs, view and export
/// work and then the translated draw; in a steady scene the same one repeats every frame.
/// DS_NATIVE_GFX_BACKOFF=<flips> (default 120; 0 off).
static BACKOFF: Mutex<Option<std::collections::HashMap<CandidateKey, (u64, String)>>> = Mutex::new(None);
static LAST_REASON: Mutex<String> = Mutex::new(String::new());

fn backoff_flips() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_GFX_BACKOFF").ok().and_then(|v| v.parse().ok()).unwrap_or(120))
}

/// A candidate's identity: both programs, the targets, the depth target and the descriptors,
/// kept exactly (R2 15:13: a digest is not identity).
pub type CandidateKey = (u64, u64, Vec<(u32, u32, u32, u64, u32)>, Option<(u64, u32, u32, u32, Option<(u64, u32)>)>, Vec<Option<[u32; 8]>>, Vec<Option<[u32; 4]>>, Vec<Option<[u32; 4]>>, bool);

pub fn candidate_key(d: &DrawIn) -> CandidateKey {
    (d.es.launch.code_base, d.ps.launch.code_base, d.targets.clone(), d.depth_target, d.ps.images.clone(), d.ps.buffers.clone(), d.es.buffers.clone(), d.index.is_some())
}

/// Whether the candidate is backing off (tallied under its last reason).
pub fn backoff_skip(key: &CandidateKey) -> bool {
    if backoff_flips() == 0 {
        return false;
    }
    let flip = crate::gpu::capture::flips();
    let mut g = BACKOFF.lock();
    let m = g.get_or_insert_with(Default::default);
    match m.get(key) {
        Some((until, why)) if *until > flip => {
            let why = format!("backoff: {why}");
            drop(g);
            tally(&why);
            true
        }
        Some(_) => {
            m.remove(key);
            false
        }
        None => false,
    }
}

/// The candidate was refused: back off for `backoff_flips` under the reason last tallied.
pub fn backoff_note(key: &CandidateKey) {
    if backoff_flips() == 0 {
        return;
    }
    let why = LAST_REASON.lock().clone();
    // Transient refusals (contention, batch timing) retry at once.
    if why.contains("busy") || why.contains("not sealed") || why.contains("uncompleted batch") || why.contains("pending") {
        return;
    }
    let flip = crate::gpu::capture::flips();
    let mut g = BACKOFF.lock();
    let m = g.get_or_insert_with(Default::default);
    if m.len() > 65536 {
        m.retain(|_, v| v.0 > flip);
    }
    m.insert(key.clone(), (flip + backoff_flips(), why));
}

/// DS_NATIVE_GFX_WATCH_SHOWN=1 (R2 17:31 item 4): every draw whose colour target 0 is a
/// registered display buffer, by (pixel program, outcome): native, or the reason it stayed
/// translated. New keys log at once; the table every 300 flips.
pub fn watch_shown() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DS_NATIVE_GFX_WATCH_SHOWN").is_some_and(|v| v == "1"))
}

/// Clears the last tallied reason (before a draw's census, under `watch_shown`).
pub fn clear_last_reason() {
    LAST_REASON.lock().clear();
}

pub fn shown_note(cb0_base: u64, replaced: bool, had_candidate: bool, es: u64, ps: u64, count: u32) {
    let shown = (0..16).any(|i| crate::hle::libs::videoout::display_buffer(i).is_some_and(|(b, _)| b.addr == cb0_base));
    if !shown {
        return;
    }
    let outcome = if replaced {
        "native".to_string()
    } else {
        let why = LAST_REASON.lock().clone();
        if why.is_empty() { if had_candidate { "translated (no reason tallied)".into() } else { "no candidate (census off, predicated or untallied)".into() } } else { why }
    };
    static SEEN: Mutex<Option<std::collections::HashMap<(u64, u64, String), (u64, u32)>>> = Mutex::new(None);
    static LAST_TABLE: AtomicU64 = AtomicU64::new(0);
    let flip = crate::gpu::capture::flips();
    let mut g = SEEN.lock();
    let m = g.get_or_insert_with(Default::default);
    let key = (es, ps, outcome);
    let e = m.entry(key.clone()).or_insert((0, count));
    e.0 += 1;
    if e.0 == 1 {
        crate::info!("shown-buffer draw (flip {flip}): target {cb0_base:#x} es {es:#x} ps {ps:#x} count {count}: {}", key.2);
    }
    if flip / 300 != LAST_TABLE.load(Relaxed) / 300 && flip > 0 {
        LAST_TABLE.store(flip, Relaxed);
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        let rows: Vec<String> = v.iter().take(16).map(|((es, ps, o), (n, c))| format!("{n}x es {es:#x} ps {ps:#x} count {c}: {o}")).collect();
        crate::info!("shown-buffer draws (flip {flip}): {}", rows.join("; "));
    }
}

/// The reason the current draw stays translated.
pub fn tally(why: &str) {
    {
        let mut last = LAST_REASON.lock();
        last.clear();
        last.push_str(&blank_hex(why));
    }
    let mut g = TALLY.lock();
    if let Some(t) = g.as_mut() {
        *t.reasons.entry(blank_hex(why)).or_default() += 1;
    }
}

/// The current draw writes nothing (the translated path skips it too): out of the count.
pub fn tally_noop() {
    if let Some(t) = TALLY.lock().as_mut() {
        t.draws -= 1;
        t.noop += 1;
    }
}

pub(crate) fn tally_native() {
    crate::gpu::flipvk::native_draw();
    if let Some(t) = TALLY.lock().as_mut() {
        t.native += 1;
    }
}

pub fn early(why: &'static str) -> bool {
    tally(why);
    static N: Mutex<Option<std::collections::HashMap<&'static str, u64>>> = Mutex::new(None);
    let n = {
        let mut g = N.lock();
        let c = g.get_or_insert_with(Default::default).entry(why).or_insert(0);
        *c += 1;
        *c
    };
    if n <= 4 || n.is_power_of_two() {
        crate::info!("native gfx replace: translated instead ({n}x): {why}");
    }
    false
}

/// A sampled view refused by `images::prepare_native_sample_why`, per reason and format
/// (first 4, then powers of two).
pub fn early_view(why: &'static str, t: &crate::gpu::desc::Tsharp) -> bool {
    tally(&format!("sampled view: {why} (format {} type {})", t.format, t.ty));
    static N: Mutex<Option<std::collections::HashMap<(&'static str, u16, u32), u64>>> = Mutex::new(None);
    let n = {
        let mut g = N.lock();
        let c = g.get_or_insert_with(Default::default).entry((why, t.format, t.ty)).or_insert(0);
        *c += 1;
        *c
    };
    if n <= 4 || n.is_power_of_two() {
        crate::info!("native gfx replace: translated instead ({n}x): sampled view refused: {why} (T# {:#x} {}x{} format {} type {})", t.base, t.width, t.height, t.format, t.ty);
    }
    false
}

/// The CP thread's whole replacement path (flush or seal, bookkeeping, native draw and
/// handback): its mean every 1000 replacements.
/// CPU time of the replace route, by part: 0 the census of every draw, 1 a candidate that
/// was replaced, 2 one that stayed translated (logged every 300 flips with the tally).
static COST: [(AtomicU64, AtomicU64); 4] = [const { (AtomicU64::new(0), AtomicU64::new(0)) }; 4];

pub fn note_cost(part: usize, t: Duration) {
    COST[part].0.fetch_add(1, Relaxed);
    COST[part].1.fetch_add(t.as_nanos() as u64, Relaxed);
}

fn cost_line() -> String {
    let p = |i: usize| {
        let (n, ns) = (COST[i].0.load(Relaxed), COST[i].1.load(Relaxed));
        format!("{n} x {:.3} ms = {:.1} s", ns as f64 / n.max(1) as f64 / 1e6, ns as f64 / 1e9)
    };
    format!("census {}; replaced {}; refused candidates {}; translated draw recording {}", p(0), p(1), p(2), p(3))
}

pub fn note_path(t: Duration, queued: bool, ok: bool) {
    static SUM: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    if !ok {
        return;
    }
    let n = SUM[1].fetch_add(1, Relaxed) + 1;
    let total = SUM[0].fetch_add(t.as_nanos() as u64, Relaxed) + t.as_nanos() as u64;
    if n % 1000 == 0 {
        crate::info!("native gfx replace: path {:.2} ms mean over {n} ({})", total as f64 / n as f64 / 1e6, if queued { "queued handoff" } else { "flushed" });
    }
}

/// The caller submits the translated batch without waiting for it before a replacement
/// (default; DS_NATIVE_GFX_QUEUED=0 waits; never with verify, which reads back).
/// DS_NATIVE_GFX_PIECE=1: CP's replacement runs each draw as a one-draw Composite piece
/// (`admit_draw`, then `submit_piece`: dry tokens, the piece lease, GPU-side handback, no CPU
/// wait), to exercise the piece path on the title before Composite calls it.
pub fn piece_mode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GFX_PIECE").ok().as_deref() == Some("1"))
}

pub fn queued_wanted() -> bool {
    static Q: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *Q.get_or_init(|| std::env::var("DS_NATIVE_GFX_QUEUED").ok().as_deref() != Some("0")) && verify_n() == 0
}

/// DS_NATIVE_GFX_VERIFY=N: the first N replacement candidates of each (ES, PS) pair run
/// natively into a copy, the image is restored, the translated draw runs, and the two results
/// are compared byte for byte (`verify_after`).
pub(super) fn verify_n() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_GFX_VERIFY").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
/// DS_NATIVE_GFX_VERIFY_EVERY=K: verify every Kth candidate (of each pair and target), so the
/// compares fall later in the title, where draws change the image.
fn verify_every() -> u32 {
    static K: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *K.get_or_init(|| std::env::var("DS_NATIVE_GFX_VERIFY_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1))
}
static VERIFIED: Mutex<Option<std::collections::HashMap<(u64, u64, u64), u32>>> = Mutex::new(None);
/// DS_NATIVE_GFX_VERIFY_FILL=1: both runs start from the image filled with FILL (so a draw that
/// rewrites its own previous output is compared over pixels it actually writes); the original
/// is restored after the compare.
fn verify_fill() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("DS_NATIVE_GFX_VERIFY_FILL").ok().as_deref() == Some("1"))
}
const FILL: u32 = 0x5a5a_a5a5;
struct Verify {
    base: u64,
    span: u64,
    /// (offset, bytes) of the image in its allocation.
    plane: (u64, u64),
    native: GpuBuf,
    /// The image before the native run.
    save: GpuBuf,
    note: String,
}
static PENDING_VERIFY: Mutex<Option<Verify>> = Mutex::new(None);

/// A verify draw is waiting for its translated run (the caller then flushes and calls
/// `verify_after`).
pub fn verify_pending() -> bool {
    (verify_n() > 0 && PENDING_VERIFY.lock().is_some()) || gfx12_verify::verify_pending()
}

/// After the translated draw ran and its batch completed: re-export the image, copy it, hand
/// it back, and compare with the native result.
/// Whether the caller must run the guest's draw again (GFX12: the sentinel comparison put the
/// original colour image back).
pub fn verify_after() -> bool {
    if gfx12_verify::verify_after() {
        return true;
    }
    verify_after_gfx11();
    false
}

fn verify_after_gfx11() {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    let Some(v) = PENDING_VERIFY.lock().take() else { return };
    let Some(Some(m)) = MIRROR.get() else { return };
    let r = (|| -> Result<String, String> {
        let mapping = crate::mem::try_mapping_read().ok_or("guest mappings busy")?;
        let lease = unsafe { crate::gpu::images::export_with_span(v.base, v.span) }.ok_or("no exportable image after the translated draw")?;
        let mut g = SHADOW.lock();
        let sh = g.as_mut().ok_or("no shadow state")?;
        let buf = backend_amd::queue::ImportedBuf::import(&m.dev, lease.backing.fd.as_raw_fd());
        let sync = backend_amd::queue::ImportedSyncobj::import(&m.dev, lease.ready.0.as_raw_fd());
        let (buf, sync) = match (buf, sync) {
            (Ok(b), Ok(s)) => (b, s),
            (b, s) => {
                unsafe { lease.cancel() }.map_err(|e| format!("STOP verify cancel: {e}"))?;
                return Err(format!("verify import: {:?} {:?}", b.err(), s.err()));
            }
        };
        let translated = GpuBuf::new(&m.dev, v.plane.1.next_multiple_of(1 << 16), false, false).map_err(|e| format!("verify buffer: {e}"));
        let translated = match translated {
            Ok(t) => t,
            Err(e) => {
                unsafe { lease.cancel() }.map_err(|c| format!("STOP verify cancel: {c}"))?;
                return Err(e);
            }
        };
        let mut ib = Ib::new(false);
        ib.dma_copy(buf.va + v.plane.0, translated.va, v.plane.1);
        if verify_fill() {
            ib.dma_copy(v.save.va, buf.va + v.plane.0, v.plane.1);
        }
        sh.done += 1;
        let n = sh.done as u64;
        ib.release(sh.label.va, Some(n), false, true);
        let waits = [(sync.handle, lease.ready.1)];
        let t = m.vm.with_bo_list_plus(&[buf.kms], || {}, |l| sh.q.submit(&mut ib, &waits, l)).map_err(|e| format!("STOP verify bo list: {e}"))?.map_err(|e| format!("STOP verify submit: {e:?}"))?;
        if !sh.q.wait(t.seq, Duration::from_secs(2)).map_err(|e| format!("STOP verify wait: {e:?}"))? || sh.label.read_u64(0) != n {
            std::mem::forget((buf, sync));
            return Err("STOP verify copy did not complete".into());
        }
        let fd = sh.q.handle().export_fd().map_err(|e| format!("STOP queue syncobj: {e}"))?;
        crate::gpu::images::native_wrote(lease, unsafe { OwnedFd::from_raw_fd(fd) }, t.seq).map_err(|e| format!("STOP verify handback: {e}"))?;
        drop((buf, sync, mapping));
        let len = v.plane.1 as usize;
        let (a, b) = unsafe { (std::slice::from_raw_parts(v.native.cpu, len), std::slice::from_raw_parts(translated.cpu, len)) };
        let diff = a.iter().zip(b).filter(|(x, y)| x != y).count();
        let first = a.iter().zip(b).position(|(x, y)| x != y);
        Ok(format!("{}: {diff} of {len} bytes differ{}", v.note, first.map_or(String::new(), |o| format!(" (first at {o:#x}: native {:02x?} translated {:02x?})", &a[o..(o + 8).min(len)], &b[o..(o + 8).min(len)]))))
    })();
    match r {
        Ok(s) => crate::info!("native gfx verify: {s}"),
        Err(e) => {
            crate::info!("native gfx verify: failed: {e}");
            if e.starts_with("STOP") {
                STOPPED.store(true, Relaxed);
            }
        }
    }
}
static STOPPED: AtomicBool = AtomicBool::new(false);
pub(super) const GFX_QUEUE: backend_amd::sync::QueueId = backend_amd::sync::QueueId(2);
pub(super) static GFX_SUBMITTED: AtomicU64 = AtomicU64::new(0);
pub(super) static GFX_HANDLE: OnceLock<backend_amd::queue::QueueHandle> = OnceLock::new();

fn max_draws() -> u32 {
    std::env::var("DS_NATIVE_GFX_SHADOW_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(4)
}

/// Bytes per element of a gfx10.3 colour format (CB_COLOR_INFO.FORMAT), for the formats the
/// shadow takes.
fn bpp(format: u32) -> Option<u64> {
    Some(match format {
        1 => 1,                              // 8
        2 | 3 | 16 | 17 | 18 | 19 => 2,      // 16, 8_8, 5_6_5, 1_5_5_5, 5_5_5_1, 4_4_4_4
        4..=10 | 20 | 21 => 4,               // 32, 16_16, 10_11_11, 11_11_10, 10_10_10_2, 2_10_10_10, 8_8_8_8, 8_24, 24_8
        11 | 12 | 22 => 8,                   // 32_32, 16_16_16_16, X24_8_32_FLOAT
        14 => 16,                            // 32_32_32_32
        _ => return None,
    })
}

/// Whether shadow draws still run (mode on, mirror up, cap not reached, not stopped).
pub fn wanted() -> bool {
    !STOPPED.load(Relaxed) && matches!(MIRROR.get(), Some(Some(_))) && SHADOW.lock().as_ref().is_none_or(|s| s.done < max_draws())
}

fn stage(m: &Mirror, s: &StageIn, regs: &[(u32, u32)]) -> Result<aco::Lifted, String> {
    stage_host(m, s, regs).map(|(p, _)| p)
}

/// The host image table ABI of a pixel program: (table pointer user SGPR, host user SGPRs,
/// table slots).
type HostAbi = (u16, u16, usize);

/// Prepared stages by everything their preparation reads: the program, its launch, the
/// descriptor snapshots, the host table proof and the store's key registers. Preparation
/// re-plans and re-encodes before the program store lookup; a replaced draw repeats it per
/// frame.
static STAGES: Mutex<Option<std::collections::HashMap<StageKey, (aco::Lifted, Option<HostAbi>)>>> = Mutex::new(None);

/// A stage's program words by identity: the key holds the Arc, so its address cannot be reused
/// by other words while the cache entry lives.
#[derive(Clone)]
struct WordsId(Arc<Vec<u32>>);
impl PartialEq for WordsId {
    fn eq(&self, o: &Self) -> bool {
        Arc::ptr_eq(&self.0, &o.0)
    }
}
impl Eq for WordsId {}
impl std::hash::Hash for WordsId {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        (Arc::as_ptr(&self.0) as usize).hash(h)
    }
}

/// (words, code address, RSRC1, RSRC2, wave, stage): a stage program's launch identity.
type LaunchId = (WordsId, u64, u32, u32, u8, u8);
fn launch_id(s: &StageIn) -> LaunchId {
    (WordsId(s.words.clone()), s.launch.code_base, s.launch.rsrc1, s.launch.rsrc2, s.launch.wave, s.launch.stage as u8)
}

/// The exact inputs of a stage preparation (R2 15:13): launch, descriptors, host-table shape and
/// the program store's key registers.
type StageKey = (LaunchId, Vec<Option<[u32; 4]>>, Vec<Option<[u32; 4]>>, Vec<Option<[u32; 8]>>, bool, Vec<bool>, Vec<(u32, u32)>);
/// The exact inputs of a class-keyed preparation: launch, descriptor class, key registers.
type ClassKey = (LaunchId, Vec<u32>, Vec<(u32, u32)>);

fn stage_host(m: &Mirror, s: &StageIn, regs: &[(u32, u32)]) -> Result<(aco::Lifted, Option<HostAbi>), String> {
    let read = |a: u32| regs.iter().find(|r| r.0 == a).map_or(0, |r| r.1);
    let store_stage = match s.launch.stage {
        GraphicsStage::Pixel => backend_amd::program::store::Stage::Pixel,
        GraphicsStage::Primitive => backend_amd::program::store::Stage::Geometry,
    };
    let key_regs: Vec<(u32, u32)> = backend_amd::program::store::graphics_key_regs(store_stage).iter().map(|&a| (a, read(a))).collect();
    let key: StageKey = (launch_id(s), s.buffers.clone(), s.samplers.clone(), s.images.clone(), s.host_images, s.writable.clone(), key_regs);
    if let Some(v) = STAGES.lock().as_ref().and_then(|c| c.get(&key)) {
        STAGE_HITS.fetch_add(1, Relaxed);
        return Ok(v.clone());
    }
    let v = stage_host_uncached(m, s, regs)?;
    let mut g = STAGES.lock();
    let c = g.get_or_insert_with(Default::default);
    if c.len() >= 4096 {
        c.clear();
    }
    c.insert(key, v.clone());
    Ok(v)
}

/// Qualify graphics and compute lifts independently on the same native device
/// and VM when a combined diagnostic pins different bridge builds.
fn graphics_bridge() -> Result<&'static aco::Bridge, &'static str> {
    static GRAPHICS: std::sync::OnceLock<Result<Option<aco::Bridge>, String>> = std::sync::OnceLock::new();
    match GRAPHICS.get_or_init(|| match std::env::var("DS_NATIVE_GFX_ACO") {
        Ok(path) => {
            let bridge = aco::Bridge::load(&path)?;
            crate::info!("native graphics ACO bridge {} ({path})", bridge.build_id);
            Ok(Some(bridge))
        }
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error.to_string()),
    }) {
        Ok(Some(bridge)) => Ok(bridge),
        Ok(None) => aco::bridge(),
        Err(error) => Err(error),
    }
}

fn stage_host_uncached(m: &Mirror, s: &StageIn, regs: &[(u32, u32)]) -> Result<(aco::Lifted, Option<HostAbi>), String> {
    let gfx = m.dev.info.gfx.ok_or("no gfx level")?;
    let bridge = graphics_bridge().map_err(|e| format!("STOP graphics ACO bridge: {e}"))?;
    let snap = DescriptorSnapshots { buffers: &s.buffers, samplers: &s.samplers, images: &s.images, ..Default::default() };
    let read = |a: u32| regs.iter().find(|r| r.0 == a).map_or(0, |r| r.1);
    if s.host_images {
        let views: Vec<bool> = s.images.iter().map(Option::is_some).collect();
        let mut writable = s.writable.clone();
        writable.resize(s.images.len(), false);
        let proof = rdna::reenc::HostImageTableProof { resources: &views, writable_resources: &writable, ps_system_sgprs: 1 };
        let p = graphics::prepare_host_images_cached(e2_prepare::program_store(), bridge, gfx, &s.words, s.launch, snap, proof, read)?;
        return Ok((p.graphics.program, Some((p.table_user_sgpr, p.host_user_sgprs, p.table_slots))));
    }
    // GFX12 (main e289089a): the primitive stage through the passthrough preparation.
    if gfx.is_gfx12() {
        let mut launch = s.launch;
        launch.host = NativeGfx::Gfx12;
        let p = if matches!(launch.stage, GraphicsStage::Primitive) {
            graphics::prepare_gfx12_passthrough_cached(e2_prepare::program_store(), bridge, &s.words, launch, Descriptors::Guest(snap), read)?
        } else {
            graphics::prepare_cached(e2_prepare::program_store(), bridge, gfx, &s.words, launch, Descriptors::Guest(snap), read)?
        };
        return Ok((p.program, None));
    }
    // The descriptor class (not the snapshot's addresses) keys the preparation: draws that
    // move their buffers reuse the program prepared for an earlier one.
    let class_key: ClassKey = {
        use std::hash::{Hash, Hasher};
        let plan = rdna::reenc::GraphicsPlan::new(&s.words, s.launch).map_err(|e| e.0)?;
        let class_snap = DescriptorSnapshots { buffers: &s.buffers, samplers: &s.samplers, images: &s.images, ..Default::default() };
        let class = rdna::reenc::graphics_descriptor_class(&plan, &class_snap).map_err(|e| e.0)?;
        let store_stage = match s.launch.stage {
            GraphicsStage::Pixel => backend_amd::program::store::Stage::Pixel,
            GraphicsStage::Primitive => backend_amd::program::store::Stage::Geometry,
        };
        let key_regs: Vec<(u32, u32)> = backend_amd::program::store::graphics_key_regs(store_stage).iter().map(|&a| (a, read(a))).collect();
        if stage_profile() {
            let mut ch = std::collections::hash_map::DefaultHasher::new();
            class.hash(&mut ch);
            let mut g = MISS_SHAPES.lock();
            let v = g.get_or_insert_with(Default::default);
            v[0].insert(s.launch.code_base);
            v[1].insert(Arc::as_ptr(&s.words) as usize as u64);
            v[2].insert(ch.finish());
            let mut rh = std::collections::hash_map::DefaultHasher::new();
            key_regs.hash(&mut rh);
            v[3].insert(rh.finish());
            v[4].insert(s.launch.rsrc1 as u64 | (s.launch.rsrc2 as u64) << 32);
        }
        (launch_id(s), class, key_regs)
    };
    if let Some(v) = CLASS_STAGES.lock().as_ref().and_then(|c| c.get(&class_key)) {
        CLASS_HITS.fetch_add(1, Relaxed);
        return Ok((v.clone(), None));
    }
    if stage_profile() {
        let t0 = Instant::now();
        let plan = rdna::reenc::GraphicsPlan::new(&s.words, s.launch).map_err(|e| e.0)?;
        let t1 = Instant::now();
        let snap2 = DescriptorSnapshots { buffers: &s.buffers, samplers: &s.samplers, images: &s.images, ..Default::default() };
        let _ = rdna::reenc::prepare_graphics(&plan, Descriptors::Guest(snap2));
        let t2 = Instant::now();
        let p = graphics::prepare_cached(e2_prepare::program_store(), bridge, gfx, &s.words, s.launch, Descriptors::Guest(snap), read)?;
        note_stage_profile([t1 - t0, t2 - t1, t2.elapsed()]);
        CLASS_STAGES.lock().get_or_insert_with(Default::default).insert(class_key, p.program.clone());
        return Ok((p.program, None));
    }
    let p = graphics::prepare_cached(e2_prepare::program_store(), bridge, gfx, &s.words, s.launch, Descriptors::Guest(snap), read)?;
    let mut g = CLASS_STAGES.lock();
    let c = g.get_or_insert_with(Default::default);
    if c.len() >= 4096 {
        c.clear();
    }
    c.insert(class_key, p.program.clone());
    Ok((p.program, None))
}

/// Prepared plain GFX11 stages by code, launch, descriptor class and key registers.
static CLASS_STAGES: Mutex<Option<std::collections::HashMap<ClassKey, aco::Lifted>>> = Mutex::new(None);
static CLASS_HITS: AtomicU64 = AtomicU64::new(0);
/// (Profile: distinct code bases, word pointers, classes, key register sets and RSRC pairs
/// among the class lookups.)
static MISS_SHAPES: Mutex<Option<[std::collections::HashSet<u64>; 5]>> = Mutex::new(None);

/// DS_NATIVE_GFX_STAGE_PROFILE=1: on stage-cache misses (no host image table), time the
/// plan, the re-encoder preparation and the whole cached preparation separately.
static STAGE_HITS: AtomicU64 = AtomicU64::new(0);

fn stage_profile() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GFX_STAGE_PROFILE").ok().as_deref() == Some("1"))
}

fn note_stage_profile(parts: [Duration; 3]) {
    static SUM: Mutex<([Duration; 3], u64)> = Mutex::new(([Duration::ZERO; 3], 0));
    let mut g = SUM.lock();
    for (a, b) in g.0.iter_mut().zip(parts) {
        *a += b;
    }
    g.1 += 1;
    if g.1 % 256 == 0 {
        let n = g.1 as f64;
        let ms = |d: Duration| d.as_secs_f64() * 1e3 / n;
        crate::info!("native gfx stage misses over {} (hits {}, class hits {}): plan {:.3} ms, re-encoder prepare {:.3} ms, cached preparation (plan, prepare, store) {:.3} ms; distinct code {:?}", g.1, STAGE_HITS.load(Relaxed), CLASS_HITS.load(Relaxed), ms(g.0[0]), ms(g.0[1]), ms(g.0[2]), MISS_SHAPES.lock().as_ref().map(|v| v.each_ref().map(|s| s.len())));
    }
}

/// Runs one shadow draw; the line it logs says what happened.
pub fn draw(d: DrawIn) {
    let Some(Some(m)) = MIRROR.get() else { return };
    let pair = (d.es.launch.code_base, d.ps.launch.code_base);
    {
        let mut seen = SEEN.lock();
        if seen.contains(&pair) {
            return;
        }
        seen.push(pair);
    }
    let t0 = Instant::now();
    let r = run(m, &d);
    match r {
        Ok(note) => crate::info!("native gfx shadow: {note}, {:.1} ms with preparation", t0.elapsed().as_secs_f64() * 1e3),
        Err(e) => {
            crate::info!("native gfx shadow: draw not run: {e}");
            if e.starts_with("STOP") {
                STOPPED.store(true, Relaxed);
            }
        }
    }
}

fn run(m: &Mirror, d: &DrawIn) -> Result<String, String> {
    if m.dev.info.gfx.is_some_and(|gfx| gfx.is_gfx12()) {
        return Err("GFX12 draw requires the synchronized color verifier".into());
    }
    let es = stage(m, &d.es, &d.regs)?;
    let ps = stage(m, &d.ps, &d.regs)?;
    let mut g = shadow_state(m)?;
    let sh = g.as_mut().unwrap();
    let (es_p, ps_p) = place(sh, d, &es, &ps)?;

    // Shadow targets: linear, the guest's size and format.
    let mut targets = [None; 8];
    let mut sizes = Vec::new();
    for &(i, info, attrib2, _, _) in &d.targets {
        let b = bpp((info >> 2) & 0x1f).ok_or_else(|| format!("colour format {} not taken", (info >> 2) & 0x1f))?;
        let (h, w) = ((attrib2 & 0x3fff) as u64 + 1, ((attrib2 >> 14) & 0x3fff) as u64 + 1); // ATTRIB2: MIP0_HEIGHT 0..13, MIP0_WIDTH 14..27
        let size = w.next_multiple_of(256) * h.next_multiple_of(64) * b + (64 << 10);
        let k = sizes.len();
        if sh.rts.len() <= k {
            sh.rts.push(GpuBuf::new(&m.dev, size, false, false)?);
        } else if sh.rts[k].size < size {
            sh.rts[k] = GpuBuf::new(&m.dev, size, false, false)?;
        }
        sh.rts[k].write(0, &vec![SENTINEL; size as usize]);
        targets[i as usize] = Some(ColorTarget { va: sh.rts[k].va, attrib3: 1 << 24 });
        sizes.push((k, size));
    }
    if sizes.is_empty() {
        return Err("no colour target".into());
    }
    let ib = build(sh, d, &es_p, &ps_p, &targets)?;
    let mut ib = ib;
    sh.done += 1;
    let n = sh.done as u64;
    sh.label.write(0, &[0u8; 8]);
    ib.release(sh.label.va, Some(n), false, true);
    let t = m.vm.with_bo_list(|| {}, |l| sh.q.submit(&mut ib, &[], l)).map_err(|e| format!("bo list: {e:?}"))?.map_err(|e| format!("submit: {e:?}"))?;
    sh.code_slots.submitted();
    GFX_SUBMITTED.store(t.seq, std::sync::atomic::Ordering::Release);
    let t1 = Instant::now();
    let done = sh.q.wait(t.seq, Duration::from_secs(2)).map_err(|e| format!("STOP wait: {e:?}"))?;
    if !done {
        return Err(format!("STOP draw {n} did not complete in 2 s ({} indices{})", d.count, if d.index.is_some() { ", indexed" } else { "" }));
    }
    let gpu_us = t1.elapsed().as_micros();
    if let Some(f) = m.dev.new_fault() {
        return Err(format!("STOP VM fault {f:?}"));
    }
    if sh.label.read_u64(0) != n {
        return Err("STOP end label missing".into());
    }
    let mut written = Vec::new();
    for (k, size) in sizes {
        let p = unsafe { std::slice::from_raw_parts(sh.rts[k].cpu, size as usize) };
        written.push(p.chunks_exact(4).filter(|w| w != &[SENTINEL; 4]).count());
    }
    Ok(format!(
        "draw {n} ran ({} {}x{}, ES {} B v{}, PS {} B v{}, {} targets, changed dwords {written:?}), GPU wait {gpu_us} us",
        if d.index.is_some() { "indexed" } else { "auto" },
        d.count,
        d.instances.max(1),
        es.code.len() * 4,
        es.vgprs,
        ps.code.len() * 4,
        ps.vgprs,
        d.targets.len()
    ))
}

/// The draw's IB without its end label: CLEAR_STATE, preamble, converted guest state with the
/// backend overlay, the draw packet, the colour flush.
fn build(sh: &Shadow, d: &DrawIn, es: &Program, ps: &Program, targets: &[Option<ColorTarget>; 8]) -> Result<Ib, String> {
    build_depth(sh, d, es, ps, targets, None)
}

fn build_depth(sh: &Shadow, d: &DrawIn, es: &Program, ps: &Program, targets: &[Option<ColorTarget>; 8], depth: Option<&reemit::DepthTarget>) -> Result<Ib, String> {
    // Clears are done as plane fills ahead of the draw (`depth_fills`).
    // RESUMMARIZE_ENABLE rebuilds HTILE, which the native depth image has none of (and the
    // translated path has no counterpart for): dropped.
    let clear_bits = if d.depth_clear.is_some() { 3 } else { 0 } | if d.depth_target.is_some() { 0x10 } else { 0 };
    let t0 = Instant::now();
    let guest: Vec<(u32, u32)> = d.regs.iter().map(|&(a, v)| if a == 0x28000 { (a, v & !clear_bits) } else { (a, v) }).collect();
    let mut s = {
        static CACHE: Mutex<Option<reemit::StateCache>> = Mutex::new(None);
        CACHE.lock().get_or_insert_with(Default::default).convert(&guest)?
    };
    let t1 = Instant::now();
    s.overlay(es, ps, targets);
    if let Some(t) = depth {
        s.depth(t);
    }
    let t2 = Instant::now();
    let mut ib = Ib::new(false);
    reemit::clear_state(&mut ib);
    preamble_gfx11(&mut ib, sh.code.va, sh.ring.va);
    ib.acquire_cache(backend_amd::pm4::CacheInvalidate {
        instruction: sh.code_slots.instruction_invalidate(),
        ..backend_amd::pm4::CacheInvalidate::CONSERVATIVE
    });
    let t3 = Instant::now();
    s.emit(&mut ib);
    match d.index {
        Some((va, size, max)) => ib.draw_indexed(va, max, d.count, size, d.instances.max(1)),
        None => ib.draw_auto(d.count, d.instances.max(1)),
    }
    ib.flush_cb();
    note_build([t1 - t0, t2 - t1, t3 - t2, t3.elapsed()]);
    Ok(ib)
}

fn note_build(parts: [Duration; 4]) {
    static SUM: Mutex<([Duration; 4], u64)> = Mutex::new(([Duration::ZERO; 4], 0));
    let mut g = SUM.lock();
    for (a, b) in g.0.iter_mut().zip(parts) {
        *a += b;
    }
    g.1 += 1;
    if g.1 % 4096 == 0 {
        let n = g.1 as f64;
        let ms = |d: Duration| d.as_secs_f64() * 1e3 / n;
        crate::info!("native gfx build over {}: convert and admit {:.3} ms, overlay {:.3} ms, preamble {:.3} ms, emit and draw {:.3} ms", g.1, ms(g.0[0]), ms(g.0[1]), ms(g.0[2]), ms(g.0[3]));
    }
}

/// Programs placed and their user data: (ES, PS) for the overlay.
fn place(sh: &mut Shadow, d: &DrawIn, es: &aco::Lifted, ps: &aco::Lifted) -> Result<(Program, Program), String> {
    place_host(sh, d, es, ps, None)
}

/// As `place`; with a host table ABI the PS gets `host_user_sgprs` user SGPRs and the table
/// pointer (`table_va`) at its slot.
fn place_host(sh: &mut Shadow, d: &DrawIn, es: &aco::Lifted, ps: &aco::Lifted, host: Option<(HostAbi, u64)>) -> Result<(Program, Program), String> {
    place_at(sh, d, es, ps, host, None)
}

/// As `place_host`, the programs in the two fixed slots (`region` None) or in piece draw
/// region `region` (always written; the piece IB invalidates I$ once at its start).
fn place_at(sh: &mut Shadow, d: &DrawIn, es: &aco::Lifted, ps: &aco::Lifted, host: Option<(HostAbi, u64)>, region: Option<usize>) -> Result<(Program, Program), String> {
    // No ring: the lifter found no parameter exports (a depth-only primitive program) and kept
    // the guest's user SGPRs as they are.
    let ring_info = es.attribute_ring;
    if ring_info.is_none() && sh.gfx12 {
        return Err("GFX12 primitive program without an attribute ring".into());
    }
    let bytes = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let tail = [0x00u8, 0x00, 0x9f, 0xbf].repeat(64); // s_code_end
    if es.code.len() * 4 + 256 > 0x10000 || ps.code.len() * 4 + 256 > 0x10000 {
        return Err("program over 64 KiB".into());
    }
    let code_va = match region {
        None => {
            if sh.code_slots.update(0, &es.code) {
                sh.code.write(0, &bytes(&es.code));
                sh.code.write(es.code.len() as u64 * 4, &tail);
            }
            if sh.code_slots.update(1, &ps.code) {
                sh.code.write(0x10000, &bytes(&ps.code));
                sh.code.write(0x10000 + ps.code.len() as u64 * 4, &tail);
            }
            sh.code.va
        }
        Some(r) => {
            if sh.gfx12 {
                return Err("piece code regions are GFX11 only".into());
            }
            let code = sh.piece_code.as_ref().ok_or("piece code regions absent")?;
            let at = r as u64 * PIECE_CODE;
            code.write(at, &bytes(&es.code));
            code.write(at + es.code.len() as u64 * 4, &tail);
            code.write(at + 0x10000, &bytes(&ps.code));
            code.write(at + 0x10000 + ps.code.len() as u64 * 4, &tail);
            code.va + at
        }
    };
    let granule = |v: u32, wave: u8| (v.max(1) - 1) / if wave == 32 { 8 } else { 4 };
    let user_sgprs = |rsrc2: u32, n: u32| (rsrc2 & !(0x3e | 1 << 27)) | (n & 31) << 1 | (n >> 5 & 1) << 27;
    let es_n = ((d.es.launch.rsrc2 >> 1) & 31) as usize;
    let (es_user, es_rsrc2) = match ring_info {
        None => (d.es.user[..es_n].to_vec(), d.es.launch.rsrc2),
        Some(ring_info) => {
    let mut es_user = d.es.user.clone();
    es_user.resize(ring_info.user_sgpr as usize, 0);
    let mut ring_desc = attr_ring_descriptor(sh.ring.va, if sh.gfx12 { 0xa80000 } else { ATTR_RING_BYTES as u32 });
    if sh.gfx12 {
        if ring_info.param_exports != 1 || ring_info.user_sgpr != 8 || ring_info.host_user_sgprs != 12 {
            return Err("GFX12 attribute ring ABI is outside the proved class".into());
        }
        sh.code.write(0x200a0, &bytes(&ring_desc));
    }
    ring_desc[1] |= (ring_info.param_exports * 16) << 16;
    es_user.extend_from_slice(&ring_desc);
    (es_user, user_sgprs(d.es.launch.rsrc2, ring_info.host_user_sgprs))
        }
    };
    let ps_n = ((d.ps.launch.rsrc2 >> 1) & 31) as usize;
    let (ps_rsrc2, ps_user) = match host {
        None => (d.ps.launch.rsrc2, d.ps.user[..ps_n].to_vec()),
        Some(((slot, n, _), table)) => {
            let mut u = d.ps.user[..ps_n].to_vec();
            u.resize(n as usize, 0);
            u[slot as usize] = table as u32;
            u[slot as usize + 1] = (table >> 32) as u32;
            (user_sgprs(d.ps.launch.rsrc2, n as u32), u)
        }
    };
    Ok((
        Program { va: code_va, rsrc1: (d.es.launch.rsrc1 & !0x3f) | granule(es.vgprs, d.es.launch.wave), rsrc2: es_rsrc2, user: es_user },
        Program { va: code_va + 0x10000, rsrc1: (d.ps.launch.rsrc1 & !0x3f) | granule(ps.vgprs, d.ps.launch.wave), rsrc2: ps_rsrc2, user: ps_user },
    ))
}

fn shadow_state(m: &Mirror) -> Result<parking_lot::MutexGuard<'static, Option<Shadow>>, String> {
    init_shadow_state(m, SHADOW.lock())
}

fn shadow_state_for(m: &Mirror, timeout: Duration) -> Result<parking_lot::MutexGuard<'static, Option<Shadow>>, String> {
    let guard = SHADOW.try_lock_for(timeout).ok_or("native graphics state busy")?;
    init_shadow_state(m, guard)
}

fn init_shadow_state(m: &Mirror, mut g: parking_lot::MutexGuard<'static, Option<Shadow>>) -> Result<parking_lot::MutexGuard<'static, Option<Shadow>>, String> {
    if g.is_none() {
        let id = if m.owns_mappings { GFX_QUEUE } else { backend_amd::engine::GRAPHICS_DIAGNOSTIC_QUEUE };
        let q = Queue::new(&m.dev, id, Engine::Gfx)?;
        let _ = GFX_HANDLE.set(q.handle());
        let gfx12 = m.dev.info.gfx.is_some_and(|gfx| gfx.is_gfx12());
        *g = Some(Shadow {
            q,
            gfx12,
            code: GpuBuf::shader_data(&m.dev, 256 << 10, true)?,
            code_slots: graphics::CodeSlots::default(),
            ring: GpuBuf::new(&m.dev, if gfx12 { GFX12_RING_BYTES } else { ATTR_RING_BYTES.next_multiple_of(2 << 20) }, false, false)?,
            label: GpuBuf::new(&m.dev, 4096, false, false)?,
            rts: Vec::new(),
            table: GpuBuf::new(&m.dev, TABLE_BYTES * PIECE_DRAWS, false, false)?,
            done: 0,
            piece_code: None,
            piece_seq: [0; PIECE_DRAWS as usize],
            piece_next: 0,
        });
    }
    Ok(g)
}

static REPLACED: AtomicU64 = AtomicU64::new(0);

/// Exact target preparation for the typed GFX12 verifier.
pub fn gfx12_program_cert_candidate(d: &DrawIn) -> bool {
    gfx12_verify::program_cert_candidate(d)
}

pub fn gfx12_prepare_colour_target(d: &mut DrawIn, surface: &images::Surface) -> Result<(), String> {
    gfx12_verify::prepare_colour_target(d, surface)
}

pub fn gfx12_active() -> bool {
    matches!(MIRROR.get(), Some(Some(m)) if m.dev.info.gfx.is_some_and(|gfx| gfx.is_gfx12()))
}

fn replace_max() -> u64 {
    std::env::var("DS_NATIVE_GFX_REPLACE_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(16)
}

/// Whether replacement draws still run (mirror up, cap not reached, not stopped).
pub fn replace_wanted() -> bool {
    let count = if crate::gpu::native_gfx::title_piece_enabled() {
        crate::gpu::native_gfx::title_pieces()
    } else { REPLACED.load(Relaxed) };
    !STOPPED.load(Relaxed) && matches!(MIRROR.get(), Some(Some(_))) && count < replace_max()
}

/// G4b (`DS_NATIVE_GFX=replace`, with `DS_NATIVE_VM=1 DS_IMAGE_EXPORT=1`): the draw runs natively
/// into the translated path's own colour images (exported dma-bufs), *instead of* the translated
/// draw. The caller has flushed the translated queue (every earlier Vulkan use submitted and
/// complete) and skips its own draw when this returns true. Refused (false, the translated draw
/// runs): depth or stencil, a colour view, a target without a current exported image, or one
/// whose size, mips, layers or modifier the native target cannot take.
pub fn replace(d: DrawIn) -> bool {
    replace_with_expected_backing(d, None)
}

fn replace_with_expected_backing(d: DrawIn, expected_backing: Option<u64>) -> bool {
    let Some(Some(m)) = MIRROR.get() else {
        tally("no native VM mirror");
        return false;
    };
    if !replace_wanted() {
        tally("replacement stopped or capped");
        return false;
    }
    let t0 = Instant::now();
    // GFX12 (main): the typed colour verifier, which either leaves the translated draw to
    // run next (verify pending) or replaces the certified draw; failures close into a lost
    // device. An expected backing is the verifier's own replay, GFX12 only.
    let gfx12 = m.dev.info.gfx.is_some_and(|gfx| gfx.is_gfx12());
    if expected_backing.is_some() && !gfx12 {
        return false;
    }
    if gfx12 {
        return match gfx12_verify::run(m, &d, expected_backing) {
            Ok(note) if verify_pending() => {
                crate::info!("native gfx verify: native run done ({note}); the translated draw runs next");
                tally("GFX12 verify run");
                false
            }
            Ok(note) => {
                let n = REPLACED.fetch_add(1, Relaxed) + 1;
                tally_native();
                crate::info!("native gfx replace: draw {n}: {note}, {:.1} ms with handoff", t0.elapsed().as_secs_f64() * 1e3);
                true
            }
            Err(e) => {
                tally(e.split(" (").next().unwrap_or(&e));
                crate::info!("native gfx replace: translated instead: {e}");
                if e.starts_with("STOP") {
                    STOPPED.store(true, Relaxed);
                    crate::gpu::exec::lose_device();
                }
                crate::gpu::exec::DEVICE_LOST.load(Relaxed)
            }
        };
    }
    match if d.targets.len() == 1 { replace_run(m, &d) } else { replace_group(m, &d) } {
        Ok(note) if verify_pending() => {
            tally("verify run");
            crate::info!("native gfx verify: native run done ({note}); the translated draw runs next");
            false
        }
        Ok(note) => {
            let n = REPLACED.fetch_add(1, Relaxed) + 1;
            tally_native();
            if n <= 16 || n.is_power_of_two() {
                crate::info!("native gfx replace: draw {n}: {note}, {:.1} ms with handoff", t0.elapsed().as_secs_f64() * 1e3);
            }
            true
        }
        Err(e) => {
            tally(e.split(" (").next().unwrap_or(&e));
            let stop = e.starts_with("STOP");
            // The first 4 of each reason (its text up to the first '(' or digit run).
            static NOTES: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);
            let class: String = e.split('(').next().unwrap_or("").chars().filter(|c| !c.is_ascii_hexdigit() || c.is_alphabetic() && !matches!(c, 'a'..='f')).collect();
            let seen = {
                let mut g = NOTES.lock();
                let n = g.get_or_insert_with(Default::default).entry(class).or_insert(0);
                *n += 1;
                *n
            };
            if stop || seen <= 4 || seen.is_power_of_two() {
                crate::info!("native gfx replace: translated instead ({seen}x): {e}");
            }
            if stop {
                STOPPED.store(true, Relaxed);
                if gfx12 { crate::gpu::exec::lose_device(); }
            }
            // An abandoned post-submit lease marks the device lost. Never
            // execute the same draw on Vulkan after uncertain native writes.
            crate::gpu::exec::DEVICE_LOST.load(Relaxed)
        }
    }
}

/// The combined diagnostic may hold an image lease while the compute VM has
/// pending updates. Refuse the draw instead of waiting on the VM worker.
fn with_replacement_bo_list<T>(m: &Mirror, kms: &[u32], submit: impl FnOnce(u32) -> T) -> Result<T, String> {
    if m.owns_mappings {
        m.vm.with_bo_list_plus(kms, || {}, submit)
    } else {
        m.vm.try_with_bo_list_plus(kms, || {}, submit)
    }
}

/// The draw's depth (and stencil) planes as MEM's request: complete guest spans, mapped.
fn depth_request(d: &DrawIn, mapping: &crate::mem::MappingRead) -> Result<Option<crate::gpu::images::NativeDepthRequest>, String> {
    use crate::gpu::{images, tiling};
    Ok(match d.depth_target {
        Some((zbase, zw, zh, zsw, stencil)) => {
            let zspan = tiling::layout(zsw, 2, zw, zh, 1, false).ok_or("guest depth tiling")?.size(1);
            let Some(zruns) = mapping.phys_run(zbase, zspan) else {
                return Err("guest depth span is not mapped".into());
            };
            let (sbase, sspan) = match stencil {
                Some((sbase, ssw)) => {
                    let sspan = tiling::layout(ssw, 0, zw, zh, 1, false).ok_or("guest stencil tiling")?.size(1);
                    let Some(sruns) = mapping.phys_run(sbase, sspan) else {
                        return Err("guest stencil span is not mapped".into());
                    };
                    // Disjoint guest VAs can alias one section (GTAHELP 6d7a7310 review): the
                    // planes must not share physical bytes, under this held mapping read.
                    if zruns.iter().any(|z| sruns.iter().any(|s| z.0 == s.0 && z.1 < s.1 + s.2 && s.1 < z.1 + z.2)) {
                        return Err("guest depth and stencil planes share physical backing".into());
                    }
                    (sbase, sspan)
                }
                None => (0, 0),
            };
            Some(images::NativeDepthRequest { depth_base: zbase, depth_span: zspan, stencil_base: sbase, stencil_span: sspan, read_only: depth_read_only(d) })
        }
        None => None,
    })
}

/// Host image table: import each sampled backing once and put RADV's relocated view
/// descriptor in its resource's table slot.
/// Imports of exported Vulkan allocations by export id (ids are never reused), least recently
/// used dropped past DS_NATIVE_GFX_IMPORT_MIB (default 512) of allocations. An import per draw
/// cost a dma-buf import, a GPU VA map and a BO list, then their teardown. Every native draw
/// completes before `replace` returns, so a dropped entry is idle; a cached entry keeps a freed
/// Vulkan allocation's memory until it is dropped.
static IMPORTS: Mutex<Option<(std::collections::HashMap<u64, (Arc<backend_amd::queue::ImportedBuf>, u64)>, u64, u64)>> = Mutex::new(None);

fn import_cached(m: &Mirror, id: u64, fd: std::os::fd::RawFd) -> Result<Arc<backend_amd::queue::ImportedBuf>, String> {
    static BUDGET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let budget = *BUDGET.get_or_init(|| std::env::var("DS_NATIVE_GFX_IMPORT_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(512u64)) << 20;
    if id == 0 || budget == 0 {
        return Ok(Arc::new(backend_amd::queue::ImportedBuf::import(&m.dev, fd)?));
    }
    let mut g = IMPORTS.lock();
    let (map, bytes, clock) = g.get_or_insert_with(|| (Default::default(), 0, 0));
    *clock += 1;
    if let Some((b, used)) = map.get_mut(&id) {
        *used = *clock;
        return Ok(b.clone());
    }
    let b = Arc::new(backend_amd::queue::ImportedBuf::import(&m.dev, fd)?);
    *bytes += b.size;
    map.insert(id, (b.clone(), *clock));
    while *bytes > budget && map.len() > 1 {
        let Some((&old, _)) = map.iter().filter(|&(&k, _)| k != id).min_by_key(|(_, v)| v.1) else { break };
        if let Some((e, _)) = map.remove(&old) {
            *bytes -= e.size;
        }
    }
    Ok(b)
}

fn table_views(m: &Mirror, sh: &Shadow, table_at: u64, slots: &[usize], backings: &[crate::gpu::vk::image_export::SampledBacking], views: &[crate::gpu::images::NativeSampledView]) -> Result<Vec<Arc<backend_amd::queue::ImportedBuf>>, String> {
    use std::os::fd::AsRawFd;
    // Sampled views: import each backing once, relocate RADV's own view descriptor into
    // the import, and put it in the table slot of its resource.
    if views.len() != slots.len() {
        return Err(format!("{} views leased for {} requested", views.len(), slots.len()));
    }
    let mut sampled: Vec<Arc<backend_amd::queue::ImportedBuf>> = Vec::with_capacity(backings.len());
    for b in backings {
        sampled.push(import_cached(m, b.id, b.fd.as_raw_fd())?);
    }
    let gfx = m.dev.info.gfx.ok_or("no gfx level")?;
    for (v, &slot) in views.iter().zip(slots) {
        let (b, imported) = (&backings[v.backing], &sampled[v.backing]);
        let view = graphics::RadvImageView { descriptor: &v.descriptor, allocation_descriptor: &v.allocation_descriptor, va: imported.va, size: b.size, alignment: b.alignment };
        let t = match b.modifier {
            // DMA_BUF colour images (sampled render targets): NATIVE's calibrated classes. A
            // linear plane must be tightly pitched: its width times 8 already meets RADV's
            // 256-byte pitch alignment (width % 32 == 0) and the allocation holds less than
            // one row more than width x 8 x height, so no padded pitch fits.
            Some(modifier) => {
                let w = |i: usize| u32::from_le_bytes(v.allocation_descriptor[i * 4..i * 4 + 4].try_into().unwrap());
                let (tw, th) = (((w(1) >> 30) | ((w(2) & 0xfff) << 2)) as u64 + 1, ((w(2) >> 14) & 0x3fff) as u64 + 1);
                if modifier == 0 && !(tw % 32 == 0 && b.size >= tw * 8 * th && b.size < tw * 8 * (th + 1)) {
                    return Err(format!("table slot {slot}: linear {tw}x{th} backing of {} bytes is not tightly pitched", b.size));
                }
                graphics::relocate_gfx11_sampled_radv_colour_modifier_view(gfx, view, modifier)
            }
            None => graphics::relocate_radv_image_view(gfx, view),
        }
        .ok_or_else(|| format!("table slot {slot}: RADV view descriptor not relocatable (modifier {:?})", b.modifier))?;
        sh.table.write(table_at + slot as u64 * 32, &t.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    }
    Ok(sampled)
}

/// The leased depth export, imported as the re-emitted depth target: RADV's OPAQUE_FD
/// image, plain 64KB_Z_X (the BO's own tiling metadata says so), at the guest's size.
/// The depth target's guest footprint (depth plane, and stencil plane when bound).
pub fn depth_footprint(d: &DrawIn) -> Result<Option<crate::gpu::images::NativeDepthRequest>, &'static str> {
    use crate::gpu::tiling;
    let Some((zbase, zw, zh, zsw, stencil)) = d.depth_target else { return Ok(None) };
    let zspan = tiling::layout(zsw, 2, zw, zh, 1, false).ok_or("guest depth tiling")?.size(1);
    let (sbase, sspan) = match stencil {
        Some((sbase, ssw)) => (sbase, tiling::layout(ssw, 0, zw, zh, 1, false).ok_or("guest stencil tiling")?.size(1)),
        None => (0, 0),
    };
    Ok(Some(crate::gpu::images::NativeDepthRequest { depth_base: zbase, depth_span: zspan, stencil_base: sbase, stencil_span: sspan, read_only: depth_read_only(d) }))
}

/// The draw writes neither aspect of its depth target: no Z write (DB_DEPTH_CONTROL Z_ENABLE
/// with Z_WRITE_ENABLE), no stencil write (STENCIL_ENABLE with an op other than KEEP in
/// DB_STENCIL_CONTROL and a non-zero front or back STENCILWRITEMASK in DB_STENCILREFMASK/_BF,
/// when a stencil plane is bound), and no
/// DB_RENDER_CONTROL depth or stencil clear. Such a draw may sample its own depth target
/// (translated keeps one rendering instance then: draw.rs `feedback_exact`).
pub fn depth_read_only(d: &DrawIn) -> bool {
    let reg = |addr: u32| d.regs.iter().find(|&&(a, _)| a == addr).map_or(0, |&(_, v)| v);
    let (dctl, render) = (reg(0x28800), reg(0x28000));
    let z_writes = dctl & 6 == 6 || render & 1 != 0;
    let stencil_bound = d.depth_target.is_some_and(|t| t.4.is_some());
    // DB_STENCIL_CONTROL fail/zpass/zfail ops, front [11:0] and back [23:12]: all KEEP (0)
    // leaves the plane untouched whatever the write masks.
    let ops = reg(0x2842c) & 0xff_ffff;
    let stencil_writes = stencil_bound && (dctl & 1 != 0 && ops != 0 && ((reg(0x28430) >> 16) & 0xff != 0 || (reg(0x28434) >> 16) & 0xff != 0) || render & 2 != 0);
    let read_only = d.depth_target.is_some() && !z_writes && !stencil_writes && d.depth_clear.is_none();
    if !read_only && d.depth_target.is_some() {
        static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
            crate::info!("native gfx depth writes: DB_DEPTH_CONTROL {dctl:#x} DB_RENDER_CONTROL {render:#x} DB_STENCILREFMASK {:#x}/{:#x} DB_STENCIL_CONTROL {:#x} clear {:?} target {:x?}",
                reg(0x28430), reg(0x28434), reg(0x2842c), d.depth_clear, d.depth_target);
        }
    }
    read_only
}

fn depth_import(m: &Mirror, d: &DrawIn, depth: Option<&crate::gpu::images::NativeDepthExport>) -> Result<Option<(reemit::DepthTarget, Arc<backend_amd::queue::ImportedBuf>)>, String> {
    use std::os::fd::AsRawFd;
    if let Some((_, zw, zh, _, stencil)) = d.depth_target {
        let z = depth.ok_or("depth target not leased")?;
        let want = if stencil.is_some() { ash::vk::Format::D32_SFLOAT_S8_UINT } else { ash::vk::Format::D32_SFLOAT };
        if z.vk_format != want || z.extent != [zw, zh] || z.stencil_offset.is_some() != stencil.is_some() {
            return Err(format!("depth export {:?} {:?} stencil {:?} does not match guest {want:?} {zw}x{zh}", z.vk_format, z.extent, z.stencil_offset));
        }
        let zbuf = import_cached(m, z.backing.id, z.backing.fd.as_raw_fd())?;
        let (tiling_flags, _) = zbuf.metadata()?;
        let need = (zw as u64).div_ceil(128) * (zh as u64).div_ceil(128) * 65536;
        if tiling_flags & 0x1f != 24 || zbuf.size < need {
            return Err(format!("depth BO tiling {tiling_flags:#x}, {} bytes (Z_X and {need} wanted)", zbuf.size));
        }
        let stencil_va = z.stencil_offset.map(|off| zbuf.va + off as u64);
        if z.stencil_offset.is_some_and(|off| off as u64 >= zbuf.size) {
            return Err("stencil offset beyond the depth BO".into());
        }
        return Ok(Some((reemit::DepthTarget { va: zbuf.va, stencil_va, z_format: 3, width: zw, height: zh }, zbuf)));
    }
    Ok(None)
}

/// A draw with no colour target (depth only) or with 2 to 8: every attachment and sampled
/// view in one MEM group lease (`export_draw_targets_why`), handed back at the native point.
/// A whole-surface DB_RENDER_CONTROL clear as CP DMA fills of the depth plane (64 KiB tiles of
/// 128x128 D32) and the stencil plane (256x256 S8) ahead of everything else in the IB; a
/// uniform fill is the same in any tiling. The cache acquire after the preamble follows it.
fn depth_fills(ib: &mut Ib, d: &DrawIn, t: &reemit::DepthTarget, bo_size: u64) -> Result<(), String> {
    let Some((z, st)) = d.depth_clear else { return Ok(()) };
    let (w, h) = (t.width as u64, t.height as u64);
    let mut pre = Ib::new(false);
    if let Some(bits) = z {
        let n = w.div_ceil(128) * h.div_ceil(128) * 65536;
        let end = t.stencil_va.map_or(t.va + bo_size, |s| s);
        if t.va + n > end {
            return Err(format!("depth clear of {n} bytes past the depth plane"));
        }
        pre.dma_fill(t.va, n, bits);
    }
    if let Some(v) = st {
        let sva = t.stencil_va.ok_or("stencil clear without a stencil plane")?;
        let n = w.div_ceil(256) * h.div_ceil(256) * 65536;
        if sva + n > t.va + bo_size {
            return Err(format!("stencil clear of {n} bytes past the depth BO"));
        }
        pre.dma_fill(sva, n, u32::from_ne_bytes([v; 4]));
    }
    ib.w.splice(0..0, pre.w);
    Ok(())
}

/// Non-DCC, non-fast-clear targets only; no verify mode.
fn replace_group(m: &Mirror, d: &DrawIn) -> Result<String, String> {
    use crate::gpu::{hal, images, tiling};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    if d.depth {
        return Err("depth or stencil operation".into());
    }
    if d.targets.len() > 8 || (d.targets.is_empty() && d.depth_target.is_none()) {
        return Err("no attachment".into());
    }
    if !d.es.color_only || !d.ps.color_only {
        return Err("replacement requires read-only user/constant buffer descriptors".into());
    }
    // Each target: (slot, guest base, span, width, height, bytes a texel, host format).
    let mut want = Vec::with_capacity(d.targets.len());
    for &(i, info, attrib2, base, view) in &d.targets {
        let attrib3 = d.regs.iter().find(|r| r.0 == 0x28ee0 + 4 * i).map_or(0, |r| r.1);
        if base == 0 || view != 0 || attrib2 >> 28 != 0 || attrib3 & 0x1fff != 0 || (attrib3 >> 24) & 3 != 1 || info & (1 << 13) != 0 || info & (1 << 28) != 0 {
            return Err(format!("group target must be single-mip, single-layer colour without DCC or fast clear (INFO {info:#x} ATTRIB2 {attrib2:#x} ATTRIB3 {attrib3:#x} view {view:#x})"));
        }
        let (h, w) = ((attrib2 & 0x3fff) + 1, ((attrib2 >> 14) & 0x3fff) + 1);
        let b = bpp((info >> 2) & 0x1f).ok_or("colour format")?;
        let format = images::cb_format((info >> 2) & 0x1f, (info >> 8) & 7, (info >> 11) & 3).ok_or("host colour format")?;
        let span = tiling::layout((attrib3 >> 14) & 31, b.trailing_zeros(), w, h, 1, false).ok_or("guest colour tiling")?.size(1);
        want.push((i, base, span, w, h, b, format));
    }
    let es = stage(m, &d.es, &d.regs)?;
    let (ps, host) = stage_host(m, &d.ps, &d.regs)?;
    if host.is_some() != d.ps.host_images || (host.is_some() && d.samples.len() + d.storage.len() != d.ps.images.iter().filter(|t| t.is_some()).count()) {
        return Err("host image table: views not prepared".into());
    }
    if let Some((_, _, slots)) = host
        && (slots * 32 > 64 << 10 || d.sample_slots.iter().chain(&d.storage_slots).any(|&i| i >= slots))
    {
        return Err("host image table: slot outside the table".into());
    }
    let mut g = shadow_state(m)?;
    let sh = g.as_mut().unwrap();
    let (es_p, ps_p) = place_host(sh, d, &es, &ps, host.map(|h| (h, sh.table.va)))?;
    let mapping = crate::mem::mapping_read_for(Duration::from_micros(500)).ok_or("guest mappings busy")?;
    for &(_, base, span, ..) in &want {
        if mapping.phys_run(base, span).is_none() {
            return Err("guest colour target span is not mapped".into());
        }
    }
    let depth_request = depth_request(d, &mapping)?;
    let spans: Vec<(u64, u64)> = want.iter().map(|&(_, base, span, ..)| (base, span)).collect();
    // SAFETY: as replace_run: CP sealed or flushed the earlier Vulkan work and the mapping
    // guard excludes remaps through the handback.
    let export = |queued: Option<u64>| unsafe { images::export_draw_targets_why(&spans, &d.samples, &d.storage, depth_request, queued) };
    let lease = retry_completed(export, d.queued)
        .inspect_err(|why| {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = N.fetch_add(1, Relaxed) + 1;
            if why.contains("fast clear") && (n <= 4 || n.is_power_of_two()) {
                let pending = images::with(|im| d.samples.iter().map(|p| im.clears_pending(&[p.key()])).collect::<Vec<_>>());
                crate::info!("native gfx group refused ({n}x): {why}: targets {:?} depth {:?} samples {:?} storage {:?}; samples with pending clears {pending:?}", d.targets, d.depth_target,
                    d.samples.iter().map(|p| p.key()).collect::<Vec<_>>(), d.storage.iter().map(|p| p.key()).collect::<Vec<_>>());
            }
        })
        .map_err(|why| format!("group of {} targets: export refused: {why}{}{}", want.len(), if d.samples.is_empty() { String::new() } else { format!(" ({} sampled views)", d.samples.len()) }, if depth_request.is_some() { " (with depth)" } else { "" }))?;
    let prepare = || -> Result<_, String> {
        if lease.colors.len() != want.len() {
            return Err(format!("{} colour exports for {} targets", lease.colors.len(), want.len()));
        }
        let mut bufs = Vec::with_capacity(want.len());
        let mut targets = [None; 8];
        for (c, &(i, base, _, w, h, b, format)) in lease.colors.iter().zip(&want) {
            if c.extent != [w, h, 1] || c.mips != 1 || c.layers != 1 || c.vk_format != hal::vulkan::format(format) {
                return Err(format!("target {i} {base:#x}: exported view does not match guest {w}x{h} {format:?}"));
            }
            let host_attrib3 = c.backing.colour_attrib3().ok_or_else(|| format!("target {i}: layout {:?}", c.backing.colour_layout))?;
            if c.backing.modifier() == Some(0) && c.backing.row_pitch != (w as u64 * b).next_multiple_of(256) {
                return Err(format!("target {i}: linear row pitch {} for {w} x {b} B", c.backing.row_pitch));
            }
            let buf = import_cached(m, c.backing.id, c.backing.fd.as_raw_fd())?;
            if c.backing.offset >= buf.size || buf.va.checked_add(c.backing.offset).is_none() {
                return Err("exported colour plane is outside imported allocation".into());
            }
            targets[i as usize] = Some(ColorTarget { va: buf.va + c.backing.offset, attrib3: host_attrib3 });
            bufs.push(buf);
        }
        let sync = backend_amd::queue::ImportedSyncobj::import(&m.dev, lease.ready.0.as_raw_fd())?;
        let table_at = 0; // (one draw per submission)
        let mut sampled = table_views(m, sh, table_at, &d.sample_slots, &lease.sampled_backings, &lease.sampled_views)?;
        sampled.extend(table_views(m, sh, table_at, &d.storage_slots, &lease.storage_backings, &lease.storage_views)?);
        let depth_target = depth_import(m, d, lease.depth.as_ref())?;
        let mut ib = build_depth(sh, d, &es_p, &ps_p, &targets, depth_target.as_ref().map(|(t, _)| t))?;
        if let Some((t, zbuf)) = &depth_target {
            depth_fills(&mut ib, d, t, zbuf.size)?;
        }
        if let Some((_, zbuf)) = depth_target {
            sampled.push(zbuf);
        }
        Ok((bufs, sync, sampled, ib))
    };
    let (bufs, sync, sampled, mut ib) = match prepare() {
        Ok(v) => v,
        Err(e) => {
            // SAFETY: no native GPU commands have been submitted.
            unsafe { lease.cancel() }.map_err(|why| format!("STOP cancelling group lease: {why}"))?;
            return Err(e);
        }
    };
    let note = format!("{} {}x{}, {} targets {:?}{}, {} sampled views", if d.index.is_some() { "indexed" } else { "auto" }, d.count, d.instances.max(1), want.len(), want.iter().map(|t| t.0).collect::<Vec<_>>(), if d.depth_target.is_some() { " + depth" } else { "" }, d.samples.len());
    sh.done += 1;
    let n = sh.done as u64;
    sh.label.write(0, &[0u8; 8]);
    ib.release(sh.label.va, Some(n), false, true);
    let waits = [(sync.handle, lease.ready.1)];
    let kms: Vec<u32> = bufs.iter().map(|b| b.kms).chain(sampled.iter().map(|b| b.kms)).collect();
    let submit = match with_replacement_bo_list(m, &kms, |l| sh.q.submit(&mut ib, &waits, l)) {
        Ok(submit) => submit,
        Err(e) => {
            unsafe { lease.cancel() }.map_err(|why| format!("STOP cancelling group lease: {why}"))?;
            return Err(format!("bo list: {e}"));
        }
    };
    let submitted = (|| -> Result<(OwnedFd, u64), String> {
        let t = submit.map_err(|e| format!("STOP submit: {e:?}"))?;
        sh.code_slots.submitted();
        GFX_SUBMITTED.store(t.seq, std::sync::atomic::Ordering::Release);
        // Completion is checked after the handback, as in replace_run (`check_done`).
        let fd = sh.q.handle().export_fd().map_err(|e| format!("STOP queue syncobj: {e}"))?;
        // SAFETY: a fresh descriptor from export_fd.
        Ok((unsafe { OwnedFd::from_raw_fd(fd) }, t.seq))
    })();
    let (fd, point) = match submitted {
        Ok(done) => done,
        Err(e) => {
            // Possibly submitted: publish loss before releasing the live mapping.
            crate::gpu::exec::lose_device();
            std::mem::forget((bufs, sync, sampled, mapping));
            return Err(e);
        }
    };
    let witness = crate::gpu::flipvk::log_every().then(|| {
        want.iter().zip(&lease.colors).map(|(target, color)| (target.1, color.backing.id)).collect::<Vec<_>>()
    });
    // A lost mapping returns Err with the lease unfinished: its drop loses the device.
    if let Err(e) = lease.native_wrote(fd, point) {
        std::mem::forget((bufs, sync, sampled, mapping));
        return Err(format!("STOP group handback: {e}"));
    }
    if let Err(e) = check_done(m, sh, point, n, d.count) {
        std::mem::forget((bufs, sync, sampled, mapping));
        return Err(e);
    }
    drop((bufs, sync, sampled, mapping));
    if let Some(colors) = witness {
        for (base, backing) in colors {
            crate::info!("flipvk native handback: buffer {base:#x}, backing {backing}, queue point {point}");
        }
    }
    Ok(note)
}

/// Where a candidate's time goes before `replace`: views and surfaces, seal, buffer syncs,
/// target and depth bookkeeping, the handoff wait (logged every 4096 candidates).
pub fn note_closure(parts: [Duration; 5]) {
    static SUM: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    for (i, p) in parts.iter().enumerate() {
        SUM[i].fetch_add(p.as_nanos() as u64, Relaxed);
    }
    let n = SUM[5].fetch_add(1, Relaxed) + 1;
    if n % 4096 == 0 {
        let ms = |i: usize| SUM[i].load(Relaxed) as f64 / n as f64 / 1e6;
        crate::info!("native gfx replace: before replace over {n}: views {:.3} ms, seal {:.3} ms, buffer syncs {:.3} ms, targets and depth {:.3} ms, handoff wait {:.3} ms", ms(0), ms(1), ms(2), ms(3), ms(4));
    }
}

/// Where a replaced draw's time goes: programs and placement, export, imports and table,
/// submit and wait, handback (logged every 4096 draws).
fn note_split(parts: [Duration; 5]) {
    static SUM: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    for (i, p) in parts.iter().enumerate() {
        SUM[i].fetch_add(p.as_nanos() as u64, Relaxed);
    }
    let n = SUM[5].fetch_add(1, Relaxed) + 1;
    if n % 4096 == 0 {
        let ms = |i: usize| SUM[i].load(Relaxed) as f64 / n as f64 / 1e6;
        crate::info!("native gfx replace: split over {n} draws: programs {:.3} ms, export {:.3} ms, imports and table {:.3} ms, submit and wait {:.3} ms, handback {:.3} ms", ms(0), ms(1), ms(2), ms(3), ms(4));
    }
}

/// An export refused for work not yet complete: an overlapping sample (ordered only by
/// completed work), or a batch another executor numbered after the seal (the queued point is
/// no longer the latest). Wait for the latest batch and export once more without the point.
fn retry_completed<T>(export: impl Fn(Option<u64>) -> Result<T, &'static str>, queued: Option<u64>) -> Result<T, &'static str> {
    match export(queued) {
        Err(why @ ("sample overlap has uncompleted batch" | "translated batch not sealed or complete")) => {
            let latest = crate::gpu::exec::next_seq().saturating_sub(1);
            if queued.is_none() && crate::gpu::exec::completed_seq() >= latest {
                return Err(why);
            }
            crate::gpu::exec::wait_done(latest);
            export(None)
        }
        r => r,
    }
}

/// A replacement submission completed, without a VM fault, and wrote its end label `n`.
fn check_done(m: &Mirror, sh: &mut Shadow, seq: u64, n: u64, count: u32) -> Result<(), String> {
    if !sh.q.wait(seq, Duration::from_secs(2)).map_err(|e| format!("STOP wait: {e:?}"))? {
        return Err(format!("STOP replacement draw did not complete in 2 s ({count} indices)"));
    }
    if let Some(f) = m.dev.new_fault() {
        return Err(format!("STOP VM fault {f:?}"));
    }
    if sh.label.read_u64(0) != n {
        return Err("STOP end label missing".into());
    }
    Ok(())
}

/// The guest span of the draw's single colour target (CB_COLORn_INFO, ATTRIB2, ATTRIB3), as
/// the replacement exports it.
pub fn colour_span(d: &DrawIn) -> Option<u64> {
    if d.targets.len() != 1 {
        return None;
    }
    target_span(d, 0)
}

/// The guest span of colour target `k` of the draw (its tiled layout, one layer and level).
pub fn target_span(d: &DrawIn, k: usize) -> Option<u64> {
    let &(i, info, attrib2, ..) = d.targets.get(k)?;
    let attrib3 = d.regs.iter().find(|r| r.0 == 0x28ee0 + 4 * i).map_or(0, |r| r.1);
    let (h, w) = ((attrib2 & 0x3fff) + 1, ((attrib2 >> 14) & 0x3fff) + 1);
    let b = bpp((info >> 2) & 0x1f)?;
    Some(crate::gpu::tiling::layout((attrib3 >> 14) & 31, b.trailing_zeros(), w, h, 1, false)?.size(1))
}

/// One leased draw as native commands: checks the exported colour view against the guest
/// target, imports the colour plane, the sampled, storage and depth images (cached by export
/// id), writes their table views and builds the draw's IB (depth fills included). Shared by
/// the single-draw replacement and a Composite piece (any `DrawLease`).
#[allow(clippy::too_many_arguments)]
/// The leased images one draw is encoded from: a single draw's `DrawLease`, or one draw's
/// plan in a Composite piece lease (`NativeDrawImagePlan`, one colour target).
pub(crate) struct DrawImages<'a> {
    pub backing: &'a crate::gpu::vk::image_export::Backing,
    pub vk_format: ash::vk::Format,
    pub extent: [u32; 3],
    pub mips: u32,
    pub layers: u32,
    pub sampled_backings: &'a [crate::gpu::vk::image_export::SampledBacking],
    pub sampled_views: &'a [crate::gpu::images::NativeSampledView],
    pub storage_backings: &'a [crate::gpu::vk::image_export::SampledBacking],
    pub storage_views: &'a [crate::gpu::images::NativeSampledView],
    pub depth: Option<&'a crate::gpu::images::NativeDepthExport>,
}

impl<'a> DrawImages<'a> {
    fn of_lease(l: &'a crate::gpu::images::DrawLease) -> Self {
        Self { backing: &l.backing, vk_format: l.vk_format, extent: l.extent, mips: l.mips, layers: l.layers,
            sampled_backings: &l.sampled_backings, sampled_views: &l.sampled_views, storage_backings: &l.storage_backings,
            storage_views: &l.storage_views, depth: l.depth.as_ref() }
    }

    pub(crate) fn of_plan(p: &'a crate::gpu::images::NativeDrawImagePlan) -> Option<Self> {
        let [c] = p.colors.as_slice() else { return None };
        Some(Self { backing: &c.backing, vk_format: c.vk_format, extent: c.extent, mips: c.mips, layers: c.layers,
            sampled_backings: &p.sampled_backings, sampled_views: &p.sampled_views, storage_backings: &p.storage_backings,
            storage_views: &p.storage_views, depth: p.depth.as_ref() })
    }
}

/// Where encode_draw's time goes: colour import, table views (sampled and storage), depth
/// import, IB (state and draw), logged every 4096 draws.
fn note_programs(parts: [Duration; 4]) {
    static SUM: Mutex<([Duration; 4], u64)> = Mutex::new(([Duration::ZERO; 4], 0));
    let mut g = SUM.lock();
    for (a, b) in g.0.iter_mut().zip(parts) {
        *a += b;
    }
    g.1 += 1;
    if g.1 % 4096 == 0 {
        let n = g.1 as f64;
        let ms = |d: Duration| d.as_secs_f64() * 1e3 / n;
        crate::info!("native gfx programs over {} draws: ES stage {:.3} ms, PS stage {:.3} ms, shadow lock {:.3} ms, place {:.3} ms", g.1, ms(g.0[0]), ms(g.0[1]), ms(g.0[2]), ms(g.0[3]));
    }
}

fn note_encode(parts: [Duration; 4]) {
    static SUM: Mutex<([Duration; 4], u64)> = Mutex::new(([Duration::ZERO; 4], 0));
    let mut g = SUM.lock();
    for (a, b) in g.0.iter_mut().zip(parts) {
        *a += b;
    }
    g.1 += 1;
    if g.1 % 4096 == 0 {
        let n = g.1 as f64;
        let ms = |d: Duration| d.as_secs_f64() * 1e3 / n;
        crate::info!("native gfx encode over {} draws: colour import {:.3} ms, table views {:.3} ms, depth import {:.3} ms, IB {:.3} ms", g.1, ms(g.0[0]), ms(g.0[1]), ms(g.0[2]), ms(g.0[3]));
    }
}

fn encode_draw(m: &Mirror, sh: &Shadow, d: &DrawIn, lease: &DrawImages<'_>, table_at: u64, i: u32, format: crate::gpu::hal::Format, b: u64, es_p: &Program, ps_p: &Program) -> Result<(Arc<backend_amd::queue::ImportedBuf>, Vec<Arc<backend_amd::queue::ImportedBuf>>, Ib, u32), String> {
    use crate::gpu::hal;
    use std::os::fd::AsRawFd;
    let &(_, _, attrib2, ..) = d.targets.iter().find(|t| t.0 == i).ok_or("target slot")?;
    let (h, w) = ((attrib2 & 0x3fff) + 1, ((attrib2 >> 14) & 0x3fff) + 1);
    if lease.extent != [w, h, 1] || lease.mips != 1 || lease.layers != 1
        || lease.vk_format != hal::vulkan::format(format)
    {
        return Err(format!("target {i}: exported view does not match guest {w}x{h} {format:?}"));
    }
    let host_attrib3 = lease.backing.colour_attrib3().ok_or_else(|| format!("target {i}: layout {:?}", lease.backing.colour_layout))?;
    if lease.backing.modifier() == Some(0) && lease.backing.row_pitch != (w as u64 * b).next_multiple_of(256) {
        return Err(format!("target {i}: linear row pitch {} for {w} x {b} B", lease.backing.row_pitch));
    }
    let e0 = Instant::now();
    let buf = import_cached(m, lease.backing.id, lease.backing.fd.as_raw_fd())?;
    if lease.backing.offset >= buf.size || buf.va.checked_add(lease.backing.offset).is_none() {
        return Err("exported colour plane is outside imported allocation".into());
    }
    let e1 = Instant::now();
    let mut sampled = table_views(m, sh, table_at, &d.sample_slots, &lease.sampled_backings, &lease.sampled_views)?;
    sampled.extend(table_views(m, sh, table_at, &d.storage_slots, &lease.storage_backings, &lease.storage_views)?);
    // Depth: RADV's OPAQUE_FD depth image, plain 64KB_Z_X (the BO's own tiling metadata
    // says so) with no stencil plane, at the guest's size.
    let e2 = Instant::now();
    let depth_target = depth_import(m, d, lease.depth)?;
    let e3 = Instant::now();
    let mut targets = [None; 8];
    targets[i as usize] = Some(ColorTarget { va: buf.va + lease.backing.offset, attrib3: host_attrib3 });
    let mut ib = build_depth(sh, d, es_p, ps_p, &targets, depth_target.as_ref().map(|(t, _)| t))?;
    note_encode([e1 - e0, e2 - e1, e3 - e2, e3.elapsed()]);
    if let Some((t, zbuf)) = &depth_target {
        depth_fills(&mut ib, d, t, zbuf.size)?;
    }
    if let Some((_, zbuf)) = depth_target {
        sampled.push(zbuf); // (kept, listed and released with the sampled imports)
    }
    Ok((buf, sampled, ib, host_attrib3))
}

/// The single colour target a replaced draw writes, after the class checks (one mip and
/// layer, no fast clear, DCC only behind DS_NATIVE_GFX_DCC with idle metadata, read-only
/// buffer descriptors): slot, base, guest span, host format, bytes per pixel, and the
/// target registers (INFO, ATTRIB2, ATTRIB3).
struct SingleTarget {
    i: u32,
    base: u64,
    span: u64,
    format: crate::gpu::hal::Format,
    b: u64,
    w: u32,
    h: u32,
}

fn single_target(d: &DrawIn) -> Result<SingleTarget, String> {
    use crate::gpu::{images, tiling};
    if d.depth {
        return Err("depth or stencil operation".into());
    }
    let &[(i, info, attrib2, base, view)] = d.targets.as_slice() else {
        return Err("replacement requires one colour target".into());
    };
    let attrib3 = d.regs.iter().find(|r| r.0 == 0x28ee0 + 4 * i).map_or(0, |r| r.1);
    // DCC_ENABLE without FAST_CLEAR: the host image holds the colour itself and the translated
    // path only claims pending fast clears on the metadata, which the caller found idle.
    // Behind DS_NATIVE_GFX_DCC=1 until a byte compare against the translated target (R2 21:00Z).
    static DCC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let dcc_on = *DCC.get_or_init(|| std::env::var("DS_NATIVE_GFX_DCC").ok().as_deref() == Some("1"));
    let dcc_ok = dcc_on && info & (1 << 28) != 0 && d.dcc_meta != 0 && d.meta_idle;
    if info & (1 << 28) != 0 && !dcc_ok && base != 0 && view == 0 && attrib2 >> 28 == 0 && attrib3 & 0x1fff == 0 && (attrib3 >> 24) & 3 == 1 && info & (1 << 13) == 0 {
        let why = if !dcc_on { "DCC target (DS_NATIVE_GFX_DCC off)" } else if d.dcc_meta == 0 { "DCC target without metadata address" } else { "DCC target with pending metadata clear" };
        return Err(format!("{why} (INFO {info:#x})"));
    }
    if base == 0 || view != 0 || attrib2 >> 28 != 0 || attrib3 & 0x1fff != 0 || (attrib3 >> 24) & 3 != 1
        || info & (1 << 13) != 0 || (info & (1 << 28) != 0 && !dcc_ok)
    {
        return Err(format!("replacement target must be single-mip, single-layer, non-DCC colour without fast clear (INFO {info:#x} ATTRIB2 {attrib2:#x} ATTRIB3 {attrib3:#x} view {view:#x})"));
    }
    if !d.es.color_only || !d.ps.color_only {
        return Err("replacement requires read-only user/constant buffer descriptors".into());
    }
    let (h, w) = ((attrib2 & 0x3fff) + 1, ((attrib2 >> 14) & 0x3fff) + 1);
    let b = bpp((info >> 2) & 0x1f).ok_or("colour format")?;
    let format = images::cb_format((info >> 2) & 0x1f, (info >> 8) & 7, (info >> 11) & 3).ok_or("host colour format")?;
    let sw = (attrib3 >> 14) & 31;
    let span = tiling::layout(sw, b.trailing_zeros(), w, h, 1, false).ok_or("guest colour tiling")?.size(1);
    let _ = sw;
    Ok(SingleTarget { i, base, span, format, b, w, h })
}

/// Capture the raw exported display allocation after one selected native draw.
fn display_readback_label() -> Option<u64> {
    static LABEL: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LABEL.get_or_init(|| std::env::var("DS_NATIVE_DISPLAY_READBACK_LABEL").ok()?.parse().ok())
}

fn replace_run(m: &Mirror, d: &DrawIn) -> Result<String, String> {
    use crate::gpu::images;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    let SingleTarget { i, base, span, format, b, .. } = single_target(d)?;
    let tp0 = Instant::now();
    let es = stage(m, &d.es, &d.regs)?;
    let tq1 = Instant::now();
    let (ps, host) = stage_host(m, &d.ps, &d.regs)?;
    let tq2 = Instant::now();
    if host.is_some() != d.ps.host_images || (host.is_some() && d.samples.len() + d.storage.len() != d.ps.images.iter().filter(|t| t.is_some()).count()) {
        return Err("host image table: views not prepared".into());
    }
    if let Some((_, _, slots)) = host
        && (slots * 32 > 64 << 10 || d.sample_slots.iter().chain(&d.storage_slots).any(|&i| i >= slots))
    {
        return Err("host image table: slot outside the table".into());
    }
    let mut g = shadow_state(m)?;
    let sh = g.as_mut().unwrap();
    let tq3 = Instant::now();
    let (es_p, ps_p) = place_host(sh, d, &es, &ps, host.map(|h| (h, sh.table.va)))?;
    note_programs([tq1 - tp0, tq2 - tq1, tq3 - tq2, tq3.elapsed()]);

    // Hold the guest mapping stable through the native completion and external
    // acquire. A mapping still busy after a short bounded wait (which cannot deadlock against a
    // holder waiting on this thread) means this draw stays on Vulkan.
    let mapping = crate::mem::mapping_read_for(Duration::from_micros(500)).ok_or("guest mappings busy")?;
    if mapping.phys_run(base, span).is_none() {
        return Err("guest colour target span is not mapped".into());
    }
    // SAFETY: CP sealed and flushed earlier Vulkan work, async work is refused
    // by export, and this guard prevents guest remapping through handback.
    // A depth target: its complete guest span, under the same mapping exclusion.
    let depth_request = depth_request(d, &mapping)?;
    // The colour target, every sampled view and the depth target in one lease.
    let tp1 = Instant::now();
    // The exact attachment the translated lookup selected (prepared before the seal), else
    // the image at the base, which fails when several cached images start there.
    let export = |queued: Option<u64>| unsafe {
        match (d.colour_target, queued) {
            (Some(t), q) if t.guest_range().0 == base => images::export_draw_exact_why(t, &d.samples, &d.storage, depth_request, q),
            (_, Some(point)) => images::export_draw_with_storage_queued_why(base, span, &d.samples, &d.storage, depth_request, point),
            (_, None) => images::export_draw_with_storage_why(base, span, &d.samples, &d.storage, depth_request),
        }
    };
    // An overlapping sample is ordered only by completed work: wait for the sealed batch and
    // export again without the queued point.
    let lease = retry_completed(export, d.queued).map_err(|why| format!("target {i} {base:#x}: export refused: {why}{}{}", if d.samples.is_empty() { String::new() } else { format!(" ({} sampled views)", d.samples.len()) }, if depth_request.is_some() { " (with depth)" } else { "" }))?;
    let prepare = || -> Result<_, String> {
        let (buf, sampled, ib, host_attrib3) = encode_draw(m, sh, d, &DrawImages::of_lease(&lease), 0, i, format, b, &es_p, &ps_p)?;
        let sync = backend_amd::queue::ImportedSyncobj::import(&m.dev, lease.ready.0.as_raw_fd())?;
        Ok((buf, sync, sampled, ib, host_attrib3))
    };
    let tp2 = Instant::now();
    let (buf, sync, sampled, mut ib, host_attrib3) = match prepare() {
        Ok(v) => v,
        Err(e) => {
            // SAFETY: no native GPU commands have been submitted.
            unsafe { lease.cancel() }.map_err(|why| format!("STOP cancelling colour lease: {why}"))?;
            return Err(e);
        }
    };
    let note = format!("{} {}x{}, target {i} {base:#x} modifier {:?} attrib3 {host_attrib3:#x}, {} sampled views", if d.index.is_some() { "indexed" } else { "auto" }, d.count, d.instances.max(1), lease.backing.modifier(), d.samples.len());
    // Verify: save the image ahead of the draw (CP_SYNC holds the draw until the copy is done).
    let plane = (lease.backing.offset, buf.size - lease.backing.offset);
    let verify = verify_n() > 0 && {
        let mut g = VERIFIED.lock();
        let c = g.get_or_insert_with(Default::default).entry((d.es.launch.code_base, d.ps.launch.code_base, base)).or_insert(0);
        *c += 1;
        let k = verify_every();
        *c % k == 0 && *c / k <= verify_n()
    };
    let scratch = if verify {
        let mk = || GpuBuf::new(&m.dev, plane.1.next_multiple_of(1 << 16), false, false);
        match (mk(), mk()) {
            (Ok(a), Ok(b)) => Some((a, b)),
            _ => None,
        }
    } else {
        None
    };
    if let Some((save, _)) = &scratch {
        let mut pre = Ib::new(false);
        pre.dma_copy(buf.va + plane.0, save.va, plane.1);
        if verify_fill() {
            pre.dma_fill(buf.va + plane.0, plane.1 & !3, FILL);
        }
        ib.w.splice(0..0, pre.w);
    }
    sh.done += 1;
    let n = sh.done as u64;
    let readback = if !verify && display_readback_label() == Some(n) {
        let bytes = lease.backing.size.min(buf.size).saturating_sub(plane.0);
        // A single plain packed 10-bit colour plane. Leave all other shapes
        // and non-exportable layouts on the normal draw path.
        if format == crate::gpu::hal::Format::A2B10G10R10_UNORM_PACK32
            && lease.backing.modifier().is_some()
            && bytes != 0 && bytes <= 64 << 20 && (bytes | plane.0) & 3 == 0
        {
            match GpuBuf::new(&m.dev, bytes.next_multiple_of(1 << 16), false, false) {
                Ok(staging) => Some((staging, bytes, lease.backing.modifier(), lease.backing.row_pitch, lease.extent)),
                Err(error) => {
                    crate::warn!("flipvk native readback allocation for label {n}: {error}");
                    None
                }
            }
        } else {
            crate::warn!("flipvk native readback label {n}: unsupported display plane");
            None
        }
    } else {
        None
    };
    sh.label.write(0, &[0u8; 8]);
    ib.release(sh.label.va, Some(n), false, true);
    let waits = [(sync.handle, lease.ready.1)];
    // Mapping exclusion extends through completion, so no release can sample
    // the GFX ticket until it is published below.
    let kms: Vec<u32> = std::iter::once(buf.kms).chain(sampled.iter().map(|b| b.kms)).collect();
    let submit = match with_replacement_bo_list(m, &kms, |l| sh.q.submit(&mut ib, &waits, l)) {
        Ok(submit) => submit,
        Err(e) => {
            // BO list creation failed before the submit callback.
            unsafe { lease.cancel() }.map_err(|why| format!("STOP cancelling colour lease: {why}"))?;
            return Err(format!("bo list: {e}"));
        }
    };
    let tp3 = Instant::now();
    let submitted = (|| -> Result<(OwnedFd, u64, bool), String> {
        let t = submit.map_err(|e| format!("STOP submit: {e:?}"))?;
        sh.code_slots.submitted();
        GFX_SUBMITTED.store(t.seq, std::sync::atomic::Ordering::Release);
        let mut seq = t.seq;
        // The handback's acquire waits for this point on the GPU and for its own fence on the
        // CPU; completion, faults and the end label are checked after it (`check_done`).
        // Verify reads back first, so it waits here.
        if let Some((save, native)) = &scratch {
            check_done(m, sh, t.seq, n, d.count)?;
            // Verify: keep the native result and put the image back as it was.
            let mut post = Ib::new(false);
            post.dma_copy(buf.va + plane.0, native.va, plane.1);
            if verify_fill() {
                post.dma_fill(buf.va + plane.0, plane.1 & !3, FILL);
            } else {
                post.dma_copy(save.va, buf.va + plane.0, plane.1);
            }
            sh.done += 1;
            let n2 = sh.done as u64;
            post.release(sh.label.va, Some(n2), false, true);
            let t2 = m.vm.with_bo_list_plus(&[buf.kms], || {}, |l| sh.q.submit(&mut post, &[], l)).map_err(|e| format!("STOP verify bo list: {e}"))?.map_err(|e| format!("STOP verify submit: {e:?}"))?;
            if !sh.q.wait(t2.seq, Duration::from_secs(2)).map_err(|e| format!("STOP verify wait: {e:?}"))? || sh.label.read_u64(0) != n2 {
                return Err("STOP verify restore did not complete".into());
            }
            seq = t2.seq;
        }
        let mut readback_done = false;
        if let Some((staging, bytes, ..)) = &readback {
            // Finish the colour draw and its cache write-back before CP DMA
            // reads the same leased buffer. The DMA never writes the source.
            check_done(m, sh, t.seq, n, d.count)?;
            let mut copy = Ib::new(false);
            copy.dma_copy(buf.va + plane.0, staging.va, *bytes);
            let copy_label = n + 1;
            copy.release(sh.label.va, Some(copy_label), false, true);
            match with_replacement_bo_list(m, &[buf.kms], |list| sh.q.submit(&mut copy, &[], list)) {
                Ok(result) => {
                    let copied = result.map_err(|error| format!("STOP display readback submit: {error:?}"))?;
                    sh.done += 1;
                    seq = copied.seq;
                    GFX_SUBMITTED.store(seq, std::sync::atomic::Ordering::Release);
                    check_done(m, sh, seq, copy_label, d.count)?;
                    readback_done = true;
                }
                Err(error) => crate::warn!("flipvk native readback label {n}: {error}"),
            }
        }
        let fd = sh.q.handle().export_fd().map_err(|e| format!("STOP queue syncobj: {e}"))?;
        Ok((unsafe { OwnedFd::from_raw_fd(fd) }, seq, readback_done))
    })();
    let (fd, point, readback_done) = match submitted {
        Ok(done) => done,
        Err(e) => {
            // The submission may have reached the kernel. Publish loss first.
            crate::gpu::exec::lose_device();
            std::mem::forget((buf, sync, sampled, mapping, readback));
            return Err(e);
        }
    };
    let tp4 = Instant::now();
    let backing = lease.backing.id;
    let outcome = match images::native_wrote(lease, fd, point) {
        Ok(o) => o,
        Err(e) => {
            std::mem::forget((buf, sync, sampled, mapping));
            return Err(format!("STOP handback: {e}"));
        }
    };
    if let Err(e) = check_done(m, sh, point, sh.done as u64, d.count) {
        std::mem::forget((buf, sync, sampled, mapping));
        return Err(e);
    }
    note_split([tp1 - tp0, tp2 - tp1, tp3 - tp2, tp4 - tp3, tp4.elapsed()]);
    if outcome != images::NativeWriteOutcome::Current {
        crate::gpu::exec::lose_device();
        return Err("STOP colour target remapped within guarded handoff".into());
    }
    drop((buf, sync, sampled, mapping));
    if scratch.is_none() && crate::gpu::flipvk::log_every() {
        crate::info!("flipvk native handback: buffer {base:#x}, backing {backing}, queue point {point}, draw label {n}");
    }
    drop(g);
    if readback_done {
        if let Some((staging, bytes, modifier, row_pitch, extent)) = readback {
            if let Some(run) = crate::run_dir() {
                let path = run.join(format!("native-display-{n}.raw"));
                // The copy label and queue point both completed above.
                let raw = unsafe { std::slice::from_raw_parts(staging.cpu, bytes as usize) };
                match std::fs::write(&path, raw) {
                    Ok(()) => crate::info!("flipvk native readback: buffer {base:#x}, backing {backing}, queue point {point}, draw label {n}, offset {:#x}, {bytes} bytes, modifier {modifier:?}, row pitch {row_pitch}, extent {extent:?}: {}", plane.0, path.display()),
                    Err(error) => crate::warn!("flipvk native readback label {n}: {error}"),
                }
            }
        }
    }
    if let Some((save, native)) = scratch {
        let len = plane.1 as usize;
        let native_bytes = unsafe { std::slice::from_raw_parts(native.cpu, len) };
        let changed = if verify_fill() {
            native_bytes.chunks(4).filter(|w| *w != FILL.to_le_bytes()).count() * 4
        } else {
            unsafe { std::slice::from_raw_parts(save.cpu, len) }.iter().zip(native_bytes).filter(|(a, b)| a != b).count()
        };
        let note = format!("{note}, the draw changed {changed} bytes");
        *PENDING_VERIFY.lock() = Some(Verify { base, span, plane, native, save, note: note.clone() });
    }
    Ok(note)
}

/// Imports a submitted piece's draws reference, kept until its queue point completed.
struct PieceResources {
    _imports: Vec<Arc<backend_amd::queue::ImportedBuf>>,
    _sync: backend_amd::queue::ImportedSyncobj,
    _verification: Option<Arc<PieceVerification>>,
}
static PIECE_KEEP: Mutex<Vec<(u64, PieceResources)>> = Mutex::new(Vec::new());

#[derive(Clone, Copy)]
struct PieceColourRows {
    bytes: usize,
    pitch: usize,
    row_bytes: usize,
    height: usize,
}

impl PieceColourRows {
    fn new(row_bytes: u64, pitch: u64, height: u32, available: u64) -> Option<Self> {
        let bytes = pitch.checked_mul(u64::from(height.checked_sub(1)?))?.checked_add(row_bytes)?;
        if row_bytes == 0 || row_bytes % 4 != 0 || pitch % 4 != 0 || row_bytes > pitch
            || bytes > available || bytes > (64 << 20) {
            return None;
        }
        Some(Self { bytes: bytes as usize, pitch: usize::try_from(pitch).ok()?, row_bytes: row_bytes as usize, height: height as usize })
    }

    fn compare(self, original: &[u8], native: &[u8], translated: &[u8]) -> Result<PieceComparison, String> {
        let bytes = self.row_bytes * self.height;
        if original.len() != self.bytes || native.len() != self.bytes || translated.len() != bytes {
            return Err("graphics piece comparison length changed".into());
        }
        let mut result = PieceComparison { bytes, differing: 0, changed: 0, first_difference: None };
        for y in 0..self.height {
            let physical = y * self.pitch;
            let typed = y * self.row_bytes;
            for x in 0..self.row_bytes {
                let value = native[physical + x];
                result.changed += usize::from(value != original[physical + x]);
                if value != translated[typed + x] {
                    result.differing += 1;
                    result.first_difference.get_or_insert(typed + x);
                }
            }
        }
        Ok(result)
    }
}

pub(crate) struct PieceComparison {
    pub(crate) bytes: usize,
    pub(crate) differing: usize,
    pub(crate) changed: usize,
    pub(crate) first_difference: Option<usize>,
}

pub(crate) struct PieceVerification {
    rows: PieceColourRows,
    original: GpuBuf,
    native: GpuBuf,
}

impl PieceVerification {
    /// # Safety
    /// The physical piece and its acquire must have completed before reading these BOs.
    pub(crate) unsafe fn compare(&self, translated: &[u8]) -> Result<PieceComparison, String> {
        let (original, native) = unsafe {
            (std::slice::from_raw_parts(self.original.cpu, self.rows.bytes),
             std::slice::from_raw_parts(self.native.cpu, self.rows.bytes))
        };
        self.rows.compare(original, native, translated)
    }
}

/// Flush colour writes before the next draw or a DMA snapshot reads them.
fn piece_colour_barrier(sh: &mut Shadow, ib: &mut Ib) {
    sh.done += 1;
    let n = sh.done as u64;
    ib.release(sh.label.va + 8, Some(n), false, true);
    ib.wait_mem(sh.label.va + 8, n as u32, 0xffff_ffff, backend_amd::pm4::Cmp::Equal);
    ib.acquire_inv();
}

#[cfg(test)]
mod piece_verification_tests {
    use super::PieceColourRows;

    #[test]
    fn typed_piece_compare_ignores_pitch_padding_and_checks_last_texel() {
        let rows = PieceColourRows::new(4, 8, 2, 12).unwrap();
        let original = [0; 12];
        let native = [1, 2, 3, 4, 10, 20, 30, 40, 5, 6, 7, 8];
        let mut translated = [1, 2, 3, 4, 5, 6, 7, 8];
        let same = rows.compare(&original, &native, &translated).unwrap();
        assert_eq!((same.bytes, same.changed, same.differing), (8, 8, 0));
        translated[7] = 9;
        let different = rows.compare(&original, &native, &translated).unwrap();
        assert_eq!((different.differing, different.first_difference), (1, Some(7)));
        assert!(rows.compare(&original, &native, &translated[..7]).is_err());
        assert!(PieceColourRows::new(4, 8, 2, 11).is_none());
        assert!(PieceColourRows::new(4, 8, 0, 12).is_none());
    }
}

/// A Composite piece's draws (each with its leased images, `DrawImages::of_plan`) as one
/// native submission, in two steps (`encode_piece`, then `PieceIb::submit`):
///   - per draw: the single-target checks, its programs staged and placed in a free piece
///     region (code and host image table), its imports, and its IB, with a bottom-of-pipe
///     wait between draws (a later draw may sample what an earlier one wrote);
///   - between the steps the caller makes the piece lease's GPU-side release, once every
///     draw's preflight succeeded (dropping the `PieceIb` before that submits nothing);
///   - `submit` makes one submission waiting on it.
/// Nothing waits for completion; the imports stay referenced until the point completed.
pub(crate) struct PieceIb {
    access: Option<backend_amd::vm::kernel::AccessBoList>,
    g: parking_lot::MutexGuard<'static, Option<Shadow>>,
    ib: Ib,
    keep: Vec<Arc<backend_amd::queue::ImportedBuf>>,
    used: Vec<usize>,
    verification: Option<Arc<PieceVerification>>,
}

pub(crate) fn encode_piece(draws: &[(&DrawIn, DrawImages<'_>)], mut verify_count: Option<&mut u64>,
    reads: &[(u64, u64)], mapping: &crate::mem::MappingRead,
) -> Result<PieceIb, String> {
    let Some(Some(m)) = MIRROR.get() else { return Err("no native VM mirror".into()) };
    if draws.is_empty() || draws.len() as u64 > PIECE_DRAWS {
        return Err(format!("piece of {} draws (at most {PIECE_DRAWS})", draws.len()));
    }
    let mut g = shadow_state(m)?;
    if crate::gpu::exec::DEVICE_LOST.load(std::sync::atomic::Ordering::Acquire) {
        return Err("STOP piece encoder after device loss".into());
    }
    if g.as_ref().unwrap().gfx12 {
        if !crate::gpu::native_gfx::title_piece_enabled() {
            return Err("GFX12 title graphics pieces are disabled".into());
        }
        return gfx12_piece::encode(m, g, draws, reads, mapping);
    }
    let sh = g.as_mut().unwrap();
    if sh.piece_code.is_none() {
        let code = GpuBuf::shader_data(&m.dev, PIECE_CODE * PIECE_DRAWS, true)?;
        // SPI_SHADER_PGM_HI comes from the preamble's code window (the fixed slots' buffer).
        if code.va >> 40 != sh.code.va >> 40 {
            return Err("piece code outside the programs' 1 TiB window".into());
        }
        sh.piece_code = Some(code);
    }
    let done = sh.q.completed();
    PIECE_KEEP.lock().retain(|(seq, ..)| *seq > done);
    let mut ib = Ib::new(false);
    ib.acquire_inv(); // the piece code and tables the CPU just wrote
    let mut keep = Vec::new();
    let mut used = Vec::with_capacity(draws.len());
    let mut verification = None;
    for (k, (d, images)) in draws.iter().enumerate() {
        if d.depth {
            return Err(format!("piece draw {k}: depth or stencil operation"));
        }
        let t = single_target(d).map_err(|e| format!("piece draw {k}: {e}"))?;
        // A free region: its last piece completed (normally long since).
        let r = sh.piece_next;
        sh.piece_next = (r + 1) % PIECE_DRAWS as usize;
        if sh.piece_seq[r] > done && !sh.q.wait(sh.piece_seq[r], Duration::from_secs(2)).map_err(|e| format!("STOP piece region wait: {e:?}"))? {
            return Err("STOP piece region still busy after 2 s".into());
        }
        used.push(r);
        let table_at = r as u64 * TABLE_BYTES;
        let es = stage(m, &d.es, &d.regs)?;
        let (ps, host) = stage_host(m, &d.ps, &d.regs)?;
        if host.is_some() != d.ps.host_images || (host.is_some() && d.samples.len() + d.storage.len() != d.ps.images.iter().filter(|t| t.is_some()).count()) {
            return Err(format!("piece draw {k}: host image table views not prepared"));
        }
        if let Some((_, _, slots)) = host
            && (slots as u64 * 32 > TABLE_BYTES || d.sample_slots.iter().chain(&d.storage_slots).any(|&i| i >= slots))
        {
            return Err(format!("piece draw {k}: host image table slot outside the table"));
        }
        let (es_p, ps_p) = place_at(sh, d, &es, &ps, host.map(|h| (h, sh.table.va + table_at)), Some(r))?;
        let (buf, sampled, draw_ib, _) = encode_draw(m, sh, d, images, table_at, t.i, t.format, t.b, &es_p, &ps_p).map_err(|e| format!("piece draw {k}: {e}"))?;
        if k > 0 {
            piece_colour_barrier(sh, &mut ib);
        }
        let address = buf.va + images.backing.offset;
        if draws.len() == 1
            && let Some(count) = verify_count.as_deref_mut()
            && images.backing.modifier() == Some(0)
            && images.backing.offset % 4 == 0
            && t.format == crate::gpu::hal::Format::R16G16B16A16_SFLOAT
            && let Some(rows) = PieceColourRows::new(u64::from(t.w) * t.b, images.backing.row_pitch, t.h,
                images.backing.size.min(buf.size).saturating_sub(images.backing.offset))
        {
            let interval = super::verify_sampling::interval();
            if interval != 0 {
                let next = count.wrapping_add(1);
                if next == 1 || next % interval == 0 {
                    let original = GpuBuf::new(&m.dev, rows.bytes as u64, false, false)?;
                    let native = GpuBuf::new(&m.dev, rows.bytes as u64, false, false)?;
                    ib.dma_copy(address, original.va, rows.bytes as u64);
                    verification = Some(Arc::new(PieceVerification { rows, original, native }));
                }
                *count = next;
            }
        }
        ib.w.extend_from_slice(&draw_ib.w);
        if let Some(v) = &verification {
            piece_colour_barrier(sh, &mut ib);
            ib.dma_copy(address, v.native.va, v.rows.bytes as u64);
            ib.dma_copy(v.original.va, address, v.rows.bytes as u64);
        }
        keep.push(buf);
        keep.extend(sampled);
    }
    sh.done += 1;
    let n = sh.done as u64;
    ib.release(sh.label.va, Some(n), false, true);
    Ok(PieceIb { g, ib, keep, used, verification, access: None })
}

pub(crate) struct PieceSubmission {
    pub(crate) point: u64,
    pub(crate) timeline: std::os::fd::OwnedFd,
    pub(crate) verification: Option<Arc<PieceVerification>>,
}

impl PieceIb {
    /// Submits the piece, waiting GPU-side on the lease's release (`fd`, `point`). Returns the
    /// queue point and the queue's timeline fd (for the handback acquire).
    pub(crate) fn submit(self, fd: std::os::fd::OwnedFd, point: u64) -> Result<PieceSubmission, String> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    let Some(Some(m)) = MIRROR.get() else { return Err("no native VM mirror".into()) };
    let PieceIb { mut g, mut ib, keep, used, verification, access } = self;
    let sh = g.as_mut().unwrap();
    let sync = backend_amd::queue::ImportedSyncobj::import(&m.dev, fd.as_raw_fd())?;
    let waits = [(sync.handle, point)];
    let kms: Vec<u32> = keep.iter().map(|b| b.kms).collect();
    let submitted = if let Some(access) = access {
        m.vm.with_prepared_access_bo_list(&access, || {}, |l| sh.q.submit(&mut ib, &waits, l))
    } else {
        m.vm.with_bo_list_plus(&kms, || {}, |l| sh.q.submit(&mut ib, &waits, l))
            .map_err(|e| format!("piece bo list: {e}"))?
    };
    let t = match submitted {
        Ok(ticket) => ticket,
        Err(error) => {
            // The ioctl may have accepted work. Keep the imports and wait
            // syncobj alive until the caller's terminal device teardown.
            std::mem::forget((keep, sync, verification));
            // Stop while the shadow lock still excludes reuse of the code
            // regions whose queue point may never be returned by the ioctl.
            crate::gpu::exec::lose_device();
            return Err(format!("piece submit: {error:?}"));
        }
    };
    sh.code_slots.submitted();
    for r in used {
        sh.piece_seq[r] = t.seq;
    }
    PIECE_KEEP.lock().push((t.seq, PieceResources { _imports: keep, _sync: sync, _verification: verification.clone() }));
    let qfd = sh.q.handle().export_fd().map_err(|e| format!("STOP queue syncobj: {e}"))?;
    Ok(PieceSubmission { point: t.seq, timeline: unsafe { OwnedFd::from_raw_fd(qfd) }, verification })
    }
}
