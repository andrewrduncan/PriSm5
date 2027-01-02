//! gfx10 PM4 command processor.
//!
//! Executes command buffers submitted through libSceAgcDriver on a GPU queue
//! thread: register state (context, SH, uconfig), control flow (indirect
//! buffers, COND_EXEC, REWIND, the Agc branch), synchronisation (WAIT_REG_MEM,
//! RELEASE_MEM labels and end-of-pipe interrupts), memory packets (WRITE_DATA,
//! COPY_DATA, DMA_DATA), flips and the private Agc packets
//! (`hle::libs::agc_cmd`).
//!
//! With `DS_GPU=1`, dispatches run on Vulkan (`exec`); the recorded GPU work
//! is completed before any packet that touches memory or synchronizes, so
//! labels and CPU/GPU synchronisation stay ordered as on hardware. Draws are
//! decoded and counted but not rendered yet.

use guest_gpu::opcodes::{DS_MAGIC, op, pop};
use guest_gpu::pm4::{compare, Framing, Header};
use guest_gpu::ir::{self, Control, ContextStack, Dispatch, Draw, Frame, Marker, Memory, Node, Op, State, Sync as IrSync};
use guest_gpu::registers::{Bank, ControlState, Registers};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

mod worklists;

pub const CTX_BASE: u32 = 0x28000;
pub const SH_BASE: u32 = 0xB000;
pub const UC_BASE: u32 = 0x30000;
pub(super) const CTX_DWORDS: usize = 0x2000;
pub(super) const SH_DWORDS: usize = 0x400;
pub(super) const UC_DWORDS: usize = 0x4000;

pub static DRAWS: AtomicU64 = AtomicU64::new(0);
pub static DISPATCHES: AtomicU64 = AtomicU64::new(0);
/// Indirect dispatches whose sizes the CPU read absurd once this queue's writers completed:
/// skipped (`exec::clamp_indirect` makes the same of such sizes the GPU reads).
pub static ABSURD_SKIPPED: AtomicU64 = AtomicU64::new(0);
pub static PACKETS: AtomicU64 = AtomicU64::new(0);
/// GPU completions waited for, by the PM4 opcode that required them.
pub static SYNC_BY_OPCODE: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];

/// COND_EXEC with `tune cond_narrow` and work of its queue outstanding: [its word written by
/// none of it: no wait, waited for the work that writes the word].
pub static COND_NARROW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// DMA_DATA the title orders after earlier GPU work (`Cp::gpu_dma`): fills with an immediate
/// dword [recorded for the GPU, refused there: the CPU's after that work], then copies so.
pub static DMA_ORDERED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Status line: `COND_NARROW` and `DMA_ORDERED`.
pub fn cond_narrow_line() -> String {
    let c = COND_NARROW.each_ref().map(|c| c.load(Ordering::Relaxed));
    let d = DMA_ORDERED.each_ref().map(|c| c.load(Ordering::Relaxed));
    if c[0] + c[1] + d[0] + d[1] + d[2] + d[3] == 0 {
        return String::new();
    }
    format!(
        "    COND_EXEC with work outstanding (`tune cond_narrow`): {} read their word with no wait, {} waited for the work writing it; DMA_DATA ordered after GPU work: fills {} by the GPU, {} refused there (the CPU's, after that work), copies {} and {}\n",
        c[0], c[1], d[0], d[1], d[2], d[3]
    )
}
/// CP effects deferred until earlier GPU work completed, by opcode and why:
/// [end of pipe, after a sync event, behind an earlier deferred effect].
pub static DEFERRED_BY_OPCODE: [[AtomicU64; 3]; 256] = [const { [const { AtomicU64::new(0) }; 3] }; 256];
/// RELEASE_MEM packets by DATA_SEL and INT_SEL (8 x 8).
pub static RELEASE_KINDS: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
/// COPY_DATA packets by source and destination selection (16 x 16; diagnostics).
pub static COPY_KINDS: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
/// Waits passed on a value the waiting queue's own recording batch writes
/// on the GPU (`tune gpu_cp_writes`).
pub static OPEN_PROMISED: AtomicU64 = AtomicU64::new(0);

/// Most frequent synchronizing opcodes (diagnostics).
pub fn sync_summary() -> String {
    let mut v: Vec<(u64, usize)> = SYNC_BY_OPCODE.iter().enumerate().map(|(i, c)| (c.load(Ordering::Relaxed), i)).filter(|x| x.0 > 0).collect();
    v.sort_by(|a, b| b.cmp(a));
    let waits = v.iter().take(6).map(|(n, op)| format!("{op:#x}: {n}")).collect::<Vec<_>>().join(", ");
    let mut d: Vec<(u64, usize, [u64; 3])> = DEFERRED_BY_OPCODE
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let x = [c[0].load(Ordering::Relaxed), c[1].load(Ordering::Relaxed), c[2].load(Ordering::Relaxed)];
            (x.iter().sum(), i, x)
        })
        .filter(|x| x.0 > 0)
        .collect();
    d.sort_by(|a, b| b.cmp(a));
    let deferred = d.iter().take(6).map(|(_, op, x)| format!("{op:#x}: {} end of pipe / {} after sync / {} behind deferred", x[0], x[1], x[2])).collect::<Vec<_>>().join(", ");
    let kinds: Vec<String> = RELEASE_KINDS.iter().enumerate().filter(|(_, c)| c.load(Ordering::Relaxed) > 0).map(|(i, c)| format!("data {} int {}: {}", i / 8, i % 8, c.load(Ordering::Relaxed))).collect();
    let copies: Vec<String> = COPY_KINDS.iter().enumerate().filter(|(_, c)| c.load(Ordering::Relaxed) > 0).map(|(i, c)| format!("src {} dst {}: {}", i / 16, i % 16, c.load(Ordering::Relaxed))).collect();
    format!(
        "{waits}; deferred CP effects {deferred}; RELEASE_MEM by kind {}; COPY_DATA by kind {}; waits passed on the own batch's GPU writes {}; label writes recorded while another queue waited (submitted at once) {}",
        kinds.join(", "),
        copies.join(", "),
        OPEN_PROMISED.load(Ordering::Relaxed),
        super::exec::LABEL_EARLY.load(Ordering::Relaxed)
    )
}

/// Register file of one queue.
#[derive(Clone)]
pub struct Regs {
    pub ctx: Vec<u32>,
    pub sh: Vec<u32>,
    pub uc: Vec<u32>,
}

impl Regs {
    fn new() -> Regs {
        Regs { ctx: vec![0; CTX_DWORDS], sh: vec![0; SH_DWORDS], uc: vec![0; UC_DWORDS] }
    }
}

/// The highest register index written so far plus one, per space (context,
/// SH, UCONFIG), over all command processors and chunk states: every register
/// at or above it is zero everywhere, so state snapshots (`ChunkState`) hold
/// only what lies below (the UCONFIG file alone is 64 KiB; a parallel run
/// copied ~20 whole register files).
static HIGH: [std::sync::atomic::AtomicUsize; 3] = [const { std::sync::atomic::AtomicUsize::new(0) }; 3];

fn note_high(space: Space, index: usize) {
    let h = &HIGH[space as usize];
    if index >= h.load(Ordering::Relaxed) {
        h.fetch_max(index + 1, Ordering::AcqRel);
    }
}

fn high(space: Space, cap: usize) -> usize {
    HIGH[space as usize].load(Ordering::Acquire).min(cap)
}

/// Copies a snapshot's registers into `dst` and zeroes the rest up to `hi`
/// (registers the snapshot does not hold were zero when it was taken).
fn copy_prefix(dst: &mut [u32], src: &[u32], hi: usize) {
    let n = src.len().min(dst.len());
    dst[..n].copy_from_slice(&src[..n]);
    let end = hi.min(dst.len());
    if end > n {
        dst[n..end].fill(0);
    }
}

/// `tune plan_check`: logs the first registers where a chunk start state made
/// with `put_regs` differs from the one made a register at a time.
fn plan_check_states(a: &ChunkState, b: &ChunkState, at: u64) {
    static CHECKED: AtomicU64 = AtomicU64::new(0);
    static BAD: AtomicU64 = AtomicU64::new(0);
    let n = CHECKED.fetch_add(1, Ordering::Relaxed) + 1;
    let mut diff = Vec::new();
    for (name, x, y) in [("ctx", &a.regs.ctx, &b.regs.ctx), ("sh", &a.regs.sh, &b.regs.sh), ("uc", &a.regs.uc, &b.regs.uc)] {
        for i in 0..x.len().max(y.len()) {
            let (u, v) = (x.get(i).copied().unwrap_or(0), y.get(i).copied().unwrap_or(0));
            if u != v && diff.len() < 6 {
                diff.push(format!("{name}[{i:#x}] {u:#x} against {v:#x}"));
            }
        }
    }
    let other = a.control != b.control;
    if !diff.is_empty() || other {
        if BAD.fetch_add(1, Ordering::Relaxed) < 20 {
            crate::warn!("gpu: plan_check: chunk start or run end at {at:#x}: {} (other fields differ: {other})", diff.join(", "));
        }
    } else if n.is_power_of_two() || n % 10000 == 0 {
        crate::info!("gpu: plan_check: {n} chunk start and run end states checked, {} differed", BAD.load(Ordering::Relaxed));
    }
}

/// Writes `count` registers of a snapshot from `first` (growing it) with the
/// dwords at `a` (`put_reg` for each, in one copy).
fn put_regs(v: &mut Vec<u32>, space: Space, cap: usize, first: usize, f: &Fetched, a: u64, count: usize) {
    if count == 0 || first >= cap {
        return;
    }
    let end = (first + count).min(cap);
    if end > v.len() {
        v.resize(end, 0);
    }
    let dst = &mut v[first..end];
    match f.slice(a, dst.len()) {
        Some(src) => dst.copy_from_slice(src),
        None => {
            for (j, d) in dst.iter_mut().enumerate() {
                *d = f.rd(a + 4 * j as u64);
            }
        }
    }
    note_high(space, end - 1);
}

/// Writes register `i` of a snapshot (growing it), notes the index.
fn put_reg(v: &mut Vec<u32>, space: Space, cap: usize, i: usize, val: u32) {
    if i >= cap {
        return;
    }
    if i >= v.len() {
        v.resize(i + 1, 0);
    }
    v[i] = val;
    note_high(space, i);
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Space {
    Ctx,
    Sh,
    Uc,
}

impl Space {
    #[inline]
    fn of(bank: Bank) -> Space {
        match bank {
            Bank::Context => Space::Ctx,
            Bank::Shader => Space::Sh,
            Bank::Uconfig => Space::Uc,
        }
    }
}

/// Draws, those with the last draw's context registers on the same command
/// processor, and of those the ones with its programs and primitive type too
/// (`Cp::draw`; `draw_state_line`).
pub static DRAW_STATE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Runs of draws with the last draw's context registers, programs and
/// primitive type, by length (1, 2, 3-4, 5-8, 9-16, 17-32, more): [runs,
/// draws].
static DRAW_RUNS: [[AtomicU64; 2]; 7] = [const { [const { AtomicU64::new(0) }; 2] }; 7];

fn note_draw_run(n: u32) {
    if n == 0 {
        return;
    }
    let k = match n {
        1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        9..=16 => 4,
        17..=32 => 5,
        _ => 6,
    };
    DRAW_RUNS[k][0].fetch_add(1, Ordering::Relaxed);
    DRAW_RUNS[k][1].fetch_add(n as u64, Ordering::Relaxed);
}

/// `profile reset`: `DRAW_STATE` and `DRAW_RUNS`.
pub fn reset_draw_state() {
    for c in DRAW_STATE.iter().chain(DRAW_RUNS.iter().flatten()) {
        c.store(0, Ordering::Relaxed);
    }
}

/// For the status report (`DRAW_STATE`, `DRAW_RUNS`).
pub fn draw_state_line() -> String {
    let d: Vec<u64> = DRAW_STATE.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if d[0] == 0 {
        return String::new();
    }
    let runs: Vec<String> = ["1", "2", "3-4", "5-8", "9-16", "17-32", ">32"]
        .iter()
        .zip(DRAW_RUNS.iter())
        .map(|(l, r)| format!("{l}: {} runs, {} draws", r[0].load(Ordering::Relaxed), r[1].load(Ordering::Relaxed)))
        .collect();
    format!(
        "    draws with the last draw's context registers: {} of {} ({:.1}%), {} with its programs and primitive type too ({:.1}%); runs of such draws by length: {}\n",
        d[1],
        d[0],
        100.0 * d[1] as f64 / d[0] as f64,
        d[2],
        100.0 * d[2] as f64 / d[0] as f64,
        runs.join(", ")
    )
}

/// Chains of repeatable draws ended, by the opcode of the packet that ended
/// them (`keeps_repeat`; the status line's top ones).
pub static REPEAT_ENDS: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
/// The last value given out as a `Cp::ps_epoch` (unique over all command processors).
static PS_EPOCH: AtomicU64 = AtomicU64::new(0);

/// The opcodes that ended most chains of repeatable draws (`REPEAT_ENDS`).
pub fn repeat_ends_line() -> String {
    let mut v: Vec<(u64, usize)> = REPEAT_ENDS.iter().enumerate().map(|(k, c)| (c.load(Ordering::Relaxed), k)).filter(|x| x.0 > 0).collect();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v.iter().take(6).map(|(c, k)| format!("{k:#x} {c}")).collect::<Vec<_>>().join(", ")
}

#[cfg(gpu_metal)]
struct StageCacheRegs {
    id: u64,
    epochs: [u64; 2],
    perdraw: bool,
    masks: &'static super::shaders::DrawStageRegMasks,
}

#[cfg(gpu_metal)]
impl StageCacheRegs {
    fn new() -> Option<Self> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let perdraw = super::shaders::gpu_perdraw();
        (*ON.get_or_init(|| std::env::var("DS_DRAW_CACHE").ok().as_deref() == Some("1")) || perdraw)
            .then(|| Self {
                id: NEXT.fetch_add(1, Ordering::Relaxed),
                epochs: [0; 2],
                perdraw,
                masks: super::shaders::DrawStageRegMasks::get(),
            })
    }
}

pub struct Cp {
    pub name: String,
    /// The event id of this queue's end-of-pipe interrupts: 0 for graphics,
    /// the queue id for a compute queue (`eop_source`).
    pub eop_source: u32,
    /// Outcome of the last draw (frame captures; no allocation per draw).
    pub last_draw: std::borrow::Cow<'static, str>,
    /// `DS_ARGS_CHECK`: the address and words the indirect draw being executed read.
    args_checked: Option<(u64, [u32; 5])>,
    /// The last packet was an indexed indirect draw with GPU-read arguments
    /// that the executor can repeat (`tune draw_repeat`): no other packet
    /// (but NOPs) since, so the registers are the same.
    repeat_ok: bool,
    /// A context register changed value since the last draw (measurement:
    /// `DRAW_STATE`), and the last draw's vertex and pixel programs and
    /// primitive type.
    ctx_dirty: bool,
    /// The indices the hull pass being dispatched reads (`draw_tess`).
    hull_index: (u64, u64),
    /// A register of the pixel program (its address, RSRC1/2 or user data: shader registers
    /// 0x08-0x2B) changed value since the last draw.
    ps_dirty: bool,
    /// Names the context registers and the pixel program's registers of the last draw: a
    /// new value from `PS_EPOCH` at each draw that finds one of them changed
    /// (`Exec::ps_epoch`: a pixel stage that reads no memory is then the same stage).
    ps_epoch: u64,
    last_draw_progs: (u64, u64, u32),
    /// Draws in the current run of draws with the last draw's context
    /// registers, programs and primitive type (`note_draw_run`).
    same_run: u32,
    pub compute: bool,
    pub regs: Regs,
    #[cfg(gpu_metal)]
    stage_cache: Option<StageCacheRegs>,
    /// `DS_IR_CHECK=1`: the work IR's own state and node beside this one's (`gpu::ircheck`).
    ir_check: Option<Box<super::ircheck::IrCheck>>,
    list_mode: bool,
    list_completion: Option<worklists::ListCompletion>,
    index_base: u64,
    index_count: u32,
    num_instances: u32,
    draw_indirect_base: u64,
    dispatch_indirect_base: u64,
    markers: Vec<String>,
    ctx_stack: Vec<Vec<u32>>,
    /// Address of the packet being executed / address being polled.
    cur_packet: u64,
    /// Where execution goes on inside a multi-draw packet: the packet and its first draw not
    /// executed yet (`multi_draw_at`), and the draw the packet being executed ends before.
    multi_first: super::par::Place,
    multi_to: u32,
    /// Opcode of the packet being executed (private packets: 0x100 + op).
    cur_opcode: u32,
    waiting_on: u64,
    /// Set while the CP polls memory (WAIT_REG_MEM): submitters must not
    /// wait for this queue then (the label may come from them).
    pub wait_flag: Option<&'static std::sync::atomic::AtomicBool>,
    unknown_seen: HashSet<u32>,
    notes_seen: HashSet<&'static str>,
    depth: u32,
    /// Vulkan executor (created on the first dispatch when enabled).
    /// Boxed: commands take it out of the processor and put it back (one
    /// pointer moved per draw and dispatch, not the whole executor).
    exec: Option<Box<super::backend::VulkanQueue>>,
    /// `exec` was made for a wait on a promise (`relay_ready`): no work of this queue's own so far.
    relay_exec: bool,
    /// It, while `tune relay_waits` is 0.
    relay_parked: Option<Box<super::backend::VulkanQueue>>,
    exec_failed: bool,
    /// Front end 2's view of this queue (`fe2::views_on`; the graphics
    /// queue's and its workers' with `fe2::gfx_views`): advanced at its
    /// synchronization points (`fe2_sync`), a worker's set from its run.
    fe2_view: Option<Arc<std::sync::atomic::AtomicU32>>,
    /// A partial flush / acquire was requested: the next CP memory write
    /// must wait for the GPU work before it.
    fence_pending: bool,
    /// The last such request: its EVENT_WRITE event type, 64 ACQUIRE_MEM
    /// (diagnosis: `exec::CPW_FENCES`).
    fence_kind: u8,
    /// What made `fence_pending` wrote the L2 back (ACQUIRE_MEM's GL2_WB): a label behind it is
    /// one the title's CPU may read results behind, as RELEASE_MEM's with that action.
    fence_wb: bool,
    /// SET_PREDICATION state for packets with the predicate bit.
    pred: Option<Pred>,
    /// When the title submitted the command buffer being executed.
    pub submitted_at: Option<Instant>,
    /// Another command buffer follows this one at once (the title's
    /// submission holds more, or its next submission is queued): its end
    /// need not submit the batch (`tune cmdbuf_merge`).
    pub more_follows: Option<Box<dyn Fn() -> bool + Send>>,
    /// The command buffers (address, dwords) of the title's submissions queued behind this one, in
    /// order (`scan_commands`).
    pub queued_bufs: Option<Box<dyn Fn() -> Vec<(u64, u32)> + Send>>,
    pub next_in_submission: bool,
    /// The queue's number of the title submission being run (set by the
    /// queue's worker), and where to run from again when what was recorded
    /// past a label wait in an earlier submission is dropped (`take_rewind_sub`:
    /// submission, buffer, address, the end of the address's region (`region`); the worker
    /// keeps the submissions such a stretch runs through).
    pub sub_index: u64,
    rewind_sub: Option<(u64, usize, u64, u64)>,
    /// Stage preparations made ahead for the commands after a label wait
    /// (`scan_through`), in packet order.
    ahead: std::collections::VecDeque<AheadCmd>,
    /// The executing command's preparations made ahead (taken by the
    /// executor through `take_ahead`; [vertex, pixel] or [compute, -]).
    cur_ahead: std::cell::RefCell<[Option<Arc<super::ahead::Slot>>; 2]>,
    /// The scan's copies of the SH and context register files (kept to
    /// avoid allocations).
    scan_regs: std::cell::RefCell<(Vec<u32>, Vec<u32>)>,
    /// The fetched buffer's base, the packet after the dispatch about to
    /// execute and the buffer's end (`tune compile_ahead`): scanned when
    /// the dispatch's pipeline is missing (`prefetch_compiles`).
    compile_ctx: std::cell::Cell<Option<(u64, u64, u64)>>,
    /// Where the buffers that called the one being run go on, outermost first (the packet after
    /// the call, the buffer's end; None: its packets are streamed, not to be scanned), and the
    /// command buffers of the submission being run: what a scan for missing pipelines reads after
    /// the buffer it starts in (`ScanPath`).
    callers: Vec<Option<(u64, u64)>>,
    pub sub_bufs: Vec<(u64, u32)>,
    /// The buffer, the packet after it and the buffer's end of the label
    /// wait about to execute (`tune wait_ahead`): scanned if it blocks.
    wait_ctx: Option<(Fetched, u64, u64)>,
    /// A parallel run in progress (`gpu::par`).
    par: Option<ParRun>,
    /// The last WAIT_REG_MEM passed on a GPU queue's write (a promise, an
    /// open promise of this queue, a latched CP write): no CPU write
    /// released it, so it ends no copy-cache epoch (`tune epoch_gpu_waits`).
    last_wait_gpu: bool,
    /// How the last WAIT_REG_MEM passed (its `label_event` kind; diagnostics).
    last_wait_kind: u8,
    /// Its comparison function (diagnostics: `EPOCH_REPEATS`).
    last_wait_func: u32,
    /// Front end 2: per label this queue's waits
    /// passed on as released by the CPU, the value then, the distinct
    /// values seen, and whether each was greater than the one before.
    passed: HashMap<u64, (u64, u32, bool)>,
    /// The view of the writer of the promise the last WAIT_REG_MEM passed on
    /// (0: this queue's own open promise; front end 2).
    last_wait_epoch: u32,
    /// The end of the last run the planner found too short (no new plan
    /// until execution passes it: each command would scan the rest again).
    par_skip: (u64, u64),
    /// Its commands (`tune cp_classes`: serial commands by run length).
    par_skip_n: usize,
    /// Where that run begins (`SERIAL_WHY_BACK`).
    par_skip_from: u64,
    /// The next run planned before the stretch past a run settled (`plan_ahead`).
    pre_plan: Option<Box<PrePlan>>,
    /// The serial run being watched (`RUN_EPOCHS`): its end, its epoch when
    /// planned, when.
    run_watch: Option<(u64, u32, Instant)>,
    /// This command processor's chunk workers.
    par_pool: super::par::Pool,
    /// A worker's per-command recording cost in its chunk (`tune par_cost`).
    pub chunk_costs: Option<Vec<u32>>,
    /// A parallel worker: the label waits its run holds (`par::Run::
    /// passed_waits`).
    pub chunk_waits: std::sync::Arc<[u64]>,
    /// The stretch `handshake_census` scanned last: its buffer's end and
    /// its end.
    hs_until: (u64, u64),
    /// The rest of a chunk of a run its worker stopped, which this command processor records
    /// (`tune cp_classes`: `DRAW_ORIGIN`).
    stop_rest: (u64, u64),
    /// Per-command recording costs of the parallel runs seen, by run
    /// signature (`tune par_cost`).
    run_costs: HashMap<u64, RunCost>,
    /// What a draw of each program costs to record, in cycles (`tune cost_by_program`).
    prog_costs: super::fx::Map<u64, f32>,
    /// The frame `run_costs` was last pruned in (at most once a frame: a
    /// vista's runs keep it above its bound).
    run_costs_pruned: u64,
    /// `tune par_cut`: by a run's signature, the command its chunk dropped at its turn began
    /// with (the run ends before it when planned again) and the frame that was noted in.
    run_cuts: HashMap<u64, (usize, u64)>,
    /// Its state while it records past a run or a label wait into held
    /// batches (`past_start`; None: recording as usual).
    pub(super) held: Option<Box<HeldCp>>,
    /// The graphics queue's command processor (`gpu-gfx`).
    main_gfx: bool,
    /// Recording past a parallel run (`tune past_runs`).
    past: Option<Box<Past>>,
    /// Recording past a label wait (`Cp::past_wait_ok`), and whether such a
    /// stretch is settling (its wait is waited for normally then).
    past_wait: Option<Box<PastWait>>,
    /// Lists dumped, and whether the last one's end is to be (`DS_LIST_DUMP`).
    list_dumps: u32,
    list_dumped: bool,
    settling: bool,
    /// Label waits the stretch past a label wait passed on memory (`held_wait`, a held run's
    /// planning): label, 64-bit, compare function, mask, reference. A write of one by a batch
    /// submitted meanwhile drops the stretch only when the wait no longer passes at the
    /// settle (`past_wait_settle`; since 2026-11-17: 41-79 stretches of ~650 a 13 s turning
    /// window at Castlewall were dropped for such a read, each followed by waits not gone
    /// past, FINDINGS.md).
    held_polls: Vec<(u64, bool, u32, u64, u64)>,
    /// The index of the submission's command buffer being run (set by the
    /// queue's worker), and where the worker is to run from next when what
    /// was recorded past a run is dropped in a later buffer than the run's
    /// (`take_rewind`: buffer, address, the end of the address's region).
    pub cur_buf: usize,
    rewind: Option<(usize, u64, u64)>,
    /// The commands being run at depth 1 (start, end): the submission's command buffer as the
    /// title gave it, or one it chained to. A chain does not return, so a place in either is
    /// gone back to by running from it to its region's end, whose last packet chains on as
    /// before. (A buffer the title called cannot be returned to that way: its caller's way
    /// back is gone. Stretches past waits and runs begin at depth 1.) Until 2026-12-18 only
    /// the title's buffer was gone back into, and a stretch past a wait in a chained one
    /// settled at the buffer's end; Demon's Souls' graphics queue then waited ~5 ms a frame
    /// for queue 0x50's label. (After a rewind the region starts at the place gone back to:
    /// regions are told apart by their ends.)
    region: (u64, u64),
    /// The end of the command buffer the packet being run is in (`rewinds::Marks::look`).
    packet_end: u64,
    /// The REWINDs ahead seen marked before the epoch now began (`tune rewind_marks`).
    marks: super::rewinds::Marks,
}

/// The recording cost of a parallel run's commands as its workers measured
/// it (TSC cycles, smoothed over the times the run was seen; NaN: not
/// measured yet), and the frame it was last planned in.
struct RunCost {
    costs: Vec<f32>,
    /// The draws of each command (`tune multi_share`; else empty): a chunk that executed a part of
    /// a multi-draw measured that part's share.
    draws: Vec<u32>,
    /// Each command's program (`PlanScan::progs`).
    progs: Vec<u64>,
    seen: u64,
}

/// `tune cost_by_program`: [runs seen for the first time, their commands given a cost by their
/// program, those without].
static BY_PROGRAM: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The costs a run begins with: each command's draws at what one of its program's costs in other
/// runs (`known`, cycles), NaN for a program not measured yet.
fn costs_by_program(known: &super::fx::Map<u64, f32>, progs: &[u64], draws: Option<&[u32]>) -> Vec<f32> {
    let one = |i: usize| draws.and_then(|d| d.get(i)).map_or(1, |&d| d.max(1)) as f32;
    progs.iter().enumerate().map(|(i, p)| known.get(p).map_or(f32::NAN, |&c| c * one(i))).collect()
}

/// A program's cost of a draw with one more command of it measured.
fn note_program_cost(known: &mut super::fx::Map<u64, f32>, prog: u64, each: f32) {
    if known.len() > 4096 {
        known.clear();
    }
    // (A large packet comes a few times a frame, a program's single draws by the thousand.)
    let share = if prog & LARGE != 0 { 0.5 } else { 0.1 };
    known.entry(prog).and_modify(|c| *c += share * (each - *c)).or_insert(each);
}

/// `tune cost_by_program` 2: marks the key of a program's multi-draw packets large enough to be cut
/// (`large_packet`). Their draws each bring other resources, while the program's single draws mostly
/// repeat the one before at a tenth of the cost: one mean for both says a tenth for the packet, and
/// it stays whole. (Bit 63: no program address has it, `PlanScan::progs`.)
const LARGE: u64 = 1 << 63;

/// Whether a packet of `d` draws can be cut (`share_places`, `min`: `tune multi_share`).
fn large_packet(d: u32, min: u32) -> bool {
    min != 0 && d >= 2 * min
}

/// Whether what command `at` of a chunk cost says what it costs elsewhere: its first whole one
/// carries the chunk's setup, which only a large packet outweighs (`LARGE`; else a large packet
/// that always begins a chunk would never be measured).
fn teaches(first_whole: bool, prog: Option<&u64>) -> bool {
    !first_whole || prog.is_some_and(|p| p & LARGE != 0)
}

#[test]
fn a_large_packet_has_a_cost_of_its_own() {
    let (single, large) = (7, 7 | LARGE);
    let mut known = super::fx::Map::default();
    for _ in 0..50 {
        note_program_cost(&mut known, single, 10.0);
    }
    note_program_cost(&mut known, large, 100.0);
    // 40 single draws and the packet of 60: its cost is 6,000 of 6,400, and it's cut in all chunks.
    let progs: Vec<u64> = [large].into_iter().chain([single; 40]).collect();
    let draws: Vec<u32> = [60].into_iter().chain([1; 40]).collect();
    let costs = costs_by_program(&known, &progs, Some(&draws));
    assert!((costs[0] - 6000.0).abs() < 1.0 && (costs[1] - 10.0).abs() < 0.1);
    let places = share_places(&share_weights(&costs, &draws), &draws, 1.0, 3, 8);
    assert!(places.iter().all(|p| p.0 == 0 && p.1 != 0) && places.len() == 3, "{places:?}");
    assert!(large_packet(16, 8) && !large_packet(15, 8) && !large_packet(400, 0));
    // A chunk's first whole command teaches only as a large packet.
    assert!(teaches(true, Some(&large)) && !teaches(true, Some(&single)) && !teaches(true, None) && teaches(false, Some(&single)));
}

/// The value a SET_SH_REG packet's `n` payload words give register `r`, if they reach it.
fn sh_value(r: u32, n: u64, word: impl Fn(u64) -> u32) -> Option<u32> {
    let first = word(0) & 0xFFFF;
    (r >= first && ((r - first) as u64) + 1 < n).then(|| word(1 + (r - first) as u64))
}

#[test]
fn a_new_run_begins_with_its_programs_costs() {
    let mut known = super::fx::Map::default();
    note_program_cost(&mut known, 7, 100.0);
    note_program_cost(&mut known, 7, 200.0);
    assert!((known[&7] - 110.0).abs() < 1e-3);
    note_program_cost(&mut known, 8, 10.0);
    let c = costs_by_program(&known, &[8, 7, 9], Some(&[1, 50, 4]));
    assert!(c[0] == 10.0 && (c[1] - 5500.0).abs() < 0.1 && c[2].is_nan());
    // The dear packet is cut, not the row of cheap ones around it.
    let (progs, draws) = ([8, 8, 7, 8, 8], [1, 1, 60, 1, 1]);
    let w = share_weights(&costs_by_program(&known, &progs, Some(&draws)), &draws);
    assert_eq!(share_places(&w, &draws, 1.0, 2, 8), [(2, 20), (2, 40)]);
    // A packet of registers 0x8 and 0x9 (payload: the first's number, two values).
    let words = [8, 0xAA, 0xBB];
    assert_eq!(sh_value(9, 3, |i| words[i as usize]), Some(0xBB));
    assert_eq!((sh_value(10, 3, |i| words[i as usize]), sh_value(7, 3, |i| words[i as usize])), (None, None));
}

/// Where the command processor goes on after its own part of a multi-draw packet, up to the part
/// `next` that a worker has: there, unless it stopped at a draw before it (`reached`, past the one
/// it `entered` at): no draw is passed over, and each time some draw is done.
fn after_cut(next: super::par::Place, entered: u32, reached: u32) -> super::par::Place {
    if reached > entered && reached < next.1 { (next.0, reached) } else { next }
}

/// `tune multi_share`: where `m` workers' chunks begin, cut inside multi-draw packets too: command
/// and draw. `weights` and `draws` of each command; the command processor's own part before them
/// weighs `main` of a chunk's. No part of a packet makes fewer than `min` draws. Chunks that would
/// begin at the same place are one.
fn share_places(weights: &[f64], draws: &[u32], main: f64, m: usize, min: u32) -> Vec<(usize, u32)> {
    let total: f64 = weights.iter().sum();
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(m);
    let (mut i, mut before) = (0, 0.0);
    for j in 0..m {
        let target = total * (main + j as f64) / (main + m as f64);
        while i < weights.len() && before + weights[i] <= target {
            before += weights[i];
            i += 1;
        }
        if i == weights.len() {
            break;
        }
        let (part, d) = ((target - before) / weights[i], draws[i]);
        let k = (part * d as f64).round() as u32;
        let at = if d < 2 * min {
            (i + (part >= 0.5) as usize, 0)
        } else if k < min {
            (i, 0)
        } else if d - k < min {
            (i + 1, 0)
        } else {
            (i, k)
        };
        let last = out.last().copied().unwrap_or((0, 0));
        if at.0 < weights.len() && at > last && (at.0 > last.0 || last.1 == 0 || at.1 - last.1 >= min) {
            out.push(at);
        }
    }
    out
}

/// Each command's weight for `share_places`: its measured cost; not measured (the command
/// processor's own part is not), its draws at the mean measured cost of one.
fn share_weights(costs: &[f32], draws: &[u32]) -> Vec<f64> {
    let known = || costs.iter().zip(draws).filter(|(c, _)| c.is_finite());
    let (sum, n) = known().fold((0.0, 0.0), |(s, n), (&c, &d)| (s + c as f64, n + d as f64));
    let each = if sum > 0.0 && n > 0.0 { sum / n } else { 1.0 };
    costs.iter().zip(draws).map(|(&c, &d)| if c.is_finite() { (c as f64).max(1e-3) } else { each * d.max(1) as f64 }).collect()
}

/// Splits commands [main_n, n) into `m` chunks of about equal summed cost
/// (`costs` per command), each of at least `min` commands: the first command
/// of each chunk. None without costs for all of them.
fn cost_firsts(costs: &[f32], main_n: usize, n: usize, m: usize, min: usize) -> Option<Vec<usize>> {
    let region = costs.get(main_n..n)?;
    if m < 2 || region.iter().any(|c| !c.is_finite()) || n - main_n < m * min {
        return None;
    }
    let total: f64 = region.iter().map(|&c| c as f64).sum();
    if total <= 0.0 {
        return None;
    }
    let mut firsts = Vec::with_capacity(m);
    firsts.push(main_n);
    let mut acc = 0.0;
    for (j, &c) in region.iter().enumerate() {
        let k = firsts.len();
        if k == m {
            break;
        }
        acc += c as f64;
        if acc >= total * k as f64 / m as f64 {
            let lo = firsts[k - 1] + min;
            let hi = n - (m - k) * min;
            firsts.push((main_n + j + 1).clamp(lo, hi));
        }
    }
    while firsts.len() < m {
        let k = firsts.len();
        firsts.push((firsts[k - 1] + min).min(n - (m - k) * min));
    }
    firsts.windows(2).all(|w| w[1] >= w[0] + min).then_some(firsts)
}

/// The context registers' clear-state values: zero, except the registers
/// with a non-zero Agc register default (see `Cp::clear_context`).
pub(super) fn context_defaults() -> &'static [(u32, u32)] {
    static DEFAULTS: std::sync::OnceLock<Vec<(u32, u32)>> = std::sync::OnceLock::new();
    DEFAULTS.get_or_init(|| {
        let mut v = Vec::new();
        for def in crate::hle::libs::agc_defaults::PUBLIC.iter().chain(crate::hle::libs::agc_defaults::INTERNAL) {
            if matches!(def.table(), 0 | 3) {
                v.extend(def.regs.iter().filter(|r| r.1 != 0).copied());
            }
        }
        v
    })
}

/// Context registers whose writes are logged (`DS_TRACE_CTX=<hex index>[,...]`, indices as in
/// SET_CONTEXT_REG: 0x202 is CB_COLOR_CONTROL), the first 64 writes of each, with the packet
/// that wrote them: to find out whether and where a title sets a register.
/// CLEAR_STATE packets are logged too while any register is traced.
fn ctx_trace_list() -> &'static [u32] {
    static LIST: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("DS_TRACE_CTX")
            .map(|v| v.split(',').filter_map(|t| u32::from_str_radix(t.trim().trim_start_matches("0x"), 16).ok()).collect())
            .unwrap_or_default()
    })
}

fn traced_ctx_reg(index: u32) -> bool {
    ctx_trace_list().contains(&index)
}

fn trace_ctx_write(cp: &str, index: u32, value: u32, packet: u64) {
    static COUNTS: parking_lot::Mutex<Vec<(u32, u32)>> = parking_lot::Mutex::new(Vec::new());
    let mut c = COUNTS.lock();
    let n = match c.iter_mut().find(|e| e.0 == index) {
        Some(e) => {
            e.1 += 1;
            e.1
        }
        None => {
            c.push((index, 1));
            1
        }
    };
    if n <= 64 {
        crate::info!("ctx reg {index:#x} = {value:#x} on {cp} (packet {packet:#x}, write {n})");
    }
}

/// A command processor's state as `Cp::walk_state` follows it.
#[derive(Clone)]
pub struct WalkState {
    pub st: ChunkState,
    /// The context-state stack (`pop::CONTEXT_STATE`).
    pub stack: Vec<Vec<u32>>,
    /// SH registers indirect draws set from their arguments.
    pub unknown: Vec<u32>,
    /// Memory writes of the walked packets whose values are known before
    /// they execute (WRITE_DATA, RELEASE_MEM): (address, value, bytes; 0
    /// bytes: a timestamp, value unknown), in order.
    pub labels: Vec<(u64, u64, u8)>,
    /// The FLIP packet the walk stopped before: (address, bytes).
    pub flip: Option<(u64, u64)>,
}

impl WalkState {
    /// Registers that differ from `other`'s: (space 0 ctx / 1 sh / 2 uc,
    /// index), SH registers in `unknown` left out; and whether the CP's own
    /// fields and stack depth agree.
    pub fn diff(&self, other: &WalkState) -> (Vec<(usize, u32)>, bool) {
        let mut out = Vec::new();
        let spaces = [(&self.st.regs.ctx, &other.st.regs.ctx), (&self.st.regs.sh, &other.st.regs.sh), (&self.st.regs.uc, &other.st.regs.uc)];
        for (k, (a, b)) in spaces.iter().enumerate() {
            let n = a.len().max(b.len());
            for i in 0..n {
                let (x, y) = (a.get(i).copied().unwrap_or(0), b.get(i).copied().unwrap_or(0));
                if x != y && !(k == 1 && (self.unknown.contains(&(i as u32)) || other.unknown.contains(&(i as u32)))) {
                    out.push((k, i as u32));
                }
            }
        }
        let fields = self.st.control == other.st.control && self.stack.len() == other.stack.len();
        (out, fields)
    }
}

/// The command-processor state a chunk of a parallel run starts from and
/// ends with (`gpu::par`).
#[derive(Clone)]
pub struct ChunkState {
    pub(super) regs: Regs,
    pub(super) control: ControlState,
}

/// (A bank holds only what is below its high-water mark: registers past it are 0, and writes
/// grow it.)
impl Registers for ChunkState {
    type Saved = Vec<u32>;
    fn read(&self, bank: Bank, index: usize) -> u32 {
        let v = match bank {
            Bank::Context => &self.regs.ctx,
            Bank::Shader => &self.regs.sh,
            Bank::Uconfig => &self.regs.uc,
        };
        v.get(index).copied().unwrap_or(0)
    }
    #[inline]
    fn write(&mut self, bank: Bank, index: usize, value: u32) {
        let (v, space, cap) = self.bank(bank);
        put_reg(v, space, cap, index, value);
    }
    fn replace(&mut self, bank: Bank, words: &[u32]) {
        let (v, _, cap) = self.bank(bank);
        v.clear();
        v.extend_from_slice(&words[..words.len().min(cap)]);
    }
    fn save_context(&self) -> Vec<u32> {
        self.regs.ctx.clone()
    }
    fn restore_context(&mut self, saved: Vec<u32>) {
        self.regs.ctx = saved;
    }
    fn control(&self) -> &ControlState {
        &self.control
    }
    fn control_mut(&mut self) -> &mut ControlState {
        &mut self.control
    }
}

impl ChunkState {
    /// Applies a SET_*_REG packet (most of a run's packets) at `at` of `n` payload words, its
    /// registers in one copy. False: another packet, nothing done.
    #[inline]
    fn set_in_one_copy(&mut self, opcode: u32, n: u64, f: &Fetched, at: u64) -> bool {
        let bank = match opcode {
            op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX => Bank::Context,
            op::SET_SH_REG | op::SET_SH_REG_INDEX => Bank::Shader,
            op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX => Bank::Uconfig,
            _ => return false,
        };
        if n >= 2 {
            let (v, space, cap) = self.bank(bank);
            put_regs(v, space, cap, (f.rd(at + 4) & 0xFFFF) as usize, f, at + 8, (n - 1) as usize);
        }
        true
    }

    /// A register bank, its name here and its size.
    #[inline]
    fn bank(&mut self, bank: Bank) -> (&mut Vec<u32>, Space, usize) {
        match bank {
            Bank::Context => (&mut self.regs.ctx, Space::Ctx, CTX_DWORDS),
            Bank::Shader => (&mut self.regs.sh, Space::Sh, SH_DWORDS),
            Bank::Uconfig => (&mut self.regs.uc, Space::Uc, UC_DWORDS),
        }
    }

    /// Whether indexed draws are drawn: 16- and 32-bit indices are, 8-bit ones not.
    fn index_drawn(&self) -> bool {
        matches!(self.regs.uc.get(guest_gpu::opcodes::REG_VGT_INDEX_TYPE as usize).map(|t| t & 3), Some(0 | 1))
    }

    /// The user SGPRs an indirect draw sets from its record at `a` (readable), and `number`: the
    /// register its draw index goes to, with the index.
    fn draw_registers(&mut self, indexed: bool, a: u64, locations: ir::Locations, number: Option<(u32, u32)>) {
        let k = if indexed { 3 } else { 2 };
        let (bv, si) = unsafe { (rd32(a + 4 * k), rd32(a + 4 * (k + 1))) };
        let inst_loc = start_instance_register(locations.start_instance, &self.regs.sh, &self.regs.ctx);
        let base = base_vertex_write(locations.base_vertex, bv, &self.regs.sh, &self.regs.ctx);
        for (loc, v) in [base, (inst_loc, si), number.unwrap_or((0, 0))] {
            if loc != 0 {
                put_reg(&mut self.regs.sh, Space::Sh, SH_DWORDS, loc as usize, v);
            }
        }
    }

    /// Adds the user SGPRs `draw` sets from its arguments (memory GPU work may write) to `unknown`.
    fn note_unknown(&self, draw: &Draw, unknown: &mut Vec<u32>) {
        let (locations, number) = match *draw {
            Draw::Indirect { locations, .. } => (locations, None),
            Draw::IndirectMulti { locations, draw_index, .. } => (locations, draw_index.register(0)),
            _ => return,
        };
        let inst_loc = start_instance_register(locations.start_instance, &self.regs.sh, &self.regs.ctx);
        let base = base_vertex_write(locations.base_vertex, 0, &self.regs.sh, &self.regs.ctx).0;
        for r in [base, inst_loc, number.map_or(0, |n| n.0)] {
            if r != 0 && !unknown.contains(&r) {
                unknown.push(r);
            }
        }
    }
}

impl ChunkState {
    /// Stable fingerprint of exactly the register state replay saves and restores.
    pub(super) fn replay_digest(&self) -> u64 {
        let mut digest = super::replay::Digest::new();
        // Chunk snapshots can trim the known-zero tail to the current high-water
        // mark. Trim trailing zero words here to canonicalize both forms.
        for regs in [&self.regs.ctx, &self.regs.sh, &self.regs.uc] {
            let used = regs.iter().rposition(|&word| word != 0).map_or(0, |i| i + 1);
            digest.words(&regs[..used]);
        }
        digest.u64(self.control.index_base);
        digest.u32(self.control.index_count);
        digest.u32(self.control.num_instances);
        digest.u64(self.control.draw_indirect_base);
        digest.u64(self.control.dispatch_indirect_base);
        digest.finish()
    }
}

/// A parallel run in progress: chunk i + 1 starts at `starts[i]` and is
/// chunk i of `run` (the workers'); it ends where the next starts (the last
/// at `end`). `next`: the chunk to collect next.
struct ParRun {
    starts: Vec<super::par::Place>,
    end: u64,
    next: usize,
    run: Arc<super::par::Run>,
    /// How long the main command processor waited for the workers so far.
    waited_ns: u64,
    /// The run holds flushes or cache actions (`par_event`): later CP
    /// writes follow the GPU work before them.
    sync: bool,
    /// Its signature and command count, and each worker chunk's first
    /// command (`tune par_cost`; signature 0: not timed).
    sig: u64,
    n: usize,
    firsts: Vec<usize>,
    /// What its chunks' batches write (`DS_RUN_PROBE` only).
    writes: super::ranges::Ranges,
    /// The state at its end, walked when it was planned (`tune
    /// past_runs`), and the SH registers its last chunk's indirect draws set
    /// from their arguments (a draw that hands its start instance to Vulkan,
    /// `tune cpu_args_base`, leaves them as they were: not compared).
    end_state: Option<ChunkState>,
    end_unknown: Vec<u32>,
    /// The command buffer and title submission it lies in.
    buf: usize,
    sub: u64,
    /// Planned inside a stretch past a label wait (`par::Run::held`, `held_collect`).
    held: bool,
    /// Its stretch settled before all its chunks were collected (`past_wait_settle`).
    unheld: Option<Box<Unheld>>,
    /// The signature of the whole run it is, or is the first part of (`tune par_cut`; 0: its
    /// dropped chunks are not noted).
    cut_sig: u64,
    /// Its first command (`tune cp_classes`: the stops' places).
    from: u64,
}

impl ParRun {
    /// The draw chunk `i` begins at, and the command it ends in with the draw it ends before
    /// (`Cp::note_chunk_costs`; 0: at the packets' own bounds).
    fn parts(&self, i: usize) -> (u32, (usize, u32)) {
        let end = self.firsts.get(i + 1).zip(self.starts.get(i + 1)).map_or((0, 0), |(&c, s)| (c, s.1));
        (self.starts.get(i).map_or(0, |s| s.1), end)
    }
}

/// How many frames a run's cut is kept (`Cp::run_cuts`).
const CUT_FRAMES: u64 = 600;

/// A held run whose stretch settled before all its chunks were collected (`Cp::
/// past_wait_settle`): its remaining chunks go to the GPU as they are collected, each checked as
/// the stretch was (`Cp::unheld_collect`): its CPU reads against what other queues wrote during
/// the stretch (`writes`), its images' pending clears and reloads, its placed ranges at the
/// label's epoch (`need`; pages the stretch uploaded, `up`, count as current).
struct Unheld {
    writes: super::ranges::Ranges,
    need: Option<u32>,
    up: HashSet<u64>,
}

/// A list that goes back to its thread when it is dropped, emptied, for the next `Kept::new`
/// (`plan_scan`: its lists, grown anew for each run, were 3,500 of the 34,100 blocks a frame that
/// GTA VI's recording thread asked for).
struct Kept<T: KeptItem>(Vec<T>);

/// What the lists of a `Kept` hold: each kind has a store of its own on each thread.
trait KeptItem: Copy + 'static {
    fn with_store<R>(f: impl FnOnce(&mut Vec<Vec<Self>>) -> R) -> Option<R>;
}

macro_rules! kept_item {
    ($($t:ty),*) => {$(
        impl KeptItem for $t {
            fn with_store<R>(f: impl FnOnce(&mut Vec<Vec<Self>>) -> R) -> Option<R> {
                thread_local!(static STORE: std::cell::RefCell<Vec<Vec<$t>>> = const { std::cell::RefCell::new(Vec::new()) });
                STORE.try_with(|s| f(&mut s.borrow_mut())).ok()
            }
        }
    )*};
}
kept_item!(u32, u64, (u64, u64));

impl<T: KeptItem> Kept<T> {
    /// Lists of a kind a thread keeps, and the longest it keeps.
    const MOST: usize = 16;
    const LONGEST: usize = 1 << 14;

    fn new() -> Self {
        Kept(T::with_store(Vec::pop).flatten().unwrap_or_default())
    }
}

impl<T: KeptItem> Drop for Kept<T> {
    fn drop(&mut self) {
        let mut v = std::mem::take(&mut self.0);
        if (1..=Self::LONGEST).contains(&v.capacity()) {
            v.clear();
            T::with_store(|s| {
                if s.len() < Self::MOST {
                    s.push(v);
                }
            });
        }
    }
}

impl<T: KeptItem> std::ops::Deref for Kept<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}

impl<T: KeptItem> std::ops::DerefMut for Kept<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.0
    }
}

/// What the planner's scan of a run found (`Cp::plan_scan`): its commands' ends, the
/// indirect arguments read in it, the label waits it holds (packet, label, 64-bit), those a
/// write earlier in the run meets, its CP writes (packet, address, bytes), whether it holds
/// flushes or cache actions, its signature (packet headers), why it ends and where.
struct PlanScan {
    ends: Kept<u64>,
    /// The commands' packets.
    ats: Kept<u64>,
    /// The draws of each command: a multi-draw's records (its count where memory holds that is
    /// not read here: 1).
    draws: Kept<u32>,
    /// The program of each command: a draw's pixel and vertex shader, a dispatch's.
    progs: Kept<u64>,
    /// `args` has counts or dispatch arguments, which the CPU reads.
    cpu_args: bool,
    /// Some multi-draw packet of it is drawn as one command (`tune bundle_draws`).
    bundled: bool,
    args: Kept<(u64, u64)>,
    passed: Vec<(u64, u64, bool)>,
    /// The run's timestamps (`RUN_PASS_TS`): addresses.
    stamps: Vec<u64>,
    own_waits: Vec<u64>,
    cp_writes: Vec<(u64, u64, u64)>,
    sync: bool,
    sig: u64,
    why: usize,
    run_end: u64,
}

impl PlanScan {
    fn pure_direct(&self) -> bool {
        self.args.is_empty() && self.passed.is_empty() && self.own_waits.is_empty()
            && self.cp_writes.is_empty() && !self.sync
    }
}

/// Whether a run of commands that make `draws` draws each is cut inside its multi-draw packets
/// (`min`, `tune multi_share`: the fewest draws of a part; 0: never).
fn shares(draws: &[u32], min: u32) -> bool {
    draws.iter().any(|&d| large_packet(d, min))
}

/// `tune multi_share`: [runs cut inside a packet, the packets, chunks that begin inside one].
static SHARED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Status part of `tune multi_share`.
pub fn shared_line() -> String {
    let v = SHARED.each_ref().map(|c| c.load(Ordering::Relaxed));
    let p = BY_PROGRAM.each_ref().map(|c| c.load(Ordering::Relaxed));
    let by = format!("    parallel runs seen for the first time {}: commands given a cost by their program {} (`tune cost_by_program` {}), without one {}\n", p[0], p[1], super::tune::cost_by_program() as u8 + super::tune::large_packet_costs() as u8, p[2]);
    by + &format!("    multi-draw packets shared among the workers (`tune multi_share` {}): {} in {} runs, {} chunks begun inside one\n", super::tune::multi_share(), v[1], v[0], v[2])
}

/// How a run is split whose commands make `draws` draws each: its chunks (`most` at most) and the
/// fewest commands of one; None: too short to split. `by_draws`: its length is its draws, else its
/// commands (`tune run_multi_start` 2), and the fewest commands are those that make `chunk_min`
/// draws on average (21 packets of ten draws each were the command processor's own part of every
/// run: half of all draws of a view). With plain commands alone the two are the same.
/// `share`: `tune multi_share`.
fn run_chunks(draws: &[u32], by_draws: bool, share: u32, par_min: usize, chunk_min: usize, most: usize) -> Option<(usize, usize)> {
    let n = draws.len();
    let length = if by_draws { draws.iter().map(|&d| d as usize).sum() } else { n };
    // (Cut inside its packets, `share_places`: more chunks than commands.)
    if by_draws && shares(draws, share) {
        let chunks = most.min(length / chunk_min);
        return (length >= par_min && chunks >= 2).then_some((chunks, 1));
    }
    let chunks = most.min(length / chunk_min).min(n);
    (length >= par_min && chunks >= 2).then(|| (chunks, (chunk_min * n).div_ceil(length).clamp(1, n / chunks)))
}

/// The first commands that make `share` of all draws: how many, in [min, max].
fn commands_for_share(draws: &[u32], share: f64, min: usize, max: usize) -> usize {
    let want = draws.iter().map(|&d| d as f64).sum::<f64>() * share;
    let mut sum = 0.0;
    let k = draws.iter().take_while(|&&d| {
        sum += d as f64;
        sum <= want + 0.5
    });
    k.count().clamp(min, max)
}

/// Keep the same number of chunks, but queue the main CP's share too. No empty chunks.
fn recording_split(n: usize, chunks: usize, min: usize, weight: f64, whole: bool) -> (usize, usize) {
    if whole { (0, chunks) }
    else {
        let workers = chunks - 1;
        (((n as f64 * weight / (weight + workers as f64)).round() as usize).clamp(min, n - workers * min), workers)
    }
}

/// A split run's chunks (`Cp::plan_chunks`): the main command processor's command count,
/// each worker chunk's first command and start, their start states, the state at the run's
/// end (`tune past_runs`) with the SH registers its indirect draws set, and the signature
/// with the count (`tune par_cost`).
struct PlanChunks {
    main_n: usize,
    firsts: Vec<usize>,
    starts: Vec<super::par::Place>,
    states: Vec<Box<ChunkState>>,
    end_state: Option<ChunkState>,
    end_unknown: Vec<u32>,
    sig: u64,
    /// What the split went by and each chunk's share of it (`par::Laps`).
    est: (usize, Vec<f64>),
}

/// The next parallel run planned before the run recorded past is collected (`Cp::plan_ahead`,
/// since 2026-11-18): made at the stop "next run" while that run's chunks may still record,
/// taken by `par_plan` when it plans the same run in the same command buffer and submission
/// from the same state.
struct PrePlan {
    from: u64,
    end: u64,
    buf: usize,
    sub: u64,
    start: ChunkState,
    scan: PlanScan,
    chunks: PlanChunks,
}

/// Runs planned ahead (`Cp::plan_ahead`): [made, taken, not taken (another run, a dropped
/// stretch, another state), ns making them].
static PLAN_AHEAD: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The graphics command processor recording past a parallel run before
/// collecting its chunks (`Cp::past_start`): the run, and what is put back
/// if what it recorded past the run is dropped.
struct Past {
    pr: ParRun,
    end_state: ChunkState,
    end_unknown: Vec<u32>,
    /// Whether it may go on into the submission's later command buffers.
    across: bool,
    /// The region the run lies in (`Cp::region`).
    region: (u64, u64),
    stack: Vec<Vec<u32>>,
    markers: Vec<String>,
    pred: Option<Pred>,
    fence_pending: bool,
    began: Instant,
}

/// The graphics command processor recording past a wait on a label a
/// compute queue wrote last (`Cp::past_wait_start`): the wait, and what is
/// put back if what it recorded past it is dropped.
struct PastWait {
    control: u32,
    a: u64,
    wide: bool,
    reference: u64,
    mask: u64,
    /// The wait's packet, the command buffer holding it and its
    /// submission, and the region it lies in (`Cp::region`).
    at: u64,
    buf: usize,
    sub: u64,
    region: (u64, u64),
    state: ChunkState,
    stack: Vec<Vec<u32>>,
    markers: Vec<String>,
    pred: Option<Pred>,
    fence_pending: bool,
    began: Instant,
    /// Packets since the label was last looked at.
    ticks: u32,
    /// Held runs (`tune held_runs`): the stretch's share of front end 2's uploads (`par::
    /// new_run_id`; 0: none) and the part the command processor records now (`Exec::
    /// fe2_share`); the commit's segments in program order; per worker (`par::Pool::get`), the
    /// batches of collected chunks its executor holds; held runs planned.
    share: u64,
    part: u32,
    segs: Vec<HeldSeg>,
    counts: Vec<usize>,
    runs: u32,
    /// The share is in use (from the stretch's first held run: `Cp::par_plan`).
    sharing: bool,
}

/// A segment of a stretch's held work, in program order (`Cp::held_commit`): the command
/// processor's closed batches up to this count, or a held run's chunk (its worker and its
/// batches, the first ones that worker's executor holds after earlier segments').
enum HeldSeg {
    Cp(usize),
    Chunk(usize, usize),
}

/// Held runs (`tune held_runs`): [runs planned, worker chunks, chunks stopped, chunk batches
/// submitted at commits, ns waited for chunks, runs cancelled, stretches with held runs
/// committed, dropped, commands planned for the workers, batches left in workers' executors at
/// a commit (none expected), runs not planned (fast clears pending, indirect arguments its held
/// work writes), plannings that stopped the stretch, the stretch's own fast clears applied at a
/// held run's start, chunks collected after their stretch settled, of them dropped, stretches
/// without held runs by the backoff].
pub static HELD_RUNS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

/// Recording past label waits (`Cp::past_wait_ok`): [stretches begun,
/// committed, dropped, commands recorded past the waits, ns from a wait to
/// its settling, settled once the label was promised, settled at a stop,
/// ns the stops waited for the label].
pub static PAST_WAITS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Label polls of stretches past label waits kept at their settle (`Cp::past_wait_settle`):
/// [polls kept, stretches they would have dropped].
pub static PAST_POLLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PAST_WAIT_STOPS: parking_lot::Mutex<Vec<(&'static str, u64)>> = parking_lot::Mutex::new(Vec::new());
static PAST_WAIT_DROPS: parking_lot::Mutex<Vec<(&'static str, u64)>> = parking_lot::Mutex::new(Vec::new());
/// The graphics CP's waits on labels queue 0x50 wrote last that did not pass at once and were
/// not gone past, by the first condition of `past_wait_ok` that failed (`past_wait_not`).
static PAST_WAIT_NOT: parking_lot::Mutex<Vec<(&'static str, u64)>> = parking_lot::Mutex::new(Vec::new());
/// Held runs' chunks collected after their stretch settled and dropped, by reason (`Cp::unheld_collect`).
static HELD_DROPS: parking_lot::Mutex<Vec<(&'static str, u64)>> = parking_lot::Mutex::new(Vec::new());

fn note_why(l: &parking_lot::Mutex<Vec<(&'static str, u64)>>, why: &'static str) {
    let mut g = l.lock();
    match g.iter_mut().find(|x| x.0 == why) {
        Some(x) => x.1 += 1,
        None => g.push((why, 1)),
    }
}

/// Clears the statistics of recording past label waits (`profile reset`).
pub fn past_wait_reset() {
    for c in PAST_WAITS.iter().chain(PAST_POLLS.iter()) {
        c.store(0, Ordering::Relaxed);
    }
    PAST_SKIPPED.store(0, Ordering::Relaxed);
    PAST_WAIT_STOPS.lock().clear();
    PAST_WAIT_DROPS.lock().clear();
    PAST_WAIT_NOT.lock().clear();
    HELD_DROPS.lock().clear();
    for c in HELD_RUNS.iter().chain(super::exec::HELD_RUN_STOPS.iter()).chain(super::exec::PAST_REPAIRS.iter()) {
        c.store(0, Ordering::Relaxed);
    }
}

/// Per label address gone past: (its stretches' recent drop rate in 1/1024,
/// waits not gone past since the last probe) (`tune past_backoff`).
static PAST_BACKOFF: parking_lot::Mutex<Option<HashMap<u64, (u32, u32)>>> = parking_lot::Mutex::new(None);
/// Waits not gone past because their label's stretches were dropped.
static PAST_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Whether a wait on label `a` may be gone past: while most of its recent
/// stretches were dropped, only every `past_backoff`-th wait (a probe).
fn past_backoff_pass(a: u64) -> bool {
    let probe = super::tune::past_backoff() as u32;
    if probe == 0 {
        return true;
    }
    let mut g = PAST_BACKOFF.lock();
    let Some(e) = g.as_mut().and_then(|m| m.get_mut(&(a & !7))) else { return true };
    if e.0 < 512 {
        return true;
    }
    e.1 += 1;
    if e.1 >= probe {
        e.1 = 0;
        return true;
    }
    PAST_SKIPPED.fetch_add(1, Ordering::Relaxed);
    false
}

/// Per label address: the recent drop rate of its stretches with held runs (1/1024) and
/// stretches without them since the last probe (`tune held_runs`): a label whose stretches
/// drop with held runs (they read further ahead than the command processor alone, e.g. what
/// queue 0x50 writes before its label at Castlewall Front) goes on without them, probing every
/// 16th stretch.
static HELD_BACKOFF: parking_lot::Mutex<Option<HashMap<u64, (u32, u32)>>> = parking_lot::Mutex::new(None);

/// Whether a stretch past a wait on label `a` may plan held runs (`HELD_BACKOFF`).
fn held_backoff_pass(a: u64) -> bool {
    let mut g = HELD_BACKOFF.lock();
    let Some(e) = g.as_mut().and_then(|m| m.get_mut(&(a & !7))) else { return true };
    if e.0 < 512 {
        return true;
    }
    e.1 += 1;
    if e.1 >= 16 {
        e.1 = 0;
        return true;
    }
    HELD_RUNS[15].fetch_add(1, Ordering::Relaxed);
    false
}

/// A stretch with held runs past a wait on label `a` was dropped or committed (`HELD_BACKOFF`).
fn held_backoff_note(a: u64, dropped: bool) {
    let mut g = HELD_BACKOFF.lock();
    let e = g.get_or_insert_with(HashMap::new).entry(a & !7).or_insert((0, 0));
    e.0 = e.0 * 3 / 4 + if dropped { 256 } else { 0 };
}

/// A stretch past a wait on label `a` was dropped (`dropped`) or committed:
/// the label's drop rate, each outcome weighing a fourth.
fn past_backoff_note(a: u64, dropped: bool) {
    let mut g = PAST_BACKOFF.lock();
    let e = g.get_or_insert_with(HashMap::new).entry(a & !7).or_insert((0, 0));
    e.0 = e.0 * 3 / 4 + if dropped { 256 } else { 0 };
}

/// Per label address gone past: the CPU reads of its dropped stretches that
/// other queues wrote meanwhile (most recent last, at most PAST_CONFLICTS_MAX;
/// e.g. the indirect arguments of particle draws queue 0x50 writes before
/// its label). A later stretch past a wait on that label stops before such
/// a read and settles once the label passes, keeping what it recorded, where
/// reading it would drop the stretch (FINDINGS.md 2026-10-27 late night).
/// Each with the flip it was learned at and its hold's doublings: past its
/// hold (`tune past_conflict_hold` flips, doubled each time the same read
/// drops a stretch again, up to 32x) a stretch goes past it again (a
/// conflict learned once, e.g. during a load, stopped every later stretch:
/// 0-271 stops a window by boot, ~1 ms each, FINDINGS.md 2026-10-29).
static PAST_CONFLICTS: parking_lot::Mutex<Option<HashMap<u64, Vec<PastConflict>>>> = parking_lot::Mutex::new(None);
const PAST_CONFLICTS_MAX: usize = 16;

/// `DS_LIST_DUMP` and `DS_LIST_DUMP_FROM` (`Cp::list_dump_before`).
fn list_dump() -> Option<(&'static str, u64)> {
    static D: std::sync::OnceLock<Option<(String, u64)>> = std::sync::OnceLock::new();
    D.get_or_init(|| {
        let dir = std::env::var("DS_LIST_DUMP").ok().filter(|v| !v.is_empty())?;
        Some((dir, std::env::var("DS_LIST_DUMP_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(2800)))
    })
    .as_ref()
    .map(|(d, f)| (d.as_str(), *f))
}

#[derive(Clone, Copy)]
struct PastConflict {
    read: (u64, u64),
    learned: u64,
    level: u32,
}

fn past_conflicts_note(a: u64, reads: &[(u64, u64)]) {
    if reads.is_empty() {
        return;
    }
    let frame = super::FRAMES.load(Ordering::Relaxed);
    let mut g = PAST_CONFLICTS.lock();
    let v = g.get_or_insert_with(HashMap::new).entry(a & !7).or_default();
    for &r in reads {
        let level = match v.iter().position(|c| c.read == r) {
            Some(i) => (v.remove(i).level + 1).min(5),
            None => 0,
        };
        v.push(PastConflict { read: r, learned: frame, level });
    }
    if v.len() > PAST_CONFLICTS_MAX {
        let n = v.len() - PAST_CONFLICTS_MAX;
        v.drain(..n);
    }
}

/// Whether `reads` overlap a read that dropped a stretch past a wait on
/// label `a` within its hold.
fn past_conflicts_hit(a: u64, reads: &[(u64, u64)]) -> bool {
    let g = PAST_CONFLICTS.lock();
    let Some(v) = g.as_ref().and_then(|m| m.get(&(a & !7))) else { return false };
    let (hold, frame) = (super::tune::past_conflict_hold(), super::FRAMES.load(Ordering::Relaxed));
    reads.iter().any(|&(x, n)| v.iter().any(|c| x < c.read.0 + c.read.1 && c.read.0 < x + n && (hold == 0 || frame < c.learned + (hold << c.level))))
}

/// The counters at the frame window's start (`past_wait_window_clause`).
static PAST_WINDOW: parking_lot::Mutex<Option<[u64; 9]>> = parking_lot::Mutex::new(None);

/// The frame window's stretches past label waits per flip, how many were
/// dropped and settled at a stop, and their commands: one clause of the
/// `frames at` line ("" without stretches).
pub fn past_wait_window_clause(flips: u64) -> String {
    let now: [u64; 9] = std::array::from_fn(|i| if i < 8 { PAST_WAITS[i].load(Ordering::Relaxed) } else { PAST_SKIPPED.load(Ordering::Relaxed) });
    let Some(w0) = PAST_WINDOW.lock().replace(now) else { return String::new() };
    let d: [u64; 9] = std::array::from_fn(|i| now[i].saturating_sub(w0[i]));
    if d[0] == 0 && d[8] == 0 {
        return String::new();
    }
    let flips = flips.max(1) as f64;
    format!(
        "; past label waits per flip: {:.1} stretches ({:.1} dropped, {:.1} settled at a stop), {:.0} commands each, {:.1} waits not gone past after drops",
        d[0] as f64 / flips,
        d[2] as f64 / flips,
        d[6] as f64 / flips,
        d[3] as f64 / d[0].max(1) as f64,
        d[8] as f64 / flips
    )
}

/// One status line ("" before any stretch past a label wait).
pub fn past_wait_status() -> String {
    let p = |i: usize| PAST_WAITS[i].load(Ordering::Relaxed);
    if p(0) == 0 {
        return String::new();
    }
    let list = |l: &parking_lot::Mutex<Vec<(&'static str, u64)>>| {
        let mut v = l.lock().clone();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        v.iter().map(|(w, n)| format!("{w} {n}")).collect::<Vec<_>>().join(", ")
    };
    let n = p(0).max(1) as f64;
    format!(
        "    recording past label waits: {} stretches, {} committed, {} dropped ({}; {} waits not gone past after drops), {} commands recorded past the waits ({:.1} each), {:.0} us from a wait to its settling; settled once promised {}, at a stop {} ({}; {:.0} us waited for the label there on average); checked again at their label for a later epoch {} ({} ranges, {} stale, {:.0} us each); hot pages of small bindings uploaded as they are when the stretch runs: {} runs, {} pages\n",
        p(0),
        p(1),
        p(2),
        list(&PAST_WAIT_DROPS),
        PAST_SKIPPED.load(Ordering::Relaxed),
        p(3),
        p(3) as f64 / n,
        p(4) as f64 / 1e3 / n,
        p(5),
        p(6),
        list(&PAST_WAIT_STOPS),
        p(7) as f64 / 1e3 / p(6).max(1) as f64,
        super::exec::PAST_CHECKS[0].load(Ordering::Relaxed),
        super::exec::PAST_CHECKS[1].load(Ordering::Relaxed),
        super::exec::PAST_CHECKS[2].load(Ordering::Relaxed),
        super::exec::PAST_CHECKS[3].load(Ordering::Relaxed) as f64 / 1e3 / super::exec::PAST_CHECKS[0].load(Ordering::Relaxed).max(1) as f64,
        super::exec::PAST_HOT[0].load(Ordering::Relaxed),
        super::exec::PAST_HOT[1].load(Ordering::Relaxed)
    ) + &{
        let l = list(&PAST_WAIT_NOT);
        if l.is_empty() {
            String::new()
        } else {
            format!("    the graphics CP's waits on queue 0x50's labels not gone past, by why: {l}
")
        }
    } + &{
        let r = |i: usize| super::exec::PAST_REPAIRS[i].load(Ordering::Relaxed);
        if r(0) == 0 {
            String::new()
        } else {
            format!("    stale pages uploaded before their stretch (`tune past_repair`): {} stretches, {} runs, {} pages\n", r(0), r(1), r(2))
        }
    } + &{
        let d = |i: usize| super::exec::DROPPED_UP[i].load(Ordering::Relaxed);
        if d(0) == 0 {
            String::new()
        } else {
            format!("    chunks dropped at their turn with uploads: {}, of them {} with pages still lacking, uploaded before the next chunk's turn ({} pages)\n", d(0), d(1), d(2))
        }
    } + &{
        let k = |i: usize| super::exec::KEPT_PARTS[i].load(Ordering::Relaxed);
        if k(0) + k(1) + k(2) == 0 {
            String::new()
        } else {
            format!("    chunks with copies over earlier writes (`tune keep_parts`): {} went on, without them for {} pages and with them for {} that lacked; of these {} dropped for another reason; {} had a lacking page not in guest memory yet, {} could not be changed ({} copy on the compute queue, {} have no list, {} hold copies not told apart)\n", k(0), k(3), k(5), k(4), k(1), k(2), k(6), k(7), k(2).saturating_sub(k(6) + k(7)))
        }
    } + &{
        let k = |i: usize| PAST_POLLS[i].load(Ordering::Relaxed);
        if k(1) == 0 {
            String::new()
        } else {
            format!("    label waits passed on memory kept at their stretch's settle: {} waits in {} stretches a batch submitted meanwhile would have dropped\n", k(0), k(1))
        }
    } + &{
        let n = super::exec::COMMITS_AFTER.load(Ordering::Relaxed);
        if n == 0 { String::new() } else { format!("    committed stretches whose first batch waits for their label's writer: {n}\n") }
    } + &held_runs_line()
}

/// The held runs' clause of the status ("" without any).
fn held_runs_line() -> String {
    let h = |i: usize| HELD_RUNS[i].load(Ordering::Relaxed);
    if h(0) == 0 && h(10) == 0 && h(11) == 0 {
        return String::new();
    }
    format!(
        "    held runs (`tune held_runs`): {} runs planned in stretches ({} worker chunks, {} commands planned for them; {:.0} us waited for a chunk on average), {} chunks stopped, {} runs cancelled, {} runs not planned (clears pending or arguments of its held work), {} plannings stopped the stretch; stretches with held runs: {} committed, {} dropped; {} chunk batches submitted at commits ({} left in the workers' executors); chunks stopped reading held work before their run {}, using an image it clears {} or overwrote {} ({} of its fast clears applied at a run's start); chunks collected after their stretch settled {} ({} dropped: {}); stretches without held runs after drops {}\n",
        h(0),
        h(1),
        h(8),
        h(4) as f64 / 1e3 / h(1).max(1) as f64,
        h(2),
        h(5),
        h(10),
        h(11),
        h(6),
        h(7),
        h(3),
        h(9),
        super::exec::HELD_RUN_STOPS[0].load(Ordering::Relaxed),
        super::exec::HELD_RUN_STOPS[1].load(Ordering::Relaxed),
        super::exec::HELD_RUN_STOPS[2].load(Ordering::Relaxed),
        h(12),
        h(13),
        h(14),
        {
            let mut v = HELD_DROPS.lock().clone();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            v.iter().map(|(w, n)| format!("{w} {n}")).collect::<Vec<_>>().join(", ")
        },
        h(15)
    )
}

/// Two command-processor states are the same (registers past the shorter
/// one's held count zero), SH registers `sh_skip` left out.
fn chunk_states_equal(a: &ChunkState, b: &ChunkState, sh_skip: &[u32]) -> bool {
    let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::StateChange);
    let same = |x: &[u32], y: &[u32]| {
        let m = x.len().min(y.len());
        x[..m] == y[..m] && x[m..].iter().all(|&v| v == 0) && y[m..].iter().all(|&v| v == 0)
    };
    let sh = if sh_skip.is_empty() {
        same(&a.regs.sh, &b.regs.sh)
    } else {
        let n = a.regs.sh.len().max(b.regs.sh.len());
        (0..n).all(|i| sh_skip.contains(&(i as u32)) || a.regs.sh.get(i).copied().unwrap_or(0) == b.regs.sh.get(i).copied().unwrap_or(0))
    };
    same(&a.regs.ctx, &b.regs.ctx)
        && sh
        && same(&a.regs.uc, &b.regs.uc)
        && a.control == b.control
}

/// Commands per chunk at least (a third of `tune par_min`, the commands a
/// run needs to be split, when that is below 192), and at most per
/// parallel run.
const PAR_CHUNK_MIN: usize = 64;
const PAR_MAX: usize = 8192;

/// `Cp::run_pass`, `Cp::compute_pass`: a timestamp, a label wait (met in
/// memory), a CP write, a label wait met by a write earlier in the run.
const RUN_PASS_TS: u8 = 1;
const RUN_PASS_WAIT: u8 = 2;
const COMPUTE_PASS_WRITE: u8 = 3;
const RUN_PASS_WAIT_OWN: u8 = 4;
/// A plain label (`plain_label`).
const RUN_PASS_LABEL: u8 = 5;

/// The label a RELEASE_MEM writes (address, value, bytes) when it is plain: at the bottom of the
/// pipe (event 0x28), with no cache action (GCR_CNTL) and no interrupt. Nothing but a wait on the
/// label orders anything after it, and nothing waits for what the caches hold at it.
fn plain_label(r: &ir::Release) -> Option<(u64, u64, u8)> {
    r.plain_label().filter(|l| valid(l.0, 8))
}

/// Runs' held packets (`Cp::run_pass`, `Cp::compute_pass`): CP writes
/// workers performed, label waits passed by split runs (their effect
/// applied when planned), timestamps and label waits workers recorded in
/// their chunks.
pub static RUN_PASSED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The status line's part for `RUN_PASSED` (empty while it counted nothing).
pub fn run_passed_line() -> String {
    let v: Vec<u64> = RUN_PASSED.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if v.iter().all(|&x| x == 0) {
        return String::new();
    }
    format!("; runs' held packets: label waits passed when planned {}, timestamps recorded by workers {}, label waits passed by workers {}, CP writes performed by workers {} (chunks stopped reading an earlier chunk's {}); batches of labels and stamps kept open into a run {}", v[1], v[2], v[3], v[0], super::exec::RUN_WRITE_STOPS.load(Ordering::Relaxed), PRE_RUN_KEPT.load(Ordering::Relaxed)) + &plan_ahead_part() + &gfx_handshakes_part()
}

/// `tune gfx_handshakes` (off by default): the graphics queue's runs go on through
/// its own handshakes, as the compute queues' do (`par_event`, `Cp::compute_pass`): a wait for
/// a plain label the run itself writes before it (a worker orders its later work after that
/// write, as `Cp::wait` does on the recording batch's own value), acquires, partial flushes
/// and cache actions (`gfx_run_event`). GTA 6 follows nearly every compute job on its graphics
/// queue with RELEASE_MEM of a counter, a wait for that value and an acquire: ~300 a flip,
/// each of which ended a run, most runs there one to three commands long.
///
/// What such a handshake is for on the console comes after it: the command processor reading
/// what the job wrote, an indirect draw's arguments above all. A chunk that read them before
/// the job's chunk had its turn is dropped at its own (`par::commit`), and so would be every
/// later chunk of the run that reads them. So a run ends before an indirect draw whose
/// arguments lie on a page such a read was found on before (`HS_ARG_PAGES`), once it holds a
/// dispatch: the next run starts with the job submitted, and its draws take the arguments on
/// the GPU while that work is unfinished (`Exec::args_pending`) or wait for it.
fn gfx_handshakes() -> bool {
    super::tune::gfx_handshakes() && super::fe2::on()
}

/// A packet a graphics run holds with `gfx_handshakes`: an acquire, a partial flush or a cache
/// action (`w0`: its first word, `n` its length). Each orders GPU work, which barriers do
/// here, and a later CP write after it (`Cp::fence_pending`, taken over at the chunk's
/// collection). Not the occlusion counters' dumps: the CPU writes those, each greater than
/// the one before, in the order the packets are met.
fn gfx_run_event(op: u32, n: u64, w0: u32) -> bool {
    match op {
        op::ACQUIRE_MEM => gfx_handshakes(),
        op::EVENT_WRITE => !(matches!(w0 & 0x3F, ZPASS_DONE | PIXEL_PIPE_STAT_DUMP) && n >= 3) && gfx_handshakes(),
        _ => false,
    }
}

/// `gfx_handshakes`: the pages of indirect draws' arguments that the CPU read while work of
/// the graphics queue recorded before the draw, and not yet done, was to write them.
static HS_ARG_PAGES: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());
/// How many `HS_ARG_PAGES` holds (read without the lock).
static HS_ARG_COUNT: AtomicU64 = AtomicU64::new(0);
const HS_ARG_PAGES_MAX: usize = 256;
/// `gfx_handshakes`: own-label waits held in runs when planned, passed by workers, not passed
/// by a worker (its chunk stopped there); acquires and events held in runs when planned; runs
/// ended before an indirect draw at known arguments.
static HS_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Notes the page of an indirect draw's arguments at `a` (`HS_ARG_PAGES`).
fn hs_arg_learn(a: u64) {
    if !gfx_handshakes() {
        return;
    }
    let mut g = HS_ARG_PAGES.lock();
    for page in [a >> 12, (a + 19) >> 12] {
        if g.len() < HS_ARG_PAGES_MAX && !g.contains(&page) {
            g.push(page);
        }
    }
    HS_ARG_COUNT.store(g.len() as u64, Ordering::Relaxed);
}

/// Whether an indirect draw's arguments at `a` lie on a page of `HS_ARG_PAGES`.
fn hs_arg_known(a: u64) -> bool {
    if HS_ARG_COUNT.load(Ordering::Relaxed) == 0 {
        return false;
    }
    let g = HS_ARG_PAGES.lock();
    g.contains(&(a >> 12)) || g.contains(&((a + 19) >> 12))
}

/// The runs' status line's part for `gfx_handshakes` (empty while it is off).
fn gfx_handshakes_part() -> String {
    if !gfx_handshakes() {
        return String::new();
    }
    let v: Vec<u64> = HS_STATS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!("; graphics runs through handshakes (`DS_GFX_HANDSHAKES`): own-label waits held when planned {}, passed by workers {}, not passed by a worker {}; acquires and events held {}; runs ended before an indirect draw at arguments read too early before {} ({} pages known)", v[0], v[1], v[2], v[3], v[4], HS_ARG_COUNT.load(Ordering::Relaxed))
}

/// The runs' status line's part for `PLAN_AHEAD` (empty while none was made).
fn plan_ahead_part() -> String {
    let v: Vec<u64> = PLAN_AHEAD.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if v[0] == 0 {
        return String::new();
    }
    format!("; runs planned ahead {} ({:.1} us each), taken {}, not taken {}", v[0], v[3] as f64 / v[0] as f64 / 1e3, v[1], v[2])
}

/// Batches with no command, writing labels and stamps only, that went on as
/// the graphics command processor's own part of a run (`Cp::par_plan`).
pub static PRE_RUN_KEPT: AtomicU64 = AtomicU64::new(0);

/// Command-buffer ends that left the batch open (`tune cmdbuf_merge`).
pub static CMDBUF_MERGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn is_command(op: u32) -> bool {
    matches!(op, op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT)
}

/// Whether the label wait `w` is for the value its run wrote last to that
/// label (`labels`: address, value, bytes; `gfx_handshakes`).
fn own_label_wait(w: &ir::Wait, labels: &[(u64, u64, u8)]) -> bool {
    let (a, wide) = (w.at.address, w.at.wide);
    if !w.at.compares_memory() {
        return false;
    }
    let Some(&(_, v, bytes)) = labels.iter().find(|l| l.0 == a) else { return false };
    if wide && bytes < 8 {
        return false;
    }
    w.test.satisfied(if wide { v } else { v & 0xFFFF_FFFF })
}

/// The operation of a private packet other than a debug marker (`p`: its payload words).
fn private_op(node: &Node, p: &dyn Fn(u64) -> u32) -> Option<u32> {
    (node.opcode() == op::NOP && !matches!(node.op, Op::Nop | Op::Marker(_))).then(|| p(1))
}

/// The SH register an indirect draw's start instance goes to: the one its packet names, else the
/// bound vertex program's own (0: none).
fn start_instance_register(named: u32, sh: &[u32], ctx: &[u32]) -> u32 {
    if named != 0 {
        return named;
    }
    crate::hle::libs::agc::instance_offset_slot(super::shaders::ngg_addr_of(&ScanRegs { sh, ctx })).map_or(0, |s| 0x8C + s)
}

/// Indirect draws whose record, read by the CPU, named a [base vertex, first instance] that no
/// register of the program takes (`firsts_taken`), counted with `tune record_firsts` 0 too.
pub static FIRSTS_UNTAKEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(test)]
thread_local! {
    /// The draws this thread's command processors made.
    static DRAWN: std::cell::RefCell<Vec<super::exec::DrawArgs>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Registers changed by `Cp::put_base_word`.
pub static BASE_WORDS: AtomicU64 = AtomicU64::new(0);

/// Whether an indirect draw's [base vertex, first instance] reach its vertex program: the command
/// processor writes them to the registers the packet names, or, where it names none, to those the
/// program's shader object declares (`slots`); the vertex index and the instance id count from 0
/// without them. A record may hold anything in a word nobody takes: one made for a dispatch
/// ([groups, 1, 1, 0]) and drawn as well has 1 for its first vertex, and starting there the draw
/// missed its first point. Taken as before where the program's slots are not known.
fn firsts_taken(named: ir::Locations, slots: guest_gpu::shader_metadata::DrawSlots) -> [bool; 2] {
    [
        named.base_vertex != 0 || slots.base_vertex.is_some() || !slots.known,
        named.start_instance != 0 || slots.start_instance.is_some() || !slots.known,
    ]
}

/// The SH register an indirect draw's base vertex goes to and what is written there: the register
/// its packet names gets `bv`. Where it names none (our Agc builders), the draw made from the record
/// carries the base vertex, so the vertex ids have it: the slot in which the bound program adds one
/// itself gets 0. ((0, _): none.) Left alone it held whatever the title's data was there before:
/// Resident Evil Requiem's programs added that to every vertex id, read past their buffers, and the
/// screen stayed black.
fn base_vertex_write(named: u32, bv: u32, sh: &[u32], ctx: &[u32]) -> (u32, u32) {
    if named != 0 {
        return (named, bv);
    }
    let addr = super::shaders::ngg_addr_of(&ScanRegs { sh, ctx });
    let Some(slot) = crate::hle::libs::agc::base_vertex_slot(addr) else { return (0, 0) };
    // (The word itself, and the draw is made without it: `Cp::put_base_word`.)
    (0x8C + slot, if bv != 0 && base_in_register(addr, slot) { bv } else { 0 })
}

/// Whether indirect draws of the vertex program at `addr` get their base vertex in the register it
/// declares (user-data word `slot`) and start at vertex 0, as on the console, rather than carry it
/// (`tune base_word`).
fn base_in_register(addr: u64, slot: u32) -> bool {
    match super::tune::base_word() {
        0 => false,
        1 => !super::shaders::base_vertex_added(addr, slot),
        _ => true,
    }
}

/// Packets that leave a run open (state only; see `Cp::scan_commands`).
/// Flushes and cache actions that compute queues' parallel runs keep inside
/// them (front end 2: their chunks keep a barrier in the batch and order
/// later CP writes after the GPU work; the graphics queue's end its runs).
fn par_event(op: u32, compute: bool) -> bool {
    compute && matches!(op, op::EVENT_WRITE | op::ACQUIRE_MEM) && super::fe2::on()
}

/// Whether a compute queue's packet orders the work after it behind the work before it, or may
/// (`tune title_order`). Listed are the packets that surely order nothing; every other one counts
/// as ordering, known to or not:
/// - registers set from the packet's own words, index state, a dispatch, a NOP, a marker: the
///   hardware goes on without waiting for earlier dispatches;
/// - not registers loaded from memory: the title must have waited for whoever wrote them;
/// - ACQUIRE_MEM, EVENT_WRITE of any event (partial flushes, cache actions), PFP_SYNC_ME: they are
///   what the title orders with;
/// - RELEASE_MEM with or without a cache action: a label another queue or the CPU may wait for;
/// - WAIT_REG_MEM: what it waited for may be this queue's own work;
/// - WRITE_DATA, COPY_DATA, DMA: the CP's own writes, which later work may be told by;
/// - branches, buffers, predicates, flips: the CP reads memory there, or the frame ends.
///
/// (A queue's end needs no entry: each batch writes its shadows back when it is submitted.)
fn orders(op: &Op) -> bool {
    use ir::State;
    match op {
        Op::State(s) => matches!(s, State::Load { .. }),
        Op::Dispatch(_) | Op::Nop | Op::Marker(_) => false,
        _ => true,
    }
}

#[test]
fn every_kind_of_packet_that_may_order_does() {
    let kind = |opcode: u32, words: &[u32]| {
        let h = 3 << 30 | (words.len() as u32 - 1) << 16 | opcode << 8;
        orders(&ir::decode(0x1000, h, words.len() as u64, &|i| words.get(i as usize).copied().unwrap_or(0)).op)
    };
    // The title's own ordering.
    assert!(kind(op::ACQUIRE_MEM, &[0; 7]));
    assert!(kind(op::EVENT_WRITE, &[0x407]), "CS_PARTIAL_FLUSH");
    assert!(kind(op::EVENT_WRITE, &[0x16]), "a cache event");
    assert!(kind(op::EVENT_WRITE, &[0x3f]), "an event of no known meaning");
    assert!(kind(op::PFP_SYNC_ME, &[0]));
    // Labels: with a cache action, and a plain one another queue may wait for.
    assert!(kind(op::RELEASE_MEM, &[0x528 | 1 << 12, 1 << 29, 0x1000, 1, 7, 0, 0]));
    assert!(kind(op::RELEASE_MEM, &[0x528, 1 << 29, 0x1000, 1, 7, 0, 0]));
    assert!(kind(op::WAIT_REG_MEM, &[0x13, 0x1000, 1, 1, 0xffff_ffff, 4]));
    assert!(kind(op::WAIT_REG_MEM64, &[0x13, 0x1000, 1, 1, 0, 0xffff_ffff, 0xffff_ffff, 4]));
    // The CP's own writes and reads.
    assert!(kind(op::WRITE_DATA, &[5 << 8, 0x1000, 1, 7]));
    assert!(kind(op::COPY_DATA, &[1 | 1 << 8, 0x1000, 1, 0x2000, 1]));
    assert!(kind(op::DMA_DATA, &[0; 6]));
    assert!(kind(op::LOAD_SH_REG_INDEX, &[0x1000, 1, 0, 2]));
    assert!(kind(op::INDIRECT_BUFFER, &[0x1000, 1, 16]));
    assert!(kind(op::COND_EXEC, &[0x1000, 1, 0, 4]));
    assert!(kind(0xF1, &[0]), "an opcode nobody knows");
    // What orders nothing.
    assert!(!kind(op::DISPATCH_DIRECT, &[1, 1, 1, 1]));
    assert!(!kind(op::DISPATCH_INDIRECT, &[0, 1]));
    assert!(!kind(op::SET_SH_REG, &[0x240, 1, 2]));
    assert!(!kind(op::NOP, &[0]));
}

/// Parallel workers of a compute queue's command processor for its
/// synchronization-free runs: four under front end 2 (+6-10% at the vista,
/// FINDINGS.md 2026-10-28 night), none in the old front end (a loss there).
fn compute_workers() -> usize {
    if super::nan_probe::early_on() { return 0; }
    if !super::fe2::on() {
        return 0;
    }
    match super::tune::par_compute() {
        1000 => super::par::workers(),
        v => (v as usize).min(16),
    }
}

fn is_state(op: u32) -> bool {
    matches!(
        op,
        op::SET_CONTEXT_REG
            | op::SET_CONTEXT_REG_INDEX
            | op::SET_SH_REG
            | op::SET_SH_REG_INDEX
            | op::SET_UCONFIG_REG
            | op::SET_UCONFIG_REG_INDEX
            | op::LOAD_CONTEXT_REG_INDEX
            | op::LOAD_SH_REG_INDEX
            | op::LOAD_UCONFIG_REG
            | op::INDEX_TYPE
            | op::INDEX_BASE
            | op::INDEX_BUFFER_SIZE
            | op::NUM_INSTANCES
            | op::CONTEXT_CONTROL
            | op::SET_BASE
    )
}

/// A command the scan ahead saw: its packet address and the preparations
/// handed to the workers.
struct AheadCmd {
    at: u64,
    stages: [Option<Arc<super::ahead::Slot>>; 2],
    /// A draw's baked-state registers (scans for `prefetch_gfx` only).
    gfx: Option<super::exec::GfxRegs>,
}


/// VGT_PRIMITIVE_TYPE, a uconfig register.
const REG_PRIMITIVE_TYPE: u32 = 0x242;

/// The state a scan ahead follows (`Cp::scan_commands`): the context and shader banks whole, of
/// the uconfig bank the primitive type alone.
struct ScanState {
    sh: Vec<u32>,
    ctx: Vec<u32>,
    prim: u32,
    control: ControlState,
}

impl Registers for ScanState {
    type Saved = Vec<u32>;
    fn read(&self, bank: Bank, index: usize) -> u32 {
        match bank {
            Bank::Context => self.ctx.get(index).copied().unwrap_or(0),
            Bank::Shader => self.sh.get(index).copied().unwrap_or(0),
            Bank::Uconfig => if index == REG_PRIMITIVE_TYPE as usize { self.prim } else { 0 },
        }
    }
    #[inline]
    fn write(&mut self, bank: Bank, index: usize, value: u32) {
        let v = match bank {
            Bank::Context => &mut self.ctx,
            Bank::Shader => &mut self.sh,
            Bank::Uconfig => {
                if index == REG_PRIMITIVE_TYPE as usize {
                    self.prim = value;
                }
                return;
            }
        };
        if let Some(r) = v.get_mut(index) {
            *r = value;
        }
    }
    fn replace(&mut self, bank: Bank, words: &[u32]) {
        let v = match bank {
            Bank::Context => &mut self.ctx,
            Bank::Shader => &mut self.sh,
            Bank::Uconfig => {
                self.prim = words.get(REG_PRIMITIVE_TYPE as usize).copied().unwrap_or(0);
                return;
            }
        };
        let n = words.len().min(v.len());
        v[..n].copy_from_slice(&words[..n]);
        v[n..].fill(0);
    }
    fn save_context(&self) -> Vec<u32> {
        self.ctx.clone()
    }
    fn restore_context(&mut self, saved: Vec<u32>) {
        self.ctx = saved;
    }
    fn control(&self) -> &ControlState {
        &self.control
    }
    fn control_mut(&mut self) -> &mut ControlState {
        &mut self.control
    }
}

/// Register view of a scan ahead: the command processor's register files
/// with the writes of the packets scanned so far.
struct ScanRegs<'a> {
    sh: &'a [u32],
    ctx: &'a [u32],
}

impl super::shaders::RegRead for ScanRegs<'_> {
    fn sh(&self, i: u32) -> u32 {
        self.sh.get(i as usize).copied().unwrap_or(0)
    }
    fn ctx(&self, a: u32) -> u32 {
        self.ctx.get(((a - 0x28000) / 4) as usize).copied().unwrap_or(0)
    }
}

/// SET_PREDICATION (as Agc encodes it: control = operation << 16 |
/// wait << 12 | condition << 8, address, dwords covered).
#[derive(Clone, Copy, Debug)]
struct Pred {
    op: u32,
    cond: u32,
    addr: u64,
    count: u32,
}

unsafe fn rd32(a: u64) -> u32 {
    unsafe { std::ptr::read_volatile(::platform::guestspace::host(a as u64) as *const u32) }
}
unsafe fn rd64(a: u64) -> u64 {
    unsafe { std::ptr::read_volatile(::platform::guestspace::host(a as u64) as *const u64) }
}
unsafe fn wr32(a: u64, v: u32) {
    super::precache::invalidate(a, 4);
    unsafe { std::ptr::write_volatile(::platform::guestspace::host(a as u64) as *mut u32, v) }
}
unsafe fn wr64(a: u64, v: u64) {
    super::precache::invalidate(a, 8);
    unsafe { std::ptr::write_volatile(::platform::guestspace::host(a as u64) as *mut u64, v) }
}

fn addr64(lo: u32, hi: u32) -> u64 {
    lo as u64 | ((hi as u64 & 0xFFFF_FFFF) << 32)
}

/// Guest addresses the command processor may touch.
pub(crate) fn valid(a: u64, len: u64) -> bool {
    a >= crate::mem::GUEST_BASE && a.checked_add(len).is_some_and(|e| e <= crate::mem::GUEST_END)
}

/// Whether guest memory [a, a+len) is mapped and readable.
/// (`#[track_caller]`: the memory table's lock waits it causes are counted by its caller, `memlock`.)
#[track_caller]
pub fn guest_readable(a: u64, len: u64) -> bool {
    valid(a, len) && crate::mem::readable(a, len)
}

/// Compute shaders whose dispatches `DS_TRACE_CS` traces.
fn trace_cs_list() -> &'static [u64] {
    static L: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    L.get_or_init(|| std::env::var("DS_TRACE_CS").map(|v| v.split(',').filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default())
}

/// The title's timestamp at `a` written now by the CPU (its page never
/// held by front end 4; the store is a CPU write front end 2's takes find).
/// Returns the value written; `Exec::title_stamp` has it replaced by the GPU's time.
fn cpu_timestamp(a: u64) -> Option<u64> {
    if !valid(a, 8) {
        return None;
    }
    super::fe2::c4_cp_target(a, 8);
    let t = gpu_clock();
    unsafe { wr64(a, t) };
    TS_CPU.fetch_add(1, Ordering::Relaxed);
    Some(t)
}

/// The title's timestamps written (`cpu_timestamp`, COPY_DATA from a clock).
pub static TS_CPU: AtomicU64 = AtomicU64::new(0);

/// COPY_DATA from the GPU clock or a performance counter written when the command processor
/// meets it (default; `DS_TS_COPY_NOW=0`: a CPU effect after the work before it).
fn ts_copy_now() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TS_COPY_NOW").ok().as_deref() != Some("0"))
}

/// The device's clock (the console's 100 MHz ticks) as a function of the host's, so that the
/// title's timestamps and its shaders' `s_memrealtime` are one clock.
///
/// Taken again each second (`DevClock::AGAIN`). The device's ticks need not run at the host's
/// 100 MHz (the evo's: 0.998 ticks per 10 ns, counted as 1), and a reading is only known to lie
/// between the host times before and after it. A new reading therefore sets neither the time nor
/// the rate at once: the clock goes on from where it stands, at the rate that reaches the
/// reading's course one second later (`DevClock::calibrated`). It never steps, and never back
/// (a step back would be a title's negative time step; the old anchor stepped each second, and
/// took the device time at a later host moment). A reading off by more than `DevClock::FAR`
/// (sleep and wake, a counter started anew) is taken at once instead: a new anchor.
#[derive(Clone, Copy, Debug)]
struct DevClock {
    /// Device time (100 MHz units) at `host`.
    dev: f64,
    host: Instant,
    /// Device units per host 10 ns, now.
    rate: f64,
    /// The last reading (device units, host time at its middle) and the rate measured between
    /// the last two.
    read: (f64, Instant),
    measured: f64,
    /// Counts the new anchors (`FAR`): what kept the latest value given knows its clock went.
    anchors: u32,
}

impl DevClock {
    const AGAIN: Duration = Duration::from_secs(1);
    /// A reading further than this from the clock (device units: 0.25 s) is a new anchor.
    const FAR: f64 = 25_000_000.0;

    fn first(dev: u64, at: Instant) -> Self {
        DevClock { dev: dev as f64, host: at, rate: 1.0, read: (dev as f64, at), measured: 1.0, anchors: 0 }
    }

    fn at(&self, now: Instant) -> f64 {
        let ns = now.saturating_duration_since(self.host).as_nanos() as f64;
        self.dev + ns / 10.0 * self.rate
    }

    /// A new reading `dev` taken at `at` (host): the clock bends towards it over `AGAIN`.
    fn calibrated(&mut self, dev: u64, at: Instant) {
        if (dev as f64 - self.at(at)).abs() > Self::FAR {
            *self = DevClock { anchors: self.anchors + 1, measured: self.measured, ..Self::first(dev, at) };
            self.rate = self.measured;
            return;
        }
        let (d0, h0) = self.read;
        let host = at.saturating_duration_since(h0).as_nanos() as f64 / 10.0;
        // (A reading earlier than the last, or within 1 ms of it, measures no rate.)
        if host >= 100_000.0 && dev as f64 > d0 {
            self.measured = ((dev as f64 - d0) / host).clamp(0.5, 2.0);
        }
        self.read = (dev as f64, at);
        let now = self.at(at);
        let span = Self::AGAIN.as_nanos() as f64 / 10.0;
        let target = dev as f64 + span * self.measured;
        // (Between half and twice the measured rate: never stands still, never runs off.)
        self.rate = ((target - now) / span).clamp(0.5 * self.measured, 2.0 * self.measured);
        self.dev = now;
        self.host = at;
    }
}

/// The device clock now and its anchor count (None: shaders read no clock, and timestamps count
/// from the start).
fn device_time() -> Option<(u64, u32)> {
    let div = rdna::translate::shader_clock_div();
    if div == 0 {
        return None;
    }
    static CLOCK: parking_lot::RwLock<Option<DevClock>> = parking_lot::RwLock::new(None);
    let known = *CLOCK.read();
    let now = Instant::now();
    if let Some(c) = known.filter(|c| now.saturating_duration_since(c.read.1) < DevClock::AGAIN) {
        return Some((c.at(now) as u64, c.anchors));
    }
    // (The reading lies between the host's times before and after it: taken at their middle.)
    let before = Instant::now();
    let Some((ticks, _)) = super::hal::calibrate() else { return known.map(|c| (c.at(now) as u64, c.anchors)) };
    let after = Instant::now();
    let at = before + (after - before) / 2;
    let mut g = CLOCK.write();
    match g.as_mut() {
        // (Another thread took a reading meanwhile: its clock stands.)
        Some(c) if c.read.1 >= before => {}
        Some(c) => c.calibrated(ticks / div as u64, at),
        None => *g = Some(DevClock::first(ticks / div as u64, at)),
    }
    let now = Instant::now();
    g.as_ref().map(|c| (c.at(now) as u64, c.anchors))
}

/// `gpu_clock` without `DS_GPU_TIME_DIV`; never earlier than a value it gave before on the same
/// anchor (threads that read it at once may hold readings a moment apart).
fn real_clock() -> u64 {
    let (v, anchors) = device_time().unwrap_or_else(|| ((clock_start().elapsed().as_nanos() / 10) as u64, 0));
    static LAST: AtomicU64 = AtomicU64::new(0);
    static ANCHORS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    not_back(&LAST, &ANCHORS, v, anchors)
}

/// `v`, or the latest value given before on the same anchor when that is later; a new anchor
/// (`anchors` changed) starts the latest value anew, earlier or later.
fn not_back(last: &AtomicU64, seen: &std::sync::atomic::AtomicU32, v: u64, anchors: u32) -> u64 {
    if seen.swap(anchors, Ordering::AcqRel) != anchors {
        last.store(v, Ordering::Release);
        return v;
    }
    last.fetch_max(v, Ordering::AcqRel).max(v)
}

/// GPU timestamp (100 MHz, like the console's GPU clock counter).
pub fn gpu_clock() -> u64 {
    let now = real_clock();
    // `DS_GPU_TIME_DIV=<n>` (a test): the time since the last flip counts for 1/n. Timestamps are
    // written as commands are translated, so a title that sets its render size by its GPU time
    // sees our CPU time.
    static DIV: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    match *DIV.get_or_init(|| std::env::var("DS_GPU_TIME_DIV").ok().and_then(|v| v.parse().ok()).unwrap_or(1)) {
        0 | 1 => now,
        n => {
            let flip = FLIP_CLOCK.load(Ordering::Relaxed).min(now);
            flip + (now - flip) / n
        }
    }
}

fn clock_start() -> Instant {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *START.get_or_init(Instant::now)
}

/// `gpu_clock` unscaled at the last flip (`DS_GPU_TIME_DIV`).
static FLIP_CLOCK: AtomicU64 = AtomicU64::new(0);

pub(super) fn note_flip_clock() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("DS_GPU_TIME_DIV").is_some()) {
        // (From the scaled clock, real time goes on: never backwards.)
        FLIP_CLOCK.store(real_clock(), Ordering::Relaxed);
    }
}

/// Command buffers up to this size are copied when execution starts.
const FETCH_DWORDS: u32 = 512;
/// Payload dwords of each packet of a larger buffer copied when execution
/// reaches the packet (`Cp::run`).
const PACKET_FETCH: usize = 32;

/// A command buffer as the CP fetched it (see `Cp::run`): small buffers are
/// copied, larger ones read from guest memory.
#[derive(Clone)]
struct Fetched {
    base: u64,
    words: Vec<u32>,
    /// Packets the CPU streams behind a REWIND (not scanned ahead).
    live: bool,
}

impl Fetched {
    /// The packet at `at` of header `h` and `n` payload words, for a census (the walks decode in
    /// place).
    #[cold]
    #[inline(never)]
    fn node(&self, at: u64, h: u32, n: u64) -> Node {
        ir::decode(at, h, n, &|i: u64| self.rd(at + 4 * (1 + i)))
    }

    fn new(base: u64, size: u32) -> Fetched {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("DS_CP_FETCH").ok().as_deref() != Some("0"));
        let n = size as usize;
        let words = if on && size > 0 && size <= FETCH_DWORDS && valid(base, 4 * n as u64) { unsafe { std::slice::from_raw_parts(::platform::guestspace::host(base as u64) as *const u32, n) }.to_vec() } else { Vec::new() };
        Fetched { base, words, live: false }
    }

    /// The `len` dwords at `a` when they are all fetched, or all live (none
    /// fetched); None when they straddle the fetched range.
    fn slice(&self, a: u64, len: usize) -> Option<&[u32]> {
        if self.words.is_empty() {
            return valid(a, 4 * len as u64).then(|| unsafe { std::slice::from_raw_parts(::platform::guestspace::host(a as u64) as *const u32, len) });
        }
        let i = (a.checked_sub(self.base)? / 4) as usize;
        self.words.get(i..i + len)
    }

    /// The dword at `a`: fetched, or live memory past the fetched range.
    fn rd(&self, a: u64) -> u32 {
        if a >= self.base {
            if let Some(&w) = self.words.get(((a - self.base) / 4) as usize) {
                return w;
            }
        }
        unsafe { rd32(a) }
    }
}


/// Last GPU write to each label-sized address: (queue, value, packet address)
/// for wait diagnostics.
/// (and the exact address written: two 4-byte labels share a slot).
static LAST_WRITE: parking_lot::Mutex<Option<super::fx::Map<u64, (&'static str, u64, u64, u64)>>> = parking_lot::Mutex::new(None);

/// Recent CP writes to each polled label (time, value), newest last: a
/// queue that reaches a WAIT_REG_MEM late still sees the writes made after
/// its command buffer was submitted (`missed_write`).
static LABEL_WRITES: parking_lot::Mutex<Option<super::fx::Map<u64, std::collections::VecDeque<(Instant, u64)>>>> = parking_lot::Mutex::new(None);
const LABEL_WRITES_KEEP: usize = 64;
/// Labels `LABEL_WRITES` keeps before those unwritten for `LABEL_WRITES_AGE` go (at least).
const LABEL_WRITES_ADDRS_MIN: usize = 1 << 14;
static LABEL_WRITES_ADDRS_NOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(LABEL_WRITES_ADDRS_MIN);
const LABEL_WRITES_AGE: Duration = Duration::from_secs(30);
/// Values added to `LABEL_WRITES`, over all labels: a waiting queue checks `counter_passed` again
/// when it moves. (The history can lag the label's memory: a GPU-performed write reaches it when
/// its batch completes, a CP write just after memory; a check made between them, keyed by the
/// value in memory, came too early and was never made again: the review of 2026-11-24.)
static LABEL_WRITES_GEN: AtomicU64 = AtomicU64::new(0);
/// Labels `COLD_WRITES` keeps; past it, those unwritten for `COLD_WRITES_AGE` go.
const COLD_WRITES_ADDRS: usize = 1 << 14;
const COLD_WRITES_AGE: std::time::Duration = std::time::Duration::from_secs(2);

/// Recent CP writes of labels no queue had waited on when they were written (time, value),
/// newest last: a wait stalled for `STALL_ONE_STEP` passes on one made after its command
/// buffer was submitted (`cold_missed`). A label's first use can be written before any queue
/// reaches its wait and reset by the CPU before a late queue does: Astro Bot's compute queue
/// 0x48 set 0x400202dc0 for the graphics queue's 'WaitAsyncFroxelUpdate_0', the title's CPU
/// reset it 0.1 ms later, and graphics, behind on its first frame's pipeline compiles,
/// reached the wait 365 ms after and blocked forever ("recorded writes none"; both compute
/// queues then waited on labels graphics writes). Kept apart from `LABEL_WRITES`, and only
/// for stalled waits: consulted at every wait's start (or moving the generation every write)
/// it changed Demon's Souls' waits, 86 to 47-54 fps.
///
/// This compensates for our timing; it is not PS5 semantics. On the console the graphics
/// queue is at that wait long before the reset. The cause is ours: pipelines compiled
/// synchronously on a queue's first frame put it hundreds of milliseconds behind. If
/// first-frame compile stalls prove common, compiling pipelines asynchronously or ahead of
/// time is the real fix (it also helps weak CPUs); this stays as a deadlock breaker.
static COLD_WRITES: parking_lot::Mutex<Option<super::fx::Map<u64, std::collections::VecDeque<(Instant, u64)>>>> = parking_lot::Mutex::new(None);

/// Records a CP write of a label: into `LABEL_WRITES` (the history waits check as they go)
/// for a label a queue has waited on, else into `COLD_WRITES`. A repeated value refreshes
/// its time: counters several queues write each frame keep their recent frames in the window.
fn record_label_write(addr: u64, value: u64) {
    let now = Instant::now();
    let push = |h: &mut std::collections::VecDeque<(Instant, u64)>| match h.back_mut() {
        Some(last) if last.1 == value => last.0 = now,
        _ => {
            if h.len() >= LABEL_WRITES_KEEP {
                h.pop_front();
            }
            h.push_back((now, value));
        }
    };
    // (A write keeps a waited label listed as a wait does, MB-19: one waited on rarely but
    // written stays known to `cp_waited`.)
    if WAITED.lock().as_mut().is_some_and(|w| w.get_mut(&(addr & !7)).map(|t| *t = now).is_some()) {
        let mut g = LABEL_WRITES.lock();
        let m = g.get_or_insert_with(Default::default);
        if m.len() >= LABEL_WRITES_ADDRS_NOW.load(Ordering::Relaxed) && !m.contains_key(&addr) {
            // Titles wait on labels at ever new addresses (Demon's Souls: ~1,500 a second, the
            // map grew ~7 MiB a minute for good, leak1 2026-12-19). Those unwritten for
            // `LABEL_WRITES_AGE` go: a wait looks only at writes since its submission
            // (`missed_write`), and a counter written that rarely is no frame counter
            // (`counter_passed`). Amortized: the map doubles before the next pass.
            m.retain(|_, h| h.back().is_some_and(|(t, _)| now.duration_since(*t) < LABEL_WRITES_AGE));
            LABEL_WRITES_ADDRS_NOW.store((m.len() * 2).max(LABEL_WRITES_ADDRS_MIN), Ordering::Relaxed);
        }
        push(m.entry(addr).or_default());
        drop(g);
        LABEL_WRITES_GEN.fetch_add(1, Ordering::Release);
        return;
    }
    let mut g = COLD_WRITES.lock();
    let m = g.get_or_insert_with(Default::default);
    if m.len() >= COLD_WRITES_ADDRS && !m.contains_key(&addr) {
        // Amortized: an eviction frees at least a quarter of the map.
        m.retain(|_, h| h.back().is_some_and(|(t, _)| now.duration_since(*t) < COLD_WRITES_AGE));
        if m.len() > COLD_WRITES_ADDRS * 3 / 4 {
            m.clear();
        }
    }
    push(m.entry(addr).or_default());
}

// An aligned label address leaves bit zero free. The native path keeps
// wide history distinct so a dword write cannot establish a qword value.
#[cfg(all(target_os = "macos", feature = "metal-native"))]
const METAL_WIDE_HISTORY: u64 = 1;

#[cfg(all(target_os = "macos", feature = "metal-native"))]
pub(super) fn metal_label_written(address: u64, value: u64, words: usize) {
    if address & 3 != 0 {
        return;
    }
    record_label_write(address, value & u64::from(u32::MAX));
    if words == 2 {
        record_label_write(address + 4, value >> 32);
        record_label_write(address | METAL_WIDE_HISTORY, value);
    }
}

#[cfg(all(target_os = "macos", feature = "metal-native"))]
pub(super) fn metal_wait_reached(wait: &guest_gpu::ir::Wait) {
    note_waited(wait.at.address & !7);
}

#[cfg(all(target_os = "macos", feature = "metal-native"))]
pub(super) fn metal_missed_wait(wait: &guest_gpu::ir::Wait, since: Instant, reached: Instant) -> bool {
    if !wait.at.compares_memory() || wait.at.address & 3 != 0 {
        return false;
    }
    let wide = wait.at.wide;
    let address = wait.at.address | if wide { METAL_WIDE_HISTORY } else { 0 };
    let guest_gpu::pm4::WaitComparison { function, mask, reference } = wait.test;
    let stalled = reached.elapsed() >= STALL_ONE_STEP;
    missed_write(address, wide, function, mask, reference, since)
        || (stalled && cold_missed(address, wide, function, mask, reference, since))
        || counter_passed(address, wide, function, mask, reference, stalled)
}

#[cfg(all(test, target_os = "macos", feature = "metal-native"))]
#[test]
fn metal_label_history_keeps_write_width_and_submission_time() {
    let word = Box::new(0u64);
    let address = &*::platform::guestspace::host(word as u64) as *const u64 as u64;
    let started = Instant::now();
    let mut wait = guest_gpu::ir::Wait {
        at: guest_gpu::pm4::WaitAddress { control: 0x13, address, wide: true },
        test: guest_gpu::pm4::WaitComparison { function: 3, reference: 17, mask: u64::MAX },
    };
    metal_wait_reached(&wait);
    metal_label_written(address, 17, 1);
    assert!(!metal_missed_wait(&wait, started, started));
    metal_label_written(address, 17, 2);
    assert!(metal_missed_wait(&wait, started, started));
    let later = Instant::now();
    assert!(!metal_missed_wait(&wait, later, later));
    wait.at.wide = false;
    assert!(metal_missed_wait(&wait, started, started));
}

/// Whether a write of a label no queue had waited on, made at or after `since`, satisfies
/// the comparison (`COLD_WRITES`).
fn cold_missed(addr: u64, wide: bool, func: u32, mask: u64, reference: u64, since: Instant) -> bool {
    let g = COLD_WRITES.lock();
    let Some(h) = g.as_ref().and_then(|m| m.get(&addr)) else { return false };
    h.iter().rev().take_while(|(t, _)| *t >= since).any(|&(_, v)| {
        let v = if wide { v } else { v & 0xFFFF_FFFF };
        compare(func, v & mask, reference & mask)
    })
}

/// Waits passed on a write made after their submission (diagnostics).
pub static MISSED: AtomicU64 = AtomicU64::new(0);

/// Whether a CP write to `addr` made at or after `since` satisfies the
/// comparison.
fn missed_write(addr: u64, wide: bool, func: u32, mask: u64, reference: u64, since: Instant) -> bool {
    let g = LABEL_WRITES.lock();
    let Some(h) = g.as_ref().and_then(|m| m.get(&addr)) else { return false };
    h.iter().rev().take_while(|(t, _)| *t >= since).any(|&(_, v)| {
        let v = if wide { v } else { v & 0xFFFF_FFFF };
        compare(func, v & mask, reference & mask)
    })
}

/// Whether an equality wait for `reference` waits on a counter that has
/// moved past it: every recorded write from `reference`'s last one on (or,
/// when the counter passed it before the recorded window, every recorded
/// write; at least three, starting a whole number of steps and less than 64
/// steps above it) kept the value or added one step (1..4, the same
/// throughout; the title's frame counters count by 1 and by 2), and it rose
/// by two steps or more (a frame counter; a flag set from 0 to 1 is not
/// one). Run 20261011-103835: acb0x48 waited for 0x801 at 0x805 after cold
/// pipeline compiles and every queue stopped. `stalled`: the wait has gone on
/// for `STALL_ONE_STEP` (its polling), which also lets one step on pass (below).
fn counter_passed(addr: u64, wide: bool, func: u32, mask: u64, reference: u64, stalled: bool) -> bool {
    if func & 7 != 3 {
        return false;
    }
    let g = LABEL_WRITES.lock();
    let Some(h) = g.as_ref().and_then(|m| m.get(&addr)) else { return false };
    let val = |v: u64| (if wide { v } else { v & 0xFFFF_FFFF }) & mask;
    let r = reference & mask;
    let vals: Vec<u64> = h.iter().map(|&(_, v)| val(v)).collect();
    // (The step of the latest writes.)
    let Some(step) = vals.windows(2).rev().map(|w| w[1].wrapping_sub(w[0])).find(|&d| d != 0) else { return false };
    if !(1..=4).contains(&step) {
        return false;
    }
    // The run of writes since the last one that neither kept the value nor added the step (a
    // reset, a ring's wrap, a flag going back): a counter only when the whole window is one run,
    // or when the run holds 8 steps or more (a ring of fewer values never does; a counter reset
    // at a load is trusted again after 8 steps). (The review of 2026-11-24, once the check ran
    // while waiting too: a ring's queue waiting at 2 for its next 1 must not pass at 3; a whole
    // window without a break, tried first, kept late waits after a reset blocked for 64 writes.)
    let ok = |w: &[u64]| w[1] == w[0] || w[1] == w[0].wrapping_add(step);
    let start = vals.windows(2).rposition(|w| !ok(w)).map_or(0, |i| i + 1);
    let run = &vals[start..];
    if start > 0 && run.windows(2).filter(|w| w[1] != w[0]).count() < 8 {
        return false;
    }
    let (later, written) = match run.iter().rposition(|&v| v == r) {
        Some(i) => (&run[i..], true),
        None if start == 0 && run.len() >= 3 && run[0] > r && (run[0] - r) % step == 0 && run[0] - r < 64 * step => (run, false),
        None => return false,
    };
    // Two steps on; one step on only for a wait that has stalled (`STALL_ONE_STEP`), when the
    // waited value is in the history and the whole recorded window is one run of 8 steps or more:
    // a queue that reaches its wait a frame late (behind a long compile) waits for a value its
    // writer has passed, while the writer waits on that queue through other labels (2026-11-26
    // -060518: acb0x48 waited for 0x140e with the counter at 0x1410, counting by 2 over 12
    // writes, and every queue stopped). (Not at a wait's first check, and not after a break in
    // the window: a label that cycles, reset each frame or a ring, would let a waiter of the next
    // cycle pass at this cycle's next value, and one that cycles within 64 writes shows a break;
    // the review of 2026-11-26, as first written one step on was the rule for every counter.)
    let steps = run.windows(2).filter(|w| w[1] != w[0]).count();
    later.last().is_some_and(|&l| l >= r.wrapping_add(2 * step) || (stalled && written && start == 0 && steps >= 8 && l == r.wrapping_add(step)))
}

/// How long a label wait goes on before `counter_passed` lets one step on pass (a deadlock
/// breaker: a wait of the next cycle on a fast writer is met well within it).
const STALL_ONE_STEP: Duration = Duration::from_secs(1);

/// The recorded writes of a waited-on label (wait reports).
fn label_writes(addr: u64) -> String {
    let g = LABEL_WRITES.lock();
    let Some(h) = g.as_ref().and_then(|m| m.get(&addr)) else { return "none".into() };
    let v: Vec<String> = h.iter().rev().take(12).rev().map(|&(_, v)| format!("{v:#x}")).collect();
    v.join(" ")
}
/// Equality waits passed because their counter had moved on (diagnostics).
pub static COUNTER_PASSED: AtomicU64 = AtomicU64::new(0);

/// CP memory writes the CPU performed, for the race checks (`tune
/// race_checks`): a global order number and, per 8-byte granule, the last
/// such write's (number, batch it ran after (0: performed on the CP's
/// thread when the CP reached it), queue, packet, opcode).
pub static CPW_SEQ: AtomicU64 = AtomicU64::new(0);
type CpwEntry = (u64, u64, Arc<str>, u64, u32);
static CPW_LOG: parking_lot::Mutex<Option<HashMap<u64, CpwEntry>>> = parking_lot::Mutex::new(None);

thread_local! {
    /// The batch whose deferred CP effects this thread is performing (the
    /// completion thread; 0 elsewhere).
    static AFTER_BATCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The completion thread performs batch `seq`'s CP effects (0: done).
pub fn set_after_batch(seq: u64) {
    AFTER_BATCH.with(|c| c.set(seq));
}

/// The batch whose effects this thread performs (the completion thread's
/// actions; 0 elsewhere).
pub fn after_batch() -> u64 {
    AFTER_BATCH.with(|c| c.get())
}

fn cpw_note(queue: &str, a: u64, n: u64, at: u64, opcode: u32) {
    if !super::tune::race_checks() {
        return;
    }
    let s = CPW_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
    let after = AFTER_BATCH.with(|c| c.get());
    let q: Arc<str> = queue.into();
    let mut g = CPW_LOG.lock();
    let m = g.get_or_insert_with(HashMap::new);
    if m.len() > 1 << 21 {
        m.clear();
    }
    let mut g8 = a & !7;
    while g8 < a + n.min(1 << 16) {
        m.insert(g8, (s, after, q.clone(), at, opcode));
        g8 += 8;
    }
}

/// The latest CPU-performed CP write into [a, a + n) with an order number
/// above `after` (as `cpw_since`).
pub fn cpw_since_range(a: u64, n: u64, after: u64) -> Option<(u64, u64, String, u64, u32)> {
    let g = CPW_LOG.lock();
    let m = g.as_ref()?;
    let mut best: Option<&CpwEntry> = None;
    let mut g8 = a & !7;
    while g8 < a + n {
        if let Some(e) = m.get(&g8).filter(|e| e.0 > after) {
            if best.is_none_or(|b| e.0 > b.0) {
                best = Some(e);
            }
        }
        g8 += 8;
    }
    best.map(|e| (e.0, e.1, e.2.to_string(), e.3, e.4))
}

/// The last CPU-performed CP write to the granule of `addr` with an order
/// number above `after`: (number, batch it ran after, queue, packet, opcode).
pub fn cpw_since(addr: u64, after: u64) -> Option<(u64, u64, String, u64, u32)> {
    let g = CPW_LOG.lock();
    let e = g.as_ref()?.get(&(addr & !7))?;
    (e.0 > after).then(|| (e.0, e.1, e.2.to_string(), e.3, e.4))
}

/// The name `name` of a queue or a thread, kept once for the whole session, for the records that
/// say who did something: a copy of the text for each of them was some 3,200 blocks of 7 bytes a
/// frame in GTA VI. (A session has a few dozen names.)
pub(super) fn kept_name(name: &str) -> &'static str {
    thread_local! {
        /// Those this thread asked for.
        static MINE: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    static ALL: parking_lot::Mutex<Vec<&'static str>> = parking_lot::Mutex::new(Vec::new());
    MINE.with_borrow_mut(|mine| {
        if let Some(n) = mine.iter().find(|n| **n == name) {
            return *n;
        }
        let mut all = ALL.lock();
        let kept = all.iter().find(|n| **n == name).copied().unwrap_or_else(|| {
            let n: &'static str = Box::leak(name.into());
            all.push(n);
            n
        });
        mine.push(kept);
        kept
    })
}

fn note_write(queue: &str, addr: u64, value: u64, at: u64) {
    super::homes::cpu_written(addr, 8);
    record_label_write(addr, value);
    super::labelhold::landed(queue, addr, value);
    {
        let mut g = LAST_WRITE.lock();
        let m = g.get_or_insert_with(Default::default);
        if m.len() > 1 << 16 {
            m.clear();
        }
        m.insert(addr & !7, (kept_name(queue), value, at, addr));
    }
    latch_waits(addr & !7, 8);
    audit_label(addr, || format!("{queue} CPU write note {value:#x} packet {at:#x}"));
    label_event(queue, b'W', addr, value, 0, at);
}

/// A WAIT_REG_MEM in progress. Hardware polls continuously, so a label one
/// queue sets is seen by a queue already waiting on it even if the CPU
/// resets it soon after (the title resets per-frame labels while building
/// the next frame). Our pollers sleep between checks and missed such
/// short-lived values, leaving every queue waiting on another (runs
/// 20261008-185032, -204128, -210312). CP writes therefore evaluate the
/// waits on the written word at once and latch the ones they satisfy.
struct ActiveWait {
    addr: u64,
    wide: bool,
    func: u32,
    mask: u64,
    reference: u64,
    hit: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// When the wait began (`label_sampler` watches waits blocked `SAMPLE_AFTER`).
    since: Instant,
    /// The value the label sampler saw last (`u64::MAX` before its first look).
    seen: AtomicU64,
}

static ACTIVE_WAITS: parking_lot::Mutex<Vec<ActiveWait>> = parking_lot::Mutex::new(Vec::new());

/// A command processor polls the label at `a` (8-byte aligned) now.
pub(super) fn polled(a: u64) -> bool {
    ACTIVE_WAITS.lock().iter().any(|w| w.addr & !7 == a)
}
/// Linux watchdog: bounded registry read, no guest memory dereference or driver call.
#[cfg(unix)]
pub fn hang_waits() -> String {
    let mut out = String::new();
    if let Some(waits) = ACTIVE_WAITS.try_lock() {
        out.push_str(&format!("active label waits: {}\n", waits.len()));
        for w in waits.iter() {
            out.push_str(&format!("addr={:#x} wide={} func={} mask={:#x} ref={:#x} latched={}\n",
                w.addr, w.wide, w.func, w.mask, w.reference, w.hit.load(Ordering::Acquire)));
        }
    } else { out.push_str("active label wait registry busy\n"); }
    if let Some(states) = STATE.try_lock() {
        for (q, state) in states.iter() { out.push_str(&format!("{q}: {state}\n")); }
    } else { out.push_str("CP state registry busy\n"); }
    out
}

/// Blocking waits in progress (cheap check before taking the lock).
static ACTIVE_COUNT: AtomicU64 = AtomicU64::new(0);

/// A wait on a label a GPU queue writes sleeps on the label's own address
/// (`WaitOnAddress`, `tune label_wake`) instead of polling: a promise for
/// the label, a latched CP write or a GPU-performed write to it wakes the
/// waits on that address (and a change of its value in memory before they
/// sleep). The compute queues wait on the graphics queue's labels 12-23 ms
/// at a time, ~4 times per frame each, and their polls (spins, yields,
/// 100 us sleeps) took the front end's CPUs (FINDINGS.md 2026-10-16).
fn wake_label(addr: u64, bytes: u8) {
    if ACTIVE_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    unsafe { crate::platform::os::Win32::System::Threading::WakeByAddressAll(::platform::guestspace::host(addr as u64) as *const core::ffi::c_void) };
    if bytes >= 8 {
        // A 32-bit wait on its upper half.
        unsafe { crate::platform::os::Win32::System::Threading::WakeByAddressAll(::platform::guestspace::host(((addr + 4)) as u64) as *const core::ffi::c_void) };
    }
}

/// How long a wait blocks before the label sampler watches its word (`label_sampler`).
const SAMPLE_AFTER: Duration = Duration::from_millis(100);
/// Waits the label sampler latched: it read a value satisfying them that their waiter had not
/// polled yet (diagnostics; the waiter may have seen some of them itself an instant later).
pub static SAMPLER_LATCHED: AtomicU64 = AtomicU64::new(0);
/// Value changes the label sampler saw on blocked waits' words that no CP event explains (the
/// CPU's or shader work's writes; diagnostics).
pub static SAMPLER_CHANGES: AtomicU64 = AtomicU64::new(0);

/// Starts the label sampler once (`label_sampler`).
fn ensure_label_sampler() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        // (`DS_LABEL_SAMPLER=0`: none, the waiters alone as before 0.1.9.)
        if std::env::var("DS_LABEL_SAMPLER").is_ok_and(|v| v.trim() == "0") {
            return;
        }
        if let Err(e) = crate::thread::spawn_host("gpu-labelsample", 1 << 20, Box::new(label_sampler)) {
            crate::warn!("gpu: no label sampler ({e})");
        }
    });
}

/// One thread reads the word of every wait blocked `SAMPLE_AFTER` or longer about every 50 us:
/// a change goes to the label log (`V`, a value no CP write made: the CPU's or shader work's),
/// and a value that satisfies the wait latches it (`Q`), as a CP write's does and as a hardware
/// queue polling the label would see it. The waiters sleep up to 1 ms on the label's address,
/// which only CP writes wake, and prepare work ahead between polls: in 2026-11-23 -030658 the
/// compute queues slept through flags set to 1 and reset by the CPU or shader work, 3-5 s
/// stalls each time (FINDINGS.md 2026-11-26). Waits shorter than `SAMPLE_AFTER` (nearly all of
/// them in play) are left to their waiters; with none longer the thread sleeps 5 ms a look.
fn label_sampler() {
    crate::log::set_thread_name("gpu-labelsample");
    loop {
        if crate::gpu::shutting_down() {
            return;
        }
        let mut long = false;
        let mut woke: Vec<(u64, u64, u64, u8)> = Vec::new();
        let mut changed: Vec<(u64, u64)> = Vec::new();
        if ACTIVE_COUNT.load(Ordering::Acquire) != 0 {
            let g = ACTIVE_WAITS.lock();
            for w in g.iter() {
                if w.since.elapsed() < SAMPLE_AFTER || w.hit.load(Ordering::Relaxed) {
                    continue;
                }
                long = true;
                // (Mapped too: the sampler must not fault where a waiter's own read would not run.)
                if !guest_readable(w.addr, if w.wide { 8 } else { 4 }) {
                    continue;
                }
                let v = unsafe { if w.wide { rd64(w.addr) } else { rd32(w.addr) as u64 } };
                let prev = w.seen.swap(v, Ordering::Relaxed);
                if prev != u64::MAX && prev != v {
                    changed.push((w.addr, v));
                }
                if compare(w.func, v & w.mask, w.reference & w.mask) {
                    w.hit.store(true, Ordering::SeqCst);
                    woke.push((w.addr, v, w.reference, if w.wide { 8 } else { 4 }));
                }
            }
        }
        for (a, v) in changed {
            SAMPLER_CHANGES.fetch_add(1, Ordering::Relaxed);
            label_event("gpu-labelsample", b'V', a, v, 0, 0);
        }
        for (a, v, r, bytes) in woke {
            SAMPLER_LATCHED.fetch_add(1, Ordering::Relaxed);
            label_event("gpu-labelsample", b'Q', a, v, r, 0);
            wake_label(a, bytes);
        }
        crate::thread::short_sleep(if long { Duration::from_micros(50) } else { Duration::from_millis(5) });
    }
}

/// Whether a queue blocking on the label-sized word at `a` now would pass on the
/// `bytes`-byte value `v` written at `a` (`tune label_early`): a counter written
/// at every pass while another queue waits for a later value must not submit
/// the writer's batch at each write. A write covering only part of the waited
/// word counts as a match (its other bytes are not known here).
pub(super) fn waited_now_for(a: u64, v: u64, bytes: u8) -> bool {
    if ACTIVE_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    ACTIVE_WAITS.lock().iter().any(|w| write_may_release(w.addr, w.wide, w.func, w.mask, w.reference, a, v, bytes))
}

/// Whether the `bytes`-byte write of `v` at `a` can satisfy a wait on [`wa`] (4 or 8
/// bytes, `wide`) with `func`, `mask` and `reference`.
#[allow(clippy::too_many_arguments)]
fn write_may_release(wa: u64, wide: bool, func: u32, mask: u64, reference: u64, a: u64, v: u64, bytes: u8) -> bool {
    if wa & !7 != a & !7 {
        return false;
    }
    let wn = if wide { 8 } else { 4 };
    let n = bytes.min(8) as u64;
    if a >= wa + wn || wa >= a + n {
        return false;
    }
    if a > wa || wa + wn > a + n {
        return true;
    }
    let shifted = v >> (8 * (wa - a));
    let seen = if wide { shifted } else { shifted & 0xFFFF_FFFF };
    compare(func, seen & mask, reference & mask)
}
/// Waits satisfied by a latched CP write whose value was gone by the time
/// the waiter looked again (diagnostics).
pub static LATCHED: AtomicU64 = AtomicU64::new(0);
/// Parallel runs split at equal recording cost (`tune par_cost`).
pub static PAR_COSTED: AtomicU64 = AtomicU64::new(0);
/// Batches the graphics queue ended for `tune split_every` (diagnostics).
pub static SPLITS: AtomicU64 = AtomicU64::new(0);
/// Sleeps of label waits on their label's address (diagnostics).
pub static WAKE_SLEEPS: AtomicU64 = AtomicU64::new(0);

/// Latches the active waits overlapping [addr, addr+bytes) that the
/// current memory contents satisfy (called right after a CP write).
fn latch_waits(addr: u64, bytes: u64) {
    let g = ACTIVE_WAITS.lock();
    let mut hits: Vec<u64> = Vec::new();
    for w in g.iter() {
        let n = if w.wide { 8 } else { 4 };
        if w.addr < addr + bytes && addr < w.addr + n {
            let v = if w.wide { unsafe { rd64(w.addr) } } else { (unsafe { rd32(w.addr) }) as u64 };
            if compare(w.func, v & w.mask, w.reference & w.mask) {
                w.hit.store(true, Ordering::SeqCst);
                hits.push(w.addr);
            }
        }
    }
    drop(g);
    for a in hits {
        wake_label(a, 4);
    }
}

/// A label write the GPU performed in order within a batch
/// (`Exec::gpu_cp_write`), seen once the batch completed: recorded like a
/// CPU-performed CP write (the history late waiters pass on, `missed_write`)
/// and latched for the active waits its value satisfies (by the value: the
/// title may have reset the label since). Without this, a queue reaching its
/// wait after the batch completed and the label was reset blocked forever:
/// run 20261012-141114 stopped at flip 737 with graphics and acb0x50 waiting
/// for 1 at 0x11d37ff7e0, which acb0x20's GPU-side write had set ("recorded
/// writes none").
pub(super) fn gpu_label_written(queue: &str, addr: u64, value: u64, bytes: u8) {
    record_label_write(addr, value);
    super::labelhold::landed(queue, addr, value);
    let mut woke: Vec<u64> = Vec::new();
    {
        let g = ACTIVE_WAITS.lock();
        for w in g.iter() {
            // The waited word within the written bytes.
            let v = if w.addr == addr {
                if w.wide {
                    if bytes < 8 {
                        continue;
                    }
                    value
                } else {
                    value & 0xFFFF_FFFF
                }
            } else if !w.wide && bytes >= 8 && w.addr == addr + 4 {
                value >> 32
            } else {
                continue;
            };
            if compare(w.func, v & w.mask, w.reference & w.mask) {
                w.hit.store(true, Ordering::SeqCst);
                woke.push(w.addr);
            }
        }
    }
    for a in woke {
        wake_label(a, 4);
    }
    label_event(queue, b'W', addr, value, 0, 0);
}

/// Label activity of all queues (CP writes, waits) on addresses some
/// WAIT_REG_MEM polls: a flight recorder dumped for the label when a wait
/// stalls. A value that changes between CP events was written by the CPU
/// (or by shader work).
struct LabelEvent {
    us: u64,
    queue: &'static str,
    /// W = CP write, I = wait satisfied at once, S = wait blocks, E = wait
    /// satisfied, L = wait satisfied by a latched CP write.
    kind: u8,
    addr: u64,
    value: u64,
    reference: u64,
    packet: u64,
    /// The title submission its command processor was running (`CUR_SUB`).
    sub: u64,
}

thread_local! {
    /// The title submission the calling command processor runs (`Cp::new_submission`;
    /// the label log's events carry it: `label_dump`).
    static CUR_SUB: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The guest address of the packet this thread runs (`DS_LEAN_POS` census only).
    static PACKET_AT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The guest address of the packet the calling thread runs (0 unless `DS_LEAN_POS=1`).
pub(super) fn packet_at() -> u64 {
    PACKET_AT.with(|c| c.get())
}

static LABEL_LOG: parking_lot::Mutex<std::collections::VecDeque<LabelEvent>> = parking_lot::Mutex::new(std::collections::VecDeque::new());
/// Labels a CP of ours has waited on (8-byte aligned), with the last wait's start. Those not
/// waited on for `WAITED_AGE` go once the map passes `WAITED_ADDRS_NOW` (doubling): titles wait on
/// labels at ever new addresses, ~1,000 a second in Demon's Souls (leak1 2026-12-19). A write
/// refreshes the time too (`record_label_write`). A label forgotten is as one never waited on:
/// its next wait lists it again.
static WAITED: parking_lot::Mutex<Option<super::fx::Map<u64, Instant>>> = parking_lot::Mutex::new(None);
const WAITED_ADDRS_MIN: usize = 1 << 15;
static WAITED_ADDRS_NOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(WAITED_ADDRS_MIN);
const WAITED_AGE: Duration = Duration::from_secs(120);
// (Neither waited on nor written for that long.)

/// A CP of ours waits on the label at `a` (8-byte aligned).
pub(super) fn note_waited(a: u64) {
    let now = Instant::now();
    let mut g = WAITED.lock();
    let m = g.get_or_insert_with(Default::default);
    if m.len() >= WAITED_ADDRS_NOW.load(Ordering::Relaxed) && !m.contains_key(&a) {
        m.retain(|_, t| now.duration_since(*t) < WAITED_AGE);
        WAITED_ADDRS_NOW.store((m.len() * 2).max(WAITED_ADDRS_MIN), Ordering::Relaxed);
    }
    m.insert(a, now);
}

/// Extra write-side evidence for a stalled label. Keep exact addresses (including
/// the high dword) and retain no handles or pointers that need dereferencing.
pub(super) fn label_audit_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LABEL_AUDIT").as_deref() == Ok("1"))
}

pub(super) fn audit_label(addr: u64, describe: impl FnOnce() -> String) {
    if label_audit_on() && cp_waited(addr) {
        let entry = (Instant::now(), addr, describe());
        let mut ring = LABEL_AUDIT.lock();
        if ring.len() == LABEL_LOG_CAP {
            ring.pop_front();
        }
        ring.push_back(entry);
    }
}

static LABEL_AUDIT: parking_lot::Mutex<std::collections::VecDeque<(Instant, u64, String)>> =
    parking_lot::Mutex::new(std::collections::VecDeque::new());

fn label_audit_report(addr: u64, submitted: Option<Instant>, poll: Instant) -> String {
    let ring = LABEL_AUDIT.lock();
    let now = Instant::now();
    let age = |t| now.duration_since(t).as_micros();
    let events: Vec<_> = ring.iter().rev().filter(|e| e.1 == addr).take(12).collect();
    let mut out = format!("; label audit (ages in us): submission {:?}, poll {}, oldest retained event {:?}",
        submitted.map(age), age(poll), ring.front().map(|e| age(e.0)));
    for (t, _, event) in events.into_iter().rev() {
        out.push_str(&format!("\n    {} us ago: {event}", age(*t)));
    }
    out
}

/// Whether a command processor of ours has waited on the label at `a`
/// (WAIT_REG_MEM on memory: `tune fe2_cpw_waited`).
pub(super) fn cp_waited(a: u64) -> bool {
    WAITED.lock().as_ref().is_some_and(|w| w.contains_key(&(a & !7)))
}

/// Label values deferred CP writes will store: address -> (batch sequence,
/// value, bytes, whether the CPU stores it after the batch completed rather
/// than the GPU within it, when it was made, its writer's view then: the
/// epoch the CPU writes the title ordered before the write are older than,
/// every earlier wait of the writer having passed). A WAIT_REG_MEM that a promised value satisfies passes at
/// once and orders its queue after that batch (`Exec::depend_on`): its later
/// GPU work follows the batch on the device queue, its CP writes wait for
/// it, its CP reads wait for unfinished writers (`Exec::sync_for_reads`), so
/// the command processors record ahead of the GPU instead of idling until
/// each batch completes. `DS_PROMISES=0` turns this off.
static PROMISES: parking_lot::Mutex<Option<super::fx::Map<u64, (u64, u64, u8, bool, Instant, u32)>>> = parking_lot::Mutex::new(None);
/// Moves with every promise made: a polling wait looks at the promises
/// again only then (one that did not satisfy it cannot start to; it can
/// only go stale). Every poll took PROMISES' lock before: ~6% of the
/// compute queues' busy samples, run 20261013-115322.
static PROMISE_GEN: AtomicU64 = AtomicU64::new(0);
/// Waits passed on a promise (diagnostics).
pub static PROMISED: AtomicU64 = AtomicU64::new(0);
/// Multi-draw packets (DRAW_INDIRECT_MULTI / DRAW_INDEX_INDIRECT_MULTI), the
/// draws they expanded to, and those packets whose count GPU work wrote
/// (diagnostics: how much of the per-draw work they cause).
pub static MDI_PACKETS: AtomicU64 = AtomicU64::new(0);
/// Waits passed on a GPU queue's write that ended no copy-cache epoch
/// (`Cp::last_wait_gpu`).
pub static EPOCH_GPU_WAITS: AtomicU64 = AtomicU64::new(0);
/// Waits that ended no epoch under front end 2: [passed again on
/// a counter's value, gone past].
pub static QUIET_WAITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub static MDI_DRAWS: AtomicU64 = AtomicU64::new(0);
/// The most draws of a packet drawn as one command (`Cp::draw_bundle`): a record each in the
/// batch's prologue.
const BUNDLE_MOST: u32 = 256;
/// Whether all that a packet itself says lets its draws be one command (`Cp::draw_bundle`), for
/// the plan of a run: a count of its own, and neither a first vertex nor a draw number in a register.
fn may_bundle(draw: &Draw) -> bool {
    matches!(*draw, Draw::IndirectMulti { max_count, count_address: None, locations, draw_index, .. }
        if max_count <= BUNDLE_MOST && locations.base_vertex == 0 && draw_index.register(0).is_none())
}

/// Multi-draw packets with a fixed count (`tune bundle_draws`), by what became of them: drawn as one
/// command, and why not: a register for the first vertex, for the draw number, for the start
/// instance, a tessellated or joined stage, shared among workers, sizes, nothing writes the records
/// any more, the stage asked for the CPU's; then the draws in those drawn; and not because unfinished
/// batches still draw with the records it would write over (`Exec::args_fit`).
pub static BUNDLES: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

pub fn bundles_line() -> String {
    let b = BUNDLES.each_ref().map(|c| c.load(Ordering::Relaxed));
    if b.iter().all(|&n| n == 0) {
        return String::new();
    }
    format!("    multi-draw packets with a fixed count (`tune bundle_draws`): {} drawn as one command ({} draws); not: first vertex in a register {}, draw number in a register {}, start instance needed by the CPU {}, tessellated or joined {}, shared among workers {}, count or indices {}, records not awaited or out of reach {}, the stage asked {}, no room among the records {}\n", b[0], b[9], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[10])
}
/// Stops at a multi-draw packet (`Cp::note_multi_stop`): [all, after some of its draws were
/// recorded (not drawn again), those draws, of the stops and of the draws with blending].
pub static MDI_STOPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub static MDI_COUNT_FROM_MEMORY: AtomicU64 = AtomicU64::new(0);
/// Indexed indirect draws whose arguments ran past the bound index buffer
/// (`Cp::checked_index_args`): [dropped, drawn as read again, dropped at once
/// for drawing no index (`empty_index_args`), of those found to draw at the flip's end
/// (`Cp::recheck_dropped`, `DS_DROP_EMPTY_ARGS=check`)].
pub static ARGS_BEYOND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Empty records dropped at once in this flip, to be read again at its end (`check_empty_args`).
static DROPPED: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());
/// Of `Cp::recheck_dropped`: [records read again, gone unmapped by then, left out over the cap].
pub static DROP_CHECKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// An indexed indirect draw record that draws no index (count 0), past its index buffer only by its
/// first index: GTA's culling leaves records it emptied as [0, 1, 0x7fffffff, 0, 0] (io1:
/// 2,926 of them, none ever read otherwise). Dropped at once: read again for 2 ms each, as
/// records the GPU had not written yet are, they held the graphics CP ~5.9 s in one run.
fn empty_index_args(w: &[u32; 5]) -> bool {
    w[0] == 0
}

/// Whether such records are dropped at once (`DS_DROP_EMPTY_ARGS=0`: read again, as before). A
/// record read before this frame's culling wrote it is last frame's (review R2-7): the switch
/// tells such a lost draw from others in one run.
fn drop_empty_args() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_DROP_EMPTY_ARGS").map_or(true, |v| v != "0"))
}

/// `DS_DROP_EMPTY_ARGS=check`: the dropped records are read again at the flip's end, after their
/// writers completed (`Cp::recheck_dropped`); that wait is in this mode only.
fn check_empty_args() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_DROP_EMPTY_ARGS").is_ok_and(|v| v == "check"))
}

/// Waits a queue without a command of its own passed on a promise (`Cp::relay_ready`).
static RELAYED: AtomicU64 = AtomicU64::new(0);

/// Queues given an executor for such a wait.
static RELAYS: AtomicU64 = AtomicU64::new(0);

pub(super) fn relayed() -> u64 {
    RELAYED.load(Ordering::Relaxed)
}

pub(super) fn relays() -> u64 {
    RELAYS.load(Ordering::Relaxed)
}

fn promises_on() -> bool {
    super::tune::promises()
}

pub(super) fn promise(seq: u64, addr: u64, value: u64, bytes: u8, by_cpu: bool, view: u32) {
    if !promises_on() {
        return;
    }
    let mut g = PROMISES.lock();
    let m = g.get_or_insert_with(Default::default);
    if m.len() > 1 << 14 {
        let done = super::exec::completed_seq();
        m.retain(|_, p| p.0 > done);
    }
    // (Made where its writer's batch was submitted, or for a CP effect
    // recorded by a command processor holding nothing: every wait before
    // the write had passed and its view took them in.)
    m.insert(addr, (seq, value, bytes, by_cpu, Instant::now(), view));
    drop(g);
    PROMISE_GEN.fetch_add(1, Ordering::Release);
    wake_label(addr, bytes);
    audit_label(addr, || format!("promise batch #{seq} value {value:#x}/{bytes} CPU effect {by_cpu}"));
}

/// The batch whose promised write to `addr` satisfies the comparison,
/// whether the CPU performs that write, and its writer's view then.
fn promised(addr: u64, wide: bool, func: u32, mask: u64, reference: u64) -> Option<(u64, bool, u32)> {
    let g = PROMISES.lock();
    let &(seq, value, bytes, by_cpu, _, epoch) = g.as_ref()?.get(&addr)?;
    if seq <= super::exec::completed_seq() || (wide && bytes < 8) {
        return None;
    }
    let v = if wide { value } else { value & 0xFFFF_FFFF };
    compare(func, v & mask, reference & mask).then_some((seq, by_cpu, epoch))
}

/// Waits memory satisfied at once (`DS_IR_CHECK=1`): all, with a deferred CP write to the label
/// still to happen, with a promised value still to be written, and of those the ones whose
/// promised value does not meet the condition. ARCH-SPEC F1 makes the second a barrier.
static EARLY_PASSES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[cold]
#[inline(never)]
fn note_early_pass(addr: u64, wide: bool, func: u32, mask: u64, reference: u64) {
    let count = |k: usize| EARLY_PASSES[k].fetch_add(1, Ordering::Relaxed);
    count(0);
    if super::exec::cp_write_pending(addr, if wide { 8 } else { 4 }) {
        count(1);
    }
    let promise = PROMISES.lock().as_ref().and_then(|m| m.get(&addr)).map(|p| (p.0, p.1));
    if let Some((_, value)) = promise.filter(|p| p.0 > super::exec::completed_seq()) {
        count(2);
        let v = if wide { value } else { value & 0xFFFF_FFFF };
        if !compare(func, v & mask, reference & mask) {
            count(3);
        }
    }
}

pub(super) fn early_passes() -> String {
    let n: Vec<u64> = EARLY_PASSES.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!("waits memory satisfied at once {}: a deferred CP write to the label pending {}; a promised value pending {}, not meeting the condition {}", n[0], n[1], n[2], n[3])
}

/// The unfinished batch whose promised write to `addr` is `v` (the value a
/// wait read there: the GPU may have stored it already), for ordered async
/// compute (`Exec::xq_label`).
pub(super) fn promised_writer(addr: u64, v: u64, wide: bool) -> Option<u64> {
    let g = PROMISES.lock();
    let &(seq, value, bytes, _, _, _) = g.as_ref()?.get(&addr)?;
    let same = if wide { bytes >= 8 && value == v } else { value & 0xFFFF_FFFF == v & 0xFFFF_FFFF };
    (same && seq > super::exec::completed_seq()).then_some(seq)
}
const LABEL_LOG_CAP: usize = 1 << 15;

fn label_event(queue: &str, kind: u8, addr: u64, value: u64, reference: u64, packet: u64) {
    let a = addr & !7;
    if kind == b'W' && !WAITED.lock().as_ref().is_some_and(|w| w.contains_key(&a)) {
        return;
    }
    // (The log's clock: the label events line up with logged CPU-side events.)
    let us = (crate::log::elapsed_ms() * 1000.0) as u64;
    // (In a timeline too, as instants on the queue's label track.)
    if super::timeline::on() {
        let t = super::timeline::now();
        super::timeline::host_span(&format!("labels {queue}"), t, t, format!("{} {a:#x} = {value:#x} (ref {reference:#x}, packet {packet:#x})", kind as char));
    }
    let mut g = LABEL_LOG.lock();
    if g.len() >= LABEL_LOG_CAP {
        g.pop_front();
    }
    g.push_back(LabelEvent { us, queue: kept_name(queue), kind, addr: a, value, reference, packet, sub: CUR_SUB.with(|c| c.get()) });
}

/// The last `n` events of the label log, oldest first (control `labels <n>`: the queues'
/// label choreography over a few frames, `tools/labelflow.py`). Kinds beyond `LabelEvent`'s:
/// F a flip (value: the title submission), G a wait gone past (a stretch begins), C / D that
/// stretch committed / dropped, and inside held recording i (memory holds), o (its own held
/// write), p (a promise), m (a missed write or counter), x (the stretch stops there).
pub fn label_dump(n: usize) -> String {
    let g = LABEL_LOG.lock();
    let mut out = String::with_capacity(n.min(g.len()) * 96);
    for e in g.iter().skip(g.len().saturating_sub(n)) {
        let writer = last_write(e.addr).map(|w| w.0).unwrap_or_default();
        out.push_str(&format!("{} {} {} {} {:#x} {:#x} {:#x} {:#x} {}
", e.us, e.queue, e.sub, e.kind as char, e.addr, e.value, e.reference, e.packet, if writer.is_empty() { "-" } else { &writer }));
    }
    out
}

/// The recorded history of one label (newest last).
fn label_history(addr: u64, max: usize) -> String {
    let a = addr & !7;
    let g = LABEL_LOG.lock();
    let ev: Vec<&LabelEvent> = g.iter().filter(|e| e.addr == a).collect();
    let mut out = String::new();
    for e in &ev[ev.len().saturating_sub(max)..] {
        let what = match e.kind {
            b'W' => format!("wrote {:#x}", e.value),
            b'I' => format!("wait ref {:#x}: satisfied at once (value {:#x})", e.reference, e.value),
            b'S' => format!("wait ref {:#x}: blocks (value {:#x})", e.reference, e.value),
            b'L' => format!("wait ref {:#x}: satisfied by a CP write it latched (value now {:#x})", e.reference, e.value),
            b'P' => format!("wait ref {:#x}: passed on a promised write (value now {:#x})", e.reference, e.value),
            b'M' => format!("wait ref {:#x}: passed on a write made after its submission (value now {:#x})", e.reference, e.value),
            b'K' => format!("wait ref {:#x}: passed, its counter moved on past it (value now {:#x})", e.reference, e.value),
            b'V' => format!("changed to {:#x}, seen by the label sampler (no CP wrote it: the CPU or shader work)", e.value),
            b'Q' => format!("a wait for {:#x} latched by the label sampler (value {:#x})", e.reference, e.value),
            _ => format!("wait ref {:#x}: satisfied (value {:#x})", e.reference, e.value),
        };
        out.push_str(&format!("\n    {:>10.3} ms {} {what} (packet {:#x})", e.us as f64 / 1000.0, e.queue, e.packet));
    }
    out
}

/// Records the label-sized words of a block the CP wrote (DMA fills and
/// copies up to 16 KiB; larger blocks are data, not labels).
fn note_block(queue: &str, addr: u64, bytes: u64, at: u64) {
    super::homes::cpu_written(addr, bytes);
    if bytes > 16 << 10 {
        return;
    }
    let mut a = addr & !7;
    while a < addr + bytes {
        let v = if valid(a, 8) { unsafe { std::ptr::read_volatile(::platform::guestspace::host(a as u64) as *const u64) } } else { 0 };
        note_write(queue, a, v, at);
        a += 8;
    }
}

/// Blocking label waits per (waiting queue, queue that last wrote the
/// label): count and nanoseconds (`profile report`).
static WAIT_STATS: parking_lot::Mutex<Option<HashMap<(String, String), (u64, u64)>>> = parking_lot::Mutex::new(None);

pub fn reset_wait_stats() {
    *WAIT_STATS.lock() = None;
    *EPOCH_WAITS.lock() = None;
    *EPOCH_CLASSES.lock() = None;
    *EPOCH_REPEATS.lock() = None;
    *LONG_WAITS.lock() = None;
    LONG_WAITS_LOGGED.store(0, Ordering::Relaxed);
}

/// Waits the CPU released (new copy-cache epochs, DS_PROFILE_GPU): (queue,
/// label, last CP write there) -> count.
static EPOCH_WAITS: parking_lot::Mutex<Option<HashMap<(String, u64, String), u64>>> = parking_lot::Mutex::new(None);
/// The same by (queue, how the wait passed (`Cp::last_wait_kind`), what the
/// label held) -> (count, labels).
static EPOCH_CLASSES: parking_lot::Mutex<Option<HashMap<(String, u8, &'static str), (u64, std::collections::HashSet<u64>)>>> = parking_lot::Mutex::new(None);
/// The same by (queue, label) -> (the value at the last such pass, passes
/// on that same value again, passes on a new one, the comparison).
static EPOCH_REPEATS: parking_lot::Mutex<Option<HashMap<(String, u64), (u64, u64, u64, u32)>>> = parking_lot::Mutex::new(None);

fn epoch_wait_lines() -> String {
    let g = EPOCH_WAITS.lock();
    let Some(m) = g.as_ref() else { return String::new() };
    let mut v: Vec<(&(String, u64, String), &u64)> = m.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1));
    let total: u64 = v.iter().map(|x| *x.1).sum();
    let mut s = format!("    waits the CPU released (copy-cache epochs), {total} in all:\n");
    for ((q, a, by), n) in v.iter().take(12) {
        s.push_str(&format!("      {q} label {a:#x} ({by}): {n}\n"));
    }
    drop(g);
    let g = EPOCH_CLASSES.lock();
    if let Some(m) = g.as_ref() {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        s.push_str("    the same by queue, how the wait passed (I at once, M a write seen since or a counter past it, E after polling, P/L on a GPU write) and what the label held:\n");
        for ((q, k, what), (n, labels)) in v.iter().take(24) {
            s.push_str(&format!("      {q} {} {what}: {n} ({} labels)\n", *k as char, labels.len()));
        }
    }
    drop(g);
    let g = EPOCH_REPEATS.lock();
    if let Some(m) = g.as_ref() {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by(|a, b| (b.1 .1 + b.1 .2).cmp(&(a.1 .1 + a.1 .2)));
        let (same, new) = m.values().fold((0u64, 0u64), |(s, n), r| (s + r.1, n + r.2));
        s.push_str(&format!("    the same by label: {same} passed on the value the queue's last such pass there saw, {new} on a new one; by label (same / new, comparison):\n"));
        for ((q, a), (_, same, new, func)) in v.iter().take(16) {
            s.push_str(&format!("      {q} label {a:#x}: {same} / {new} (func {func})\n"));
        }
    }
    s
}

/// The graphics command processor's time by packet class (`tune
/// cp_classes`): [ns without waits, packets, ns of waits] for draws and
/// dispatches of own chunks of parallel runs, draws and dispatches of serial
/// runs, CP effects (other packets), state packets, NOPs and private
/// operations, planning parallel runs, collecting their chunks, submissions
/// at buffer ends.
static CP_CLASSES: [[AtomicU64; 3]; 10] = [const { [const { AtomicU64::new(0) }; 3] }; 10];
/// The graphics command processor's serial commands by why they were not in
/// a parallel run (`tune cp_classes`): `SERIAL_WHY_NAMES`.
static SERIAL_WHY: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// The same in draws and dispatches: a multi-draw counts its records (the most it may have where
/// memory holds their number).
static SERIAL_WHY_DRAWS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Multi-draws among them: [packets, records].
static SERIAL_MULTI: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The graphics queue's last reason (index 14).
const SERIAL_WHY_MULTI: &str = "a multi-draw, which begins no run";
/// And its index 15: commands before the run that is not planned again (`Cp::par_skip`): a stretch
/// past a parallel run had scanned that run, was dropped, and execution went back before it.
const SERIAL_WHY_BACK: &str = "gone back before a run not split";
/// Runs handed out that begin at a multi-draw (`tune run_multi_start`).
pub static RUNS_AT_MULTI: AtomicU64 = AtomicU64::new(0);
/// The same for the compute queue `tune cp_classes_acb` names, and its
/// commands recorded in its own chunks of runs (index 14).
static SERIAL_WHY_ACB: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
/// Census (`tune cp_classes`, the queue `cp_classes_acb` names): its runs as
/// they would be if label writes, label waits and flushes did not end them
/// (`Cp::handshake_census`): stretches scanned, their commands, commands in
/// stretches long enough to split, the ends met (other packets, buffer ends).
static HS_CENSUS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The graphics command processor's own draws (`tune cp_classes`) by where they come from: [a
/// run's first chunk, the rest of a chunk its worker stopped, a run too short to split, other].
/// [4]: the packet a worker stopped at, where the command processor resumes (else counted in
/// [1]). `DRAW_ORIGIN_NS`: their time as `cp_classes` takes it, [ns, waits ns].
static DRAW_ORIGIN: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static DRAW_ORIGIN_NS: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];
/// Where the graphics queue's runs' chunks stopped (`tune cp_classes`): (run's signature, chunk,
/// bytes from the run's first command, why, image) -> [stops, last frame, frames seen].
type StopPlace = (u64, usize, u64, &'static str, u64);
static STOP_PLACES: parking_lot::Mutex<Option<HashMap<StopPlace, [u64; 3]>>> = parking_lot::Mutex::new(None);

fn note_stop_place(k: StopPlace) {
    let frame = super::FRAMES.load(Ordering::Relaxed);
    let mut m = STOP_PLACES.lock();
    let m = m.get_or_insert_with(HashMap::new);
    if m.len() > 4096 && !m.contains_key(&k) {
        return;
    }
    let e = m.entry(k).or_insert([0, u64::MAX, 0]);
    e[0] += 1;
    if e[1] != frame {
        e[1] = frame;
        e[2] += 1;
    }
}
/// The graphics CP's serial runs (`tune cp_classes`): [runs planned and left
/// serial, commands executed in them, of those with the epoch unchanged since
/// the run was planned, ns from planning to each command summed].
static RUN_EPOCHS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const SERIAL_WHY_NAMES: [&str; 14] = ["small fetched buffers", "streamed", "runs of 1", "runs of 2-7", "runs of 8-31", "runs of 32-127", "runs of 128 or more", "other", "small fetched buffers' count", "past a run", "past a label wait", "predicated", "held otherwise", "no plan made"];
/// FRAMES when the classes were last cleared.
static CP_CLASSES_FROM: AtomicU64 = AtomicU64::new(0);
/// The same per PM4 opcode for the compute queue `tune cp_classes_acb`
/// names: [ns without waits, packets, ns of waits].
static ACB_OPS: [[AtomicU64; 3]; 256] = [const { [const { AtomicU64::new(0) }; 3] }; 256];
/// The graphics command processor's packets recorded past label waits
/// (`tune cp_classes`), per PM4 opcode: [ns without waits, packets, ns of
/// waits].
static STRETCH_OPS: [[AtomicU64; 3]; 256] = [const { [const { AtomicU64::new(0) }; 3] }; 256];

/// The graphics CP's indexed indirect draws by part (`tune cp_classes`):
/// [count, ns] per `IDRAW_PART_NAMES`.
pub static IDRAW_PARTS: [[AtomicU64; 2]; 18] = [const { [const { AtomicU64::new(0) }; 2] }; 18];
const IDRAW_PART_NAMES: [&str; 6] = ["argument sync", "location checks", "repeats", "their index bindings", "indirect drawn in full", "every draw in full"];
const IDRAW_GROUP_NAMES: [&str; 3] = ["the graphics CP outside stretches", "the graphics CP past label waits", "its workers"];

thread_local! {
    /// This thread's `IDRAW_PARTS` group (0 the graphics CP, 1 the same in
    /// a stretch past a label wait, 2 its workers).
    static IDRAW_GROUP: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Adds a part's time since `t` (`IDRAW_PARTS`).
pub fn idraw_part(k: usize, t: Option<Instant>) {
    if let Some(t) = t {
        let k = k + 6 * IDRAW_GROUP.with(|g| g.get());
        IDRAW_PARTS[k][0].fetch_add(1, Ordering::Relaxed);
        IDRAW_PARTS[k][1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Times every draw recorded in full (`IDRAW_PARTS`) when dropped.
struct EveryLap(Option<Instant>);

impl Drop for EveryLap {
    fn drop(&mut self) {
        idraw_part(5, self.0);
    }
}

/// Times a draw recorded in full (`IDRAW_PARTS`) when dropped.
struct FullLap(Option<Instant>);

impl Drop for FullLap {
    fn drop(&mut self) {
        idraw_part(4, self.0);
    }
}

fn stretch_op_end(opcode: u32, t: Option<(Instant, u64)>) {
    let Some((t0, w0)) = t else { return };
    let waited = super::timeline::waited_ns().saturating_sub(w0);
    let ns = (t0.elapsed().as_nanos() as u64).saturating_sub(waited);
    let c = &STRETCH_OPS[(opcode & 0xFF) as usize];
    c[0].fetch_add(ns, Ordering::Relaxed);
    c[1].fetch_add(1, Ordering::Relaxed);
    c[2].fetch_add(waited, Ordering::Relaxed);
}

fn acb_op_end(opcode: u32, t: Option<(Instant, u64)>) {
    let Some((t0, w0)) = t else { return };
    let waited = super::timeline::waited_ns().saturating_sub(w0);
    let ns = (t0.elapsed().as_nanos() as u64).saturating_sub(waited);
    let c = &ACB_OPS[(opcode & 0xFF) as usize];
    c[0].fetch_add(ns, Ordering::Relaxed);
    c[1].fetch_add(1, Ordering::Relaxed);
    c[2].fetch_add(waited, Ordering::Relaxed);
}

thread_local! {
    /// This thread's time in packets by opcode since `packet_clock_reset` (timeline only).
    static PACKET_NS: std::cell::RefCell<[u64; 256]> = const { std::cell::RefCell::new([0; 256]) };
}

/// Starts the open batch's packet clock (`Exec`, as a batch begins).
pub(super) fn packet_clock_reset() {
    PACKET_NS.with(|c| *c.borrow_mut() = [0; 256]);
}

/// The open batch's three costliest packet kinds, for a batch whose wall time the timeline names
/// slow: compute queues' 1-command label batches took 5-14 ms on 0.03 ms of CPU with no span
/// naming their block (GTA VI's cutscene, cw6, the graphics queue waiting on them meanwhile).
pub(super) fn packet_clock_top() -> String {
    PACKET_NS.with(|c| {
        let c = c.borrow();
        let mut v: Vec<(u64, usize)> = c.iter().enumerate().filter(|e| *e.1 >= 100_000).map(|(k, &ns)| (ns, k)).collect();
        v.sort_unstable_by(|a, b| b.cmp(a));
        v.iter().take(3).map(|&(ns, k)| format!("{} {:.1} ms", op_name(k as u32), ns as f64 / 1e6)).collect::<Vec<_>>().join(", ")
    })
}

fn op_name(opcode: u32) -> String {
    let n = match opcode {
        op::NOP => "NOP",
        op::SET_BASE => "SET_BASE",
        op::DISPATCH_DIRECT => "DISPATCH_DIRECT",
        op::DISPATCH_INDIRECT => "DISPATCH_INDIRECT",
        op::COND_EXEC => "COND_EXEC",
        op::WRITE_DATA => "WRITE_DATA",
        op::WAIT_REG_MEM => "WAIT_REG_MEM",
        op::INDIRECT_BUFFER => "INDIRECT_BUFFER",
        op::COPY_DATA => "COPY_DATA",
        op::EVENT_WRITE => "EVENT_WRITE",
        op::RELEASE_MEM => "RELEASE_MEM",
        op::DMA_DATA => "DMA_DATA",
        op::ACQUIRE_MEM => "ACQUIRE_MEM",
        op::SET_SH_REG => "SET_SH_REG",
        op::SET_SH_REG_INDEX => "SET_SH_REG_INDEX",
        op::SET_UCONFIG_REG => "SET_UCONFIG_REG",
        op::LOAD_SH_REG_INDEX => "LOAD_SH_REG_INDEX",
        op::WAIT_REG_MEM64 => "WAIT_REG_MEM64",
        op::DRAW_INDEX_2 => "DRAW_INDEX_2",
        op::DRAW_INDEX_AUTO => "DRAW_INDEX_AUTO",
        op::DRAW_INDEX_OFFSET_2 => "DRAW_INDEX_OFFSET_2",
        op::DRAW_INDIRECT => "DRAW_INDIRECT",
        op::DRAW_INDEX_INDIRECT => "DRAW_INDEX_INDIRECT",
        op::SET_CONTEXT_REG => "SET_CONTEXT_REG",
        1 => "label submissions after packets",
        _ => return format!("op {opcode:#04x}"),
    };
    n.to_string()
}
/// The planner's time (`tune cp_classes`; ns): [runs left serial, their
/// count, then for runs split: the scan, setup (fast clears, homes,
/// indirect-argument reads), the chunks' start states, the rest of starting
/// the workers, their count; then of starting: getting the workers and the
/// unsubmitted writes, submitting the batch before the run, making the run,
/// waking the workers].
static PLAN_PHASES: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
/// The chunk start states' and the end state's clones inside `PLAN_PHASES[4]`
/// (ns; `tune cp_classes`).
static PLAN_CLONE_NS: AtomicU64 = AtomicU64::new(0);
/// The chunk start states' walk (`tune cp_classes`): [packets walked, indirect draws among
/// them, ns applying those (their arguments read for the user SGPRs they set)].
static PLAN_WALK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Runs planned while the batch being recorded had writes (`tune
/// cp_classes`): [such runs, runs whose writes the forwarded copies all
/// cover, the written ranges, the ranges' pieces not covered].
static PLAN_MAIN_WRITES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Lap clock of `par_plan` (`PLAN_PHASES`).
struct PlanLaps(Option<Instant>);

impl PlanLaps {
    fn mark(&mut self, k: usize) {
        if let Some(t) = self.0 {
            let now = Instant::now();
            PLAN_PHASES[k].fetch_add((now - t).as_nanos() as u64, Ordering::Relaxed);
            self.0 = Some(now);
        }
    }
}

const CP_CLASS_NAMES: [&str; 10] = ["own parallel chunks: draws", "own parallel chunks: dispatches", "serial draws", "serial dispatches", "CP effects", "state", "NOPs and private operations", "planning", "collecting", "buffer-end submissions"];

/// A packet class's start (`cp_classes`): the clock and the thread's waits.
fn class_start(on: bool) -> Option<(Instant, u64)> {
    on.then(|| (Instant::now(), super::timeline::waited_ns()))
}

fn class_end(k: usize, t: Option<(Instant, u64)>) {
    let Some((t0, w0)) = t else { return };
    let waited = super::timeline::waited_ns().saturating_sub(w0);
    let ns = (t0.elapsed().as_nanos() as u64).saturating_sub(waited);
    let c = &CP_CLASSES[k];
    c[0].fetch_add(ns, Ordering::Relaxed);
    c[1].fetch_add(1, Ordering::Relaxed);
    c[2].fetch_add(waited, Ordering::Relaxed);
}

/// `DS_OP_CENSUS=1` (diagnosis, 2026-11-16 night): the main graphics command processor's
/// packets outside its own share of runs, by opcode and nesting (top-level buffer, deeper),
/// and those a held recorder refuses (`Cp::held_refuses`) by reason: where a command processor
/// that only walks and plans (its stretches recorded held on the workers) would have to stop.
fn op_census_on() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_OP_CENSUS").ok().as_deref() == Some("1"))
}
static OP_CENSUS: [[AtomicU64; 256]; 2] = [const { [const { AtomicU64::new(0) }; 256] }; 2];
static OP_REFUSED: parking_lot::Mutex<Vec<(&'static str, u64)>> = parking_lot::Mutex::new(Vec::new());

fn op_census(opcode: u32, depth: u32, refused: Option<&'static str>) {
    OP_CENSUS[(depth > 1) as usize][(opcode & 0xFF) as usize].fetch_add(1, Ordering::Relaxed);
    if let Some(why) = refused {
        let mut g = OP_REFUSED.lock();
        match g.iter_mut().find(|e| e.0 == why) {
            Some(e) => e.1 += 1,
            None => g.push((why, 1)),
        }
    }
}

/// The census line (`DS_OP_CENSUS=1`; "" otherwise), per flip since the profile's reset.
pub fn op_census_line() -> String {
    if !op_census_on() {
        return String::new();
    }
    let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(CP_CLASSES_FROM.load(Ordering::Relaxed)).max(1) as f64;
    let mut parts = Vec::new();
    for (d, name) in [(0usize, "top level"), (1, "nested")] {
        let mut v: Vec<(usize, u64)> = OP_CENSUS[d].iter().enumerate().map(|(k, c)| (k, c.load(Ordering::Relaxed))).filter(|x| x.1 > 0).collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1));
        let s: Vec<String> = v.iter().map(|&(k, n)| format!("{} {:.1}", op_name(k as u32), n as f64 / flips)).collect();
        parts.push(format!("{name}: {}", s.join(", ")));
    }
    let mut r = OP_REFUSED.lock().clone();
    r.sort_by_key(|x| std::cmp::Reverse(x.1));
    let rs: Vec<String> = r.iter().map(|&(w, n)| format!("{w} {:.1}", n as f64 / flips)).collect();
    format!("    graphics command processor's own packets per flip outside its run shares (`DS_OP_CENSUS`): {}; held recording refuses: {}\n", parts.join("; "), rs.join(", "))
}

/// Clears the packet classes (`profile reset`).
pub fn reset_classes() {
    PLAN_CLONE_NS.store(0, Ordering::Relaxed);
    for c in OP_CENSUS.iter().flatten() {
        c.store(0, Ordering::Relaxed);
    }
    OP_REFUSED.lock().clear();
    *STOP_PLACES.lock() = None;
    for c in CP_CLASSES.iter().flatten().chain(ACB_OPS.iter().flatten()).chain(STRETCH_OPS.iter().flatten()).chain(IDRAW_PARTS.iter().flatten()).chain(SERIAL_WHY.iter()).chain(SERIAL_WHY_DRAWS.iter()).chain(SERIAL_MULTI.iter()).chain(SERIAL_WHY_ACB.iter()).chain(HS_CENSUS.iter()).chain(DRAW_ORIGIN.iter()).chain(DRAW_ORIGIN_NS.iter().flatten()).chain(super::exec::RELOAD_GPU_NO.iter()).chain(super::exec::RELOAD_CPU.iter()).chain(super::exec::CLEAR_GPU_NO.iter()).chain(PLAN_PHASES.iter()).chain(PLAN_WALK.iter()).chain(PLAN_MAIN_WRITES.iter()).chain(RUN_EPOCHS.iter()).chain(CB_CENSUS.iter().flatten()) {
        c.store(0, Ordering::Relaxed);
    }
    CP_CLASSES_FROM.store(super::FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// `DS_CB_CENSUS=1` (diagnosis): every command buffer a command processor
/// runs (as `Cp::run` enters or chains to it) hashed by its contents, with
/// the registers at its start, and with its address too, against those its
/// command processor ran in the last CB_FLIPS flips: how much of a frame's
/// recording repeats a recent frame's (the reach of reusing recordings
/// across frames, before the memory their commands read).
fn cb_census_on() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_CB_CENSUS").ok().as_deref() == Some("1"))
}

/// Diagnosis (`DS_CB_SHAPE=<flip>`): the graphics command processor's
/// stream during that flip, logged as `cb shape:` lines (buffers entered
/// and left with their depth, commands and the packets that order them,
/// runs gone past and the stops of recording past them; at most 30,000
/// lines).
fn cb_shape_flip() -> u64 {
    static F: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("DS_CB_SHAPE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(u64::MAX))
}

static CB_SHAPE_LINES: AtomicU64 = AtomicU64::new(0);

const CB_FLIPS: u64 = 8;

/// Per kind (the graphics queue's command processor, the compute queues'):
/// [buffers, dwords, buffers with contents one of the last CB_FLIPS flips
/// ran, their dwords, those with the same registers at their start too,
/// their dwords, those at the same address as well, their dwords].
static CB_CENSUS: [[AtomicU64; 8]; 2] = [const { [const { AtomicU64::new(0) }; 8] }; 2];

thread_local! {
    /// This command processor's buffers by hash: the last flip each ran in.
    static CB_SEEN: std::cell::RefCell<HashMap<u64, u64>> = std::cell::RefCell::new(HashMap::new());
}

fn hash_words(h: &mut super::fx::FxHasher, w: &[u32]) {
    use std::hash::Hasher;
    let mut it = w.chunks_exact(2);
    for p in &mut it {
        h.write_u64(p[0] as u64 | (p[1] as u64) << 32);
    }
    for &x in it.remainder() {
        h.write_u32(x);
    }
}

/// The command buffers' census (`DS_CB_CENSUS=1`; "" otherwise).
pub fn cb_census_line() -> String {
    if !cb_census_on() {
        return String::new();
    }
    let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(CP_CLASSES_FROM.load(Ordering::Relaxed)).max(1) as f64;
    let parts: Vec<String> = ["the graphics queue's", "the compute queues'"]
        .iter()
        .zip(CB_CENSUS.iter())
        .map(|(name, c)| {
            let v: Vec<u64> = c.iter().map(|x| x.load(Ordering::Relaxed)).collect();
            let pct = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
            format!(
                "{name} {:.1} buffers a flip ({:.0} dwords): with contents one its CP ran in the last {CB_FLIPS} flips {:.1}% ({:.1}% of the dwords), with its registers at their start too {:.1}% ({:.1}%), at the same address as well {:.1}% ({:.1}%)",
                v[0] as f64 / flips,
                v[1] as f64 / flips,
                pct(v[2], v[0]),
                pct(v[3], v[1]),
                pct(v[4], v[0]),
                pct(v[5], v[1]),
                pct(v[6], v[0]),
                pct(v[7], v[1])
            )
        })
        .collect();
    format!("    command buffers run (`DS_CB_CENSUS`): {}\n", parts.join("; "))
}

/// The packet classes per flip since they were cleared ("" when none).
pub fn classes_line() -> String {
    let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(CP_CLASSES_FROM.load(Ordering::Relaxed)).max(1) as f64;
    let total: u64 = CP_CLASSES.iter().map(|c| c[0].load(Ordering::Relaxed)).sum();
    if total == 0 {
        return String::new();
    }
    let parts: Vec<String> = CP_CLASSES
        .iter()
        .zip(CP_CLASS_NAMES)
        .map(|(c, name)| {
            let (ns, n, w) = (c[0].load(Ordering::Relaxed), c[1].load(Ordering::Relaxed), c[2].load(Ordering::Relaxed));
            format!("{name} {:.2} ms ({:.0} packets, {:.1} us each; waits {:.2} ms)", ns as f64 / flips / 1e6, n as f64 / flips, ns as f64 / n.max(1) as f64 / 1e3, w as f64 / flips / 1e6)
        })
        .collect();
    let mut s = format!("    graphics command processor per flip by packet class (waits apart; {:.2} ms in all): {}\n", total as f64 / flips / 1e6, parts.join("; "));
    let why: Vec<String> = SERIAL_WHY.iter().zip(SERIAL_WHY_NAMES.into_iter().chain([SERIAL_WHY_MULTI, SERIAL_WHY_BACK])).map(|(c, name)| format!("{name} {:.1}", c.load(Ordering::Relaxed) as f64 / flips)).collect();
    s.push_str(&format!("    its serial commands per flip by why they were not in a parallel run: {}\n", why.join(", ")));
    let d: Vec<f64> = DRAW_ORIGIN.iter().map(|c| c.load(Ordering::Relaxed) as f64 / flips).collect();
    let dt: Vec<String> = ["a run's first chunk", "the rest of a stopped chunk", "runs too short to split", "other", "the packet a worker stopped at"]
        .iter()
        .zip(DRAW_ORIGIN.iter().zip(&DRAW_ORIGIN_NS))
        .map(|(name, (n, t))| {
            let (n, ns, w) = (n.load(Ordering::Relaxed), t[0].load(Ordering::Relaxed), t[1].load(Ordering::Relaxed));
            format!("{name} {:.1} packets {:.2} ms ({:.1} us each; waits {:.2} ms, {:.1} us each)", n as f64 / flips, ns as f64 / flips / 1e6, ns as f64 / n.max(1) as f64 / 1e3, w as f64 / flips / 1e6, w as f64 / n.max(1) as f64 / 1e3)
        })
        .collect();
    s.push_str(&format!("    its draw packets per flip by origin, timed as the classes (waits apart): {}\n", dt.join("; ")));
    {
        use super::exec::{RELOAD_CPU, RELOAD_GPU_NO};
        let g: Vec<String> = ["held or parallel recorder", "tune off / no front end 2", "homes", "refused by the image cache", "no mirror place", "no buffers", "recording failed", "done", "outside the mirror: tune 3", "outside: gated on the mirror's watch", "outside: shadow merge failed", "outside: not imported whole", "done from the import", "outside: a CPU write of ours to come there", "(asked outside with any CPU write to come)"].iter().zip(RELOAD_GPU_NO.iter()).map(|(n, c)| format!("{n} {:.2}", c.load(Ordering::Relaxed) as f64 / flips)).collect();
        let c: Vec<String> = ["none gated", "stopped", "recording", "no mirror place", "outside: tune 3", "outside: shadow merge failed", "outside: not imported whole", "done", "metadata from the import", "outside: under a home", "outside: a CPU write of ours to come there", "(asked outside with any CPU write to come)"].iter().zip(super::exec::CLEAR_GPU_NO.iter()).map(|(n, c)| format!("{n} {:.2}", c.load(Ordering::Relaxed) as f64 / flips)).collect();
        #[cfg(gpu_metal)]
        s.push_str(&format!("    reads of the import without front end 2 (asked; given with a CPU write elsewhere to come; refused: the batch's own writes, an earlier batch's, a home, not imported whole; batches handed over first), per flip: {:?}\n", super::exec::IMPORT_READS.each_ref().map(|c| (c.load(Ordering::Relaxed) as f64 / flips * 100.0).round() / 100.0)));
        let left: Vec<String> = super::images::CLEARS_LEFT.iter().map(|c| format!("{:.2}", c.load(Ordering::Relaxed) as f64 / flips)).collect();
        let k: Vec<u64> = super::exec::RELOAD_CHECK.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        if k[0] + k[4] > 0 {
            s.push_str(&format!("    reload check (images reloaded from the import): {} checked, {} differing from the source the card read beside the reload ({} of {} bytes), {} not checkable; sources moved after the reload read them {} ({} bytes)\n", k[0], k[1], k[3], k[2], k[4], k[5], k[6]));
        }
        if k[7] > 0 {
            s.push_str(&format!("    reload check, old way (tune image_reload_gpu 3): {} checked, sources moved by the next drain after the CPU read them {} ({} bytes)\n", k[7], k[8], k[9]));
        }
        s.push_str(&format!("    fast clears decided in the command stream per flip: {}; left before (parallel recorder, compute batch, off/other) [{}]; of targets first bound inside a parallel run: applied by a recorder {}, its chunk stopped {}; depth images joined with their form with stencil {}\n", c.join(", "), left.join(", "), super::exec::FIRST_CLEARS[0].load(Ordering::Relaxed), super::exec::FIRST_CLEARS[1].load(Ordering::Relaxed), super::images::DEPTH_JOINS.load(Ordering::Relaxed)));
        s.push_str(&super::exec::clear_check_line());
        let (ns, n) = (RELOAD_CPU[0].load(Ordering::Relaxed), RELOAD_CPU[1].load(Ordering::Relaxed));
        s.push_str(&format!("    overwritten images' reloads in the command stream per flip: {}; on the CPU after a drain {:.2} a flip, {:.2} ms a flip ({:.0} us each)\n", g.join(", "), n as f64 / flips, ns as f64 / flips / 1e6, ns as f64 / n.max(1) as f64 / 1e3));
    }
    let mut places: Vec<(StopPlace, [u64; 3])> = STOP_PLACES.lock().as_ref().map(|m| m.iter().map(|(k, v)| (*k, *v)).collect()).unwrap_or_default();
    let stops: u64 = places.iter().map(|p| p.1[0]).sum();
    places.sort_by_key(|p| std::cmp::Reverse(p.1[0]));
    let top: Vec<String> = places.iter().take(10).map(|((sig, i, off, why, img), v)| format!("run {sig:#x} chunk {i} +{off:#x} {why} image {img:#x}: {:.2} a flip, in {} flips", v[0] as f64 / flips, v[2])).collect();
    s.push_str(&format!(
        "    its draws per flip by origin: a run's first chunk {:.1}, the rest of a chunk its worker stopped {:.1}, runs too short to split {:.1}, other {:.1}; chunks stopped {:.1} a flip at {} places, the most: {}\n",
        d[0], d[1], d[2], d[3], stops as f64 / flips, places.len(), top.join("; ")
    ));
    let per = |c: &AtomicU64| c.load(Ordering::Relaxed) as f64 / flips;
    let draws: Vec<String> = SERIAL_WHY_DRAWS.iter().zip(SERIAL_WHY_NAMES.into_iter().chain([SERIAL_WHY_MULTI, SERIAL_WHY_BACK])).filter(|(c, _)| c.load(Ordering::Relaxed) > 0).map(|(c, name)| format!("{name} {:.1}", per(c))).collect();
    s.push_str(&format!(
        "    the same with a multi-draw's records counted, {:.1} in all: {}; multi-draws among them {:.1} packets, {:.1} records (`tune run_multi_start` {})\n",
        SERIAL_WHY_DRAWS.iter().map(per).sum::<f64>(),
        draws.join(", "),
        per(&SERIAL_MULTI[0]),
        per(&SERIAL_MULTI[1]),
        super::tune::run_multi_start()
    ));
    let re: Vec<u64> = RUN_EPOCHS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    s.push_str(&format!(
        "    its serial runs planned: {:.1} a flip, {:.1} commands a flip run in them, {:.1}% of those at the epoch their run was planned in, {:.0} us after planning on average\n",
        re[0] as f64 / flips,
        re[1] as f64 / flips,
        100.0 * re[2] as f64 / re[1].max(1) as f64,
        re[3] as f64 / re[1].max(1) as f64 / 1e3
    ));
    let ph: Vec<u64> = PLAN_PHASES.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let us = |ns: u64, n: u64| ns as f64 / n.max(1) as f64 / 1e3;
    s.push_str(&format!(
        "    planning per flip: {:.1} runs left serial at {:.1} us each; {:.1} runs split at {:.1} us each (scan {:.1}, setup {:.1}, chunk start states {:.1} (clones {:.1}; {:.0} packets walked a run, {:.0} indirect draws among them taking {:.1} us; register files' high-water marks {}/{}/{} dwords), starting workers {:.1}: getting them and the unsubmitted writes {:.1}, submitting the batch before the run {:.1}, making the run {:.1}, waking them {:.1}, the rest {:.1})\n",
        ph[1] as f64 / flips,
        us(ph[0], ph[1]),
        ph[6] as f64 / flips,
        us(ph[2] + ph[3] + ph[4] + ph[5] + ph[7] + ph[8] + ph[9] + ph[10], ph[6]),
        us(ph[2], ph[6]),
        us(ph[3], ph[6]),
        us(ph[4], ph[6]),
        us(PLAN_CLONE_NS.load(Ordering::Relaxed), ph[6]),
        PLAN_WALK[0].load(Ordering::Relaxed) as f64 / ph[6].max(1) as f64,
        PLAN_WALK[1].load(Ordering::Relaxed) as f64 / ph[6].max(1) as f64,
        us(PLAN_WALK[2].load(Ordering::Relaxed), ph[6]),
        high(Space::Ctx, CTX_DWORDS),
        high(Space::Sh, SH_DWORDS),
        high(Space::Uc, UC_DWORDS),
        us(ph[5] + ph[7] + ph[8] + ph[9] + ph[10], ph[6]),
        us(ph[7], ph[6]),
        us(ph[8], ph[6]),
        us(ph[9], ph[6]),
        us(ph[10], ph[6]),
        us(ph[5], ph[6])
    ));
    let mw: Vec<u64> = PLAN_MAIN_WRITES.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    s.push_str(&format!(
        "    runs planned with the batch's writes unsubmitted: {:.1} per flip, {:.1} of them all covered by forwarded copies ({} written ranges, {} pieces not covered)\n",
        mw[0] as f64 / flips,
        mw[1] as f64 / flips,
        mw[2],
        mw[3]
    ));
    let mut ops: Vec<(usize, u64, u64, u64)> = ACB_OPS
        .iter()
        .enumerate()
        .map(|(k, c)| (k, c[0].load(Ordering::Relaxed), c[1].load(Ordering::Relaxed), c[2].load(Ordering::Relaxed)))
        .filter(|&(_, ns, _, w)| ns + w > 0)
        .collect();
    if !ops.is_empty() {
        let all: u64 = ops.iter().map(|o| o.1).sum();
        ops.sort_by_key(|o| std::cmp::Reverse(o.1));
        let parts: Vec<String> = ops
            .iter()
            .map(|&(k, ns, n, w)| format!("{} {:.2} ms ({:.0} packets, {:.1} us each; waits {:.2} ms)", op_name(k as u32), ns as f64 / flips / 1e6, n as f64 / flips, ns as f64 / n.max(1) as f64 / 1e3, w as f64 / flips / 1e6))
            .collect();
        s.push_str(&format!("    compute queue {:#x} per flip by packet (waits apart; {:.2} ms in all): {}\n", super::tune::cp_classes_acb(), all as f64 / flips / 1e6, parts.join("; ")));
        let why: Vec<String> = SERIAL_WHY_ACB.iter().zip(SERIAL_WHY_NAMES.iter().copied().chain(["in its own chunks of runs"])).map(|(c, name)| format!("{name} {:.1}", c.load(Ordering::Relaxed) as f64 / flips)).collect();
        s.push_str(&format!("    its commands per flip by why they were not in a parallel run: {}\n", why.join(", ")));
        let h: Vec<u64> = HS_CENSUS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        s.push_str(&format!("    its stretches through label writes, label waits and flushes (census): {:.1} a flip, {:.1} commands a flip in them, {:.1} of those in stretches long enough to split\n", h[0] as f64 / flips, h[1] as f64 / flips, h[2] as f64 / flips));
    }
    let mut ops: Vec<(usize, u64, u64, u64)> = STRETCH_OPS
        .iter()
        .enumerate()
        .map(|(k, c)| (k, c[0].load(Ordering::Relaxed), c[1].load(Ordering::Relaxed), c[2].load(Ordering::Relaxed)))
        .filter(|&(_, ns, _, w)| ns + w > 0)
        .collect();
    if !ops.is_empty() {
        let all: u64 = ops.iter().map(|o| o.1).sum();
        ops.sort_by_key(|o| std::cmp::Reverse(o.1));
        let parts: Vec<String> = ops
            .iter()
            .take(14)
            .map(|&(k, ns, n, w)| format!("{} {:.2} ms ({:.0} packets, {:.1} us each; waits {:.2} ms)", op_name(k as u32), ns as f64 / flips / 1e6, n as f64 / flips, ns as f64 / n.max(1) as f64 / 1e3, w as f64 / flips / 1e6))
            .collect();
        s.push_str(&format!("    the graphics command processor past label waits per flip by packet (waits apart; {:.2} ms in all): {}\n", all as f64 / flips / 1e6, parts.join("; ")));
    }
    for (g, gname) in IDRAW_GROUP_NAMES.iter().enumerate() {
        let id: Vec<String> = IDRAW_PARTS[6 * g..6 * g + 6]
            .iter()
            .zip(IDRAW_PART_NAMES)
            .map(|(c, name)| {
                let (n, ns) = (c[0].load(Ordering::Relaxed), c[1].load(Ordering::Relaxed));
                format!("{name} {:.0} a flip at {:.2} us ({:.2} ms)", n as f64 / flips, ns as f64 / n.max(1) as f64 / 1e3, ns as f64 / flips / 1e6)
            })
            .collect();
        s.push_str(&format!("    draws of {gname} by part: {}\n", id.join("; ")));
    }
    s
}

pub fn wait_stats() -> String {
    let mut s = epoch_wait_lines();
    s.push_str(&wait_stats_inner());
    s
}

fn cpwait_captures_max() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_TIMELINE_ON_CPWAIT").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
static CPWAIT_CAPTURES: AtomicU64 = AtomicU64::new(0);
fn cpwait_captures_left() -> bool {
    let m = cpwait_captures_max();
    m != 0
        && CPWAIT_CAPTURES.load(Ordering::Relaxed) < m as u64
        && !super::timeline::on()
        && super::FRAMES.load(Ordering::Relaxed) >= CPWAIT_NEXT_FLIP.load(Ordering::Relaxed).max(cpwait_after_flip())
}
/// `DS_TIMELINE_ON_CPWAIT_AFTER=<flip>`: no capture before that flip; later captures at least
/// `DS_TIMELINE_ON_CPWAIT_GAP` flips apart (default 600), so they spread over a long session.
fn cpwait_after_flip() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_TIMELINE_ON_CPWAIT_AFTER").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
fn cpwait_gap() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_TIMELINE_ON_CPWAIT_GAP").ok().and_then(|v| v.parse().ok()).unwrap_or(600))
}
static CPWAIT_NEXT_FLIP: AtomicU64 = AtomicU64::new(0);
fn cpwait_capture_start(a: u64) {
    let n = CPWAIT_CAPTURES.fetch_add(1, Ordering::Relaxed);
    if n >= cpwait_captures_max() as u64 {
        return;
    }
    CPWAIT_NEXT_FLIP.store(super::FRAMES.load(Ordering::Relaxed) + cpwait_gap(), Ordering::Relaxed);
    let by = last_write(a).map(|w| w.0).unwrap_or_default();
    match super::timeline::start(3) {
        Ok(()) => crate::info!("timeline on a graphics CP wait: label {a:#x} written by {by}, 10 ms in (capture {})", n + 1),
        Err(e) => crate::warn!("timeline on a graphics CP wait: {e}"),
    }
}

/// Blocking label waits by waiter and writer, longest total first.
fn wait_stats_inner() -> String {
    let g = WAIT_STATS.lock();
    let Some(m) = g.as_ref() else { return String::new() };
    let mut v: Vec<(&(String, String), &(u64, u64))> = m.iter().collect();
    v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
    let mut s = format!("    label waits (waiter <- last writer: count, total ms, mean us; {} sleeps on wakes, `label_wake`):\n", WAKE_SLEEPS.load(Ordering::Relaxed));
    for ((w, by), (n, ns)) in v.iter().take(24) {
        s.push_str(&format!("      {w} <- {by}: {n}, {} ms, {} us\n", ns / 1_000_000, ns / 1000 / (*n).max(1)));
    }
    s
}

/// Blocking label waits of 1 ms or more by (waiter, last writer, label):
/// [count, ns, ended in memory with no promise for the label, ended in
/// memory with a promise for it (of a value that did not satisfy the wait or
/// made after the wait ended), passed on a promise, latched]; the first 40
/// are logged in detail (`long_wait`).
static LONG_WAITS: parking_lot::Mutex<Option<HashMap<(String, String, u64), [u64; 7]>>> = parking_lot::Mutex::new(None);
static LONG_WAITS_LOGGED: AtomicU64 = AtomicU64::new(0);

/// A blocking wait on `a` that lasted `ns` and ended as `kind` (b'E': the
/// value in memory, b'P': a promise, b'L': latched).
#[allow(clippy::too_many_arguments)]
fn long_wait(waiter: &str, a: u64, wide: bool, func: u32, mask: u64, reference: u64, at: u64, t0: Instant, kind: u8) {
    let ns = t0.elapsed().as_nanos() as u64;
    if ns < 1_000_000 {
        return;
    }
    let (by, wv, wpk) = last_write(a).unwrap_or_else(|| ("cpu".into(), 0, 0));
    if waiter == "gpu-gfx" {
        super::hitch::note_since(super::hitch::Kind::CpWait, t0, || format!("label {a:#x} written by {by}"));
    }
    let p = PROMISES.lock().as_ref().and_then(|m| m.get(&a).copied());
    let slot = match (kind, p) {
        (b'P', _) => 4,
        (b'L', _) => 5,
        (b'K', _) => 6,
        (_, None) => 2,
        _ => 3,
    };
    {
        let mut g = LONG_WAITS.lock();
        let e = g.get_or_insert_with(HashMap::new).entry((waiter.to_string(), by.clone(), a)).or_default();
        e[0] += 1;
        e[1] += ns;
        e[slot] += 1;
    }
    // DS_TRACE_WAITS=<queue>: that queue's long waits (the first 200), with
    // the same detail, whenever they happen; `tune trace_waits <n>`: the
    // graphics CP's next n.
    static TRACE_Q: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    static TRACED_Q: AtomicU64 = AtomicU64::new(0);
    // (`DS_TRACE_WAITS_AFTER=<seconds>`: only from that time of the run on, the first 200 of a
    // cutscene's waits rather than the boot's.)
    static TRACE_AFTER: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let after = *TRACE_AFTER.get_or_init(|| std::env::var("DS_TRACE_WAITS_AFTER").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0));
    let traced = (TRACE_Q.get_or_init(|| std::env::var("DS_TRACE_WAITS").ok()).as_deref() == Some(waiter) && crate::log::elapsed_ms() >= after * 1000.0 && TRACED_Q.fetch_add(1, Ordering::Relaxed) < 200) || (waiter == "gpu-gfx" && super::tune::take_trace_waits());
    if traced || LONG_WAITS_LOGGED.fetch_add(1, Ordering::Relaxed) < 40 {
        let promise = match p {
            None => "none".to_string(),
            Some((seq, v, bytes, by_cpu, t, _)) => {
                let since = t.checked_duration_since(t0).map(|d| format!("{:.2} ms into the wait", d.as_secs_f64() * 1e3)).unwrap_or_else(|| format!("{:.2} ms before the wait", t0.duration_since(t).as_secs_f64() * 1e3));
                let vv = if wide { v } else { v & 0xFFFF_FFFF };
                format!("batch {seq} ({}; completed through {}), value {v:#x} ({bytes} bytes{}), made {since}, satisfies: {}", if by_cpu { "CPU after it" } else { "GPU in it" }, super::exec::completed_seq(), "", !(wide && bytes < 8) && compare(func, vv & mask, reference & mask))
            }
        };
        let header = if wpk != 0 && valid(wpk, 4) { unsafe { rd32(wpk) } } else { 0 };
        let op = if header >> 30 == 3 { format!("{:#04x}", (header >> 8) & 0xFF) } else { "?".into() };
        crate::info!(
            "gpu[{waiter}]: label wait {:.2} ms at {at:#x} on [{a:#x}] func {func} ref {reference:#x} mask {mask:#x} ended {} (value now {:#x}); last write {wv:#x} by {by} (packet {wpk:#x}, opcode {op}); promise: {promise}; label history:{}",
            ns as f64 / 1e6,
            match kind {
                b'P' => "on a promise",
                b'L' => "latched",
                b'K' => "as its counter moved on past it",
                _ => "in memory",
            },
            if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 },
            label_history(a, 10)
        );
    }
}

/// Long label waits by waiter, writer and label (profile report).
pub fn long_waits_line() -> String {
    let g = LONG_WAITS.lock();
    let Some(m) = g.as_ref() else { return String::new() };
    let mut v: Vec<_> = m.iter().collect();
    v.sort_by_key(|(_, e)| std::cmp::Reverse(e[1]));
    let parts: Vec<String> = v
        .iter()
        .take(10)
        .map(|((w, by, a), e)| format!("{w} <- {by} [{a:#x}]: {} waits {:.1} ms (in memory without a promise {}, with one {}, on a promise {}, latched {}, its counter moved on {})", e[0], e[1] as f64 / 1e6, e[2], e[3], e[4], e[5], e[6]))
        .collect();
    format!("    label waits of 1 ms or more: {}\n", parts.join("; "))
}

/// The last CP write to the label-sized word at `addr` (wait traces).
pub fn last_write_info(addr: u64) -> Option<String> {
    last_write(addr).map(|(q, v, pk)| format!("{q} wrote {v:#x} (packet {pk:#x})"))
}

fn last_write(addr: u64) -> Option<(String, u64, u64)> {
    LAST_WRITE.lock().as_ref()?.get(&(addr & !7)).map(|(q, v, pk, _)| (q.to_string(), *v, *pk))
}

/// `last_write` with the exact address written.
fn last_write_at(addr: u64) -> Option<(&'static str, u64, u64, u64)> {
    LAST_WRITE.lock().as_ref()?.get(&(addr & !7)).cloned()
}

/// Whether a CP write to exactly `addr` recorded for the label (`LABEL_WRITES`)
/// had value `v` (the low half for 4-byte labels).
fn label_wrote(addr: u64, wide: bool, v: u64) -> bool {
    let g = LABEL_WRITES.lock();
    let Some(h) = g.as_ref().and_then(|m| m.get(&addr)) else { return false };
    h.iter().any(|&(_, w)| if wide { w == v } else { w as u32 == v as u32 })
}

/// What the queue thread is doing (diagnostics).
pub static STATE: parking_lot::Mutex<Vec<(String, String)>> = parking_lot::Mutex::new(Vec::new());

/// A command processor's state while it records past a run or a label
/// wait into held batches (`Cp::held`, `Cp::past_start`).
pub struct HeldCp {
    /// Why and where (packet address) it stopped.
    pub stop: Option<(&'static str, u64)>,
    /// Draws and dispatches recorded.
    pub commands: u64,
}

fn set_state(name: &str, s: String) {
    let mut g = STATE.lock();
    match g.iter_mut().find(|(n, _)| n == name) {
        Some(e) => e.1 = s,
        None => g.push((name.to_string(), s)),
    }
}

/// How a DMA_DATA copy of guest memory is carried out.
#[derive(Debug, PartialEq)]
enum DmaCopy {
    /// Onto itself: how titles bring memory (a shader's code) into the cache; nothing changes.
    Nothing,
    /// Apart from its source, in whole dwords: a GPU copy can do it.
    Gpu,
    /// By the CPU: an address that stays in place, an overlap, or odd bytes.
    Cpu,
}

/// `odd` (`tune odd_copies`): a length that is no whole number of dwords is the GPU's too (its
/// copies count in bytes; only the addresses must be dword ones, `Exec::gpu_cp_store`).
fn dma_copy(src: u64, dst: u64, bytes: u64, stepped: bool, odd: bool) -> DmaCopy {
    if stepped {
        DmaCopy::Cpu
    } else if src == dst {
        DmaCopy::Nothing
    } else if src.abs_diff(dst) < bytes || (src | dst) % 4 != 0 || (bytes % 4 != 0 && !odd) {
        DmaCopy::Cpu
    } else {
        DmaCopy::Gpu
    }
}

/// `DS_DMA_CENSUS=1` (diagnosis): the memory copies of DMA_DATA by queue, size and whether each
/// was put behind GPU work, with one example's addresses; logged every 2,000 copies.
fn dma_census(queue: &str, src: u64, dst: u64, bytes: u64, stepped: bool, behind: bool) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS_DMA_CENSUS").ok().as_deref() == Some("1")) {
        return;
    }
    type Seen = std::collections::HashMap<(String, u64, bool, bool), (u64, u64, u64)>;
    static SEEN: std::sync::Mutex<Option<(u64, Seen)>> = std::sync::Mutex::new(None);
    let mut seen = SEEN.lock().unwrap();
    let (n, kinds) = seen.get_or_insert_with(Default::default);
    kinds.entry((queue.to_string(), bytes, stepped, behind)).and_modify(|k| *k = (k.0 + 1, src, dst)).or_insert((1, src, dst));
    *n += 1;
    if *n % 2_000 == 0 {
        let mut v: Vec<_> = kinds.iter().collect();
        v.sort_by_key(|(_, k)| std::cmp::Reverse(k.0));
        for ((q, bytes, stepped, behind), (count, src, dst)) in v.into_iter().take(24) {
            crate::info!("dma census {n}: {q} {bytes:#x} bytes{} {}: {count} (last {src:#x} -> {dst:#x})", if *stepped { " stepped" } else { "" }, if *behind { "behind GPU work" } else { "at once" });
        }
        kinds.clear();
    }
}

impl Cp {
    /// A command processor whose context registers hold the clear-state values, as a queue's
    /// context does before its first packet: titles may draw without a CLEAR_STATE or a write
    /// of registers whose defaults suit them (GTA 6 never sets CB_COLOR_CONTROL, whose
    /// default is the normal colour mode; all zeros would disable colour writes).
    pub fn new(name: &str, compute: bool) -> Cp {
        let mut cp = Cp {
            name: name.to_string(),
            eop_source: eop_source(name),
            last_draw: std::borrow::Cow::Borrowed(""),
            args_checked: None,
            repeat_ok: false,
            ctx_dirty: true,
            hull_index: (0, 0),
            ps_dirty: true,
            ps_epoch: 0,
            last_draw_progs: (0, 0, 0),
            same_run: 0,
            compute,
            regs: Regs::new(),
            #[cfg(gpu_metal)]
            stage_cache: (!compute).then(StageCacheRegs::new).flatten(),
            ir_check: super::ircheck::on().then(|| Box::new(super::ircheck::IrCheck::new(CTX_DWORDS, SH_DWORDS, UC_DWORDS, context_defaults()))),
            list_mode: false,
            list_completion: None,
            index_base: 0,
            index_count: 0,
            num_instances: 1,
            draw_indirect_base: 0,
            dispatch_indirect_base: 0,
            markers: Vec::new(),
            ctx_stack: Vec::new(),
            cur_packet: 0,
            multi_first: (0, 0),
            multi_to: u32::MAX,
            cur_opcode: 0,
            waiting_on: 0,
            wait_flag: None,
            unknown_seen: HashSet::new(),
            notes_seen: HashSet::new(),
            depth: 0,
            exec: None,
            relay_exec: false,
            relay_parked: None,
            exec_failed: false,
            fe2_view: (super::fe2::wanted() && super::fe2::views_on() && (compute || super::fe2::gfx_views())).then(|| super::fe2::view_cell(name)),
            fence_pending: false,
            fence_kind: 0,
            fence_wb: false,
            pred: None,
            submitted_at: None,
            sub_index: 0,
            rewind_sub: None,
            more_follows: None,
            queued_bufs: None,
            next_in_submission: false,
            region: (0, 0),
            packet_end: 0,
            marks: Default::default(),
            ahead: std::collections::VecDeque::new(),
            cur_ahead: std::cell::RefCell::new([None, None]),
            scan_regs: std::cell::RefCell::new((Vec::new(), Vec::new())),
            compile_ctx: std::cell::Cell::new(None),
            callers: Vec::new(),
            sub_bufs: Vec::new(),
            wait_ctx: None,
            par: None,
            par_skip: (0, 0),
            par_skip_n: 0,
            par_skip_from: 0,
            pre_plan: None,
            run_watch: None,
            par_pool: super::par::Pool::new(),
            chunk_costs: None,
            chunk_waits: std::sync::Arc::from(Vec::new()),
            hs_until: (0, 0),
            stop_rest: (0, 0),
            run_costs: HashMap::new(),
            prog_costs: Default::default(),
            run_costs_pruned: u64::MAX,
            run_cuts: HashMap::new(),
            last_wait_gpu: false,
            last_wait_kind: b'-',
            last_wait_func: 0,
            passed: HashMap::new(),
            last_wait_epoch: 0,
            held: None,
            main_gfx: name == "gpu-gfx",
            past: None,
            past_wait: None,
            list_dumps: 0,
            list_dumped: false,
            settling: false,
            held_polls: Vec::new(),
            cur_buf: 0,
            rewind: None,
        };
        cp.clear_context();
        cp
    }

    /// Where to run from next (buffer index and address) after a stretch
    /// recorded past a run was dropped (`past_settle`).
    pub fn take_rewind(&mut self) -> Option<(usize, u64, u64)> {
        self.rewind.take()
    }

    /// Where to run from after a stretch past a label wait that began in an
    /// earlier submission was dropped: (submission, buffer, address, its region's end).
    pub fn take_rewind_sub(&mut self) -> Option<(u64, usize, u64, u64)> {
        self.rewind_sub.take()
    }

    /// Whether a rewind into an earlier submission is pending (the queue's
    /// worker stops running the current one).
    pub fn rewind_sub_pending(&self) -> bool {
        self.rewind_sub.is_some()
    }

    /// Whether recording past a run goes on at the end of the command buffer
    /// being run into the submission's next one instead of stopping there,
    /// and past a label wait also into the next title submission when one is
    /// queued. (Past a run into the next submission too, `tune past_subs`,
    /// lost 2.8% in the old front end, FINDINGS.md 2026-10-23: longer
    /// stretches held work back from the GPU; removed on 2026-11-01.)
    ///
    /// The place to go back to is run again to the end of its region (`region`), not of the
    /// title's buffer: in one it chained to, the buffer had run again from its start, its
    /// commands twice (SAROS: "rewind outside its command buffer", then the GPU stalled).
    fn past_goes_on(&self) -> bool {
        let more = || self.more_follows.as_ref().is_some_and(|f| f());
        self.depth == 1
            && (self.past.as_ref().is_some_and(|p| p.across && (self.next_in_submission || (super::tune::past_subs() && more())))
                || (self.past_wait.is_some() && (self.next_in_submission || more())))
    }

    /// Whether `a` lies in `region`, its end included.
    fn in_region(region: (u64, u64), a: u64) -> bool {
        a >= region.0 && a <= region.1
    }

    /// Whether what this command processor records now may be recorded
    /// again from an earlier title submission (a stretch past a label
    /// wait, or past a run with `tune past_subs`): the queue's worker keeps
    /// the submissions it runs through meanwhile (`take_rewind_sub`).
    pub fn holds_across(&self) -> bool {
        self.past_wait.is_some() || (super::tune::past_subs() && self.past.is_some())
    }

    pub fn chunk_state(&self) -> ChunkState {
        let (c, s, u) = if super::tune::lean_regs() { (high(Space::Ctx, CTX_DWORDS), high(Space::Sh, SH_DWORDS), high(Space::Uc, UC_DWORDS)) } else { (CTX_DWORDS, SH_DWORDS, UC_DWORDS) };
        ChunkState {
            regs: Regs { ctx: self.regs.ctx[..c].to_vec(), sh: self.regs.sh[..s].to_vec(), uc: self.regs.uc[..u].to_vec() },
            control: self.control_state(),
        }
    }

    #[cfg(gpu_metal)]
    pub(super) fn draw_stage_keys(&self) -> Option<[(u64, u64); 2]> {
        self.stage_cache.as_ref().map(|s| s.epochs.map(|epoch| (s.id, epoch)))
    }

    #[cfg(gpu_metal)]
    fn invalidate_draw_stages(&mut self) {
        if let Some(s) = self.stage_cache.as_mut() {
            s.epochs.iter_mut().for_each(|epoch| *epoch += 1);
        }
    }

    pub fn set_chunk_state(&mut self, s: &ChunkState) {
        #[cfg(gpu_metal)]
        self.invalidate_draw_stages();
        self.repeat_ok = false;
        self.ctx_dirty = true;
        self.ps_dirty = true;
        copy_prefix(&mut self.regs.ctx, &s.regs.ctx, high(Space::Ctx, CTX_DWORDS));
        copy_prefix(&mut self.regs.sh, &s.regs.sh, high(Space::Sh, SH_DWORDS));
        copy_prefix(&mut self.regs.uc, &s.regs.uc, high(Space::Uc, UC_DWORDS));
        if let Some(c) = &mut self.ir_check {
            c.set_state(s);
        }
        self.index_base = s.control.index_base;
        self.index_count = s.control.index_count;
        self.num_instances = s.control.num_instances;
        self.draw_indirect_base = s.control.draw_indirect_base;
        self.dispatch_indirect_base = s.control.dispatch_indirect_base;
    }

    /// Gives this (worker) command processor a deferred executor.
    pub fn make_worker_exec(&mut self) -> Result<(), String> {
        let mut e = super::backend::VulkanQueue::new(&self.name)?;
        e.set_deferred();
        e.set_par_worker();
        self.exec = Some(Box::new(e));
        Ok(())
    }

    /// Whether the shape trace logs now (`DS_CB_SHAPE`).
    fn shape(&self) -> bool {
        self.main_gfx && super::FRAMES.load(Ordering::Relaxed) == cb_shape_flip() && CB_SHAPE_LINES.fetch_add(1, Ordering::Relaxed) < 30_000
    }

    fn held_tag(&self) -> &'static str {
        if self.past.is_some() {
            " (past a run)"
        } else if self.past_wait.is_some() {
            " (past a label wait)"
        } else {
            ""
        }
    }

    /// Stops recording ahead at the packet at `at` (it and what follows are
    /// left to the main command processor).
    fn held_stop(&mut self, why: &'static str, at: u64) {
        if self.shape() {
            crate::info!("cb shape: stop {why} at {at:#x}, depth {}{}", self.depth, self.held_tag());
        }
        if let Some(e) = self.exec.as_mut() {
            e.stop_held(why);
        }
        if let Some(h) = self.held.as_mut() {
            if h.stop.is_none() {
                h.stop = Some((why, at));
            }
        }
    }

    /// Whether recording into held batches stops after the packet at `cur`:
    /// it stopped in it (at `cur`).
    fn held_halted(&mut self, cur: u64) -> bool {
        let stopped = self.exec.as_ref().filter(|e| e.stopped).map(|e| e.stop_why);
        let Some(h) = self.held.as_mut() else { return false };
        if h.stop.is_some() {
            return true;
        }
        if let Some(why) = stopped {
            h.stop = Some((if why.is_empty() { "stopped" } else { why }, cur));
            return true;
        }
        false
    }

    /// Packets recording into held batches does not execute: what it cannot
    /// do before the work it comes after is done (a flip, a display buffer
    /// still shown, CP effects other than label writes, branches on memory).
    fn held_refuses(&self, node: &Node) -> Option<&'static str> {
        match node.op {
            Op::Frame(Frame::Flip { .. }) => Some("next flip"),
            Op::Frame(Frame::WaitSafe { handle, buffer }) => crate::hle::libs::videoout::buffer_busy(handle, buffer).then_some("display buffer wait"),
            Op::Memory(Memory::LodStats { .. }) => Some("LOD statistics"),
            // (Also COND_INDIRECT_BUFFER, sceAgcCbBranch's form.)
            Op::Control(Control::Branch { .. }) => Some("branch"),
            Op::Memory(Memory::Dma(_)) => Some("DMA_DATA"),
            Op::Memory(Memory::Copy { .. }) => Some("COPY_DATA"),
            // (Past a run or a wait, a REWIND whose packets the CPU has already marked valid runs
            // as at the main command processor: a synchronization scope ends, nothing waits. GTA
            // VI's stretches past label waits ended at 248 of them in 25 s, 5 ms each, show4.
            // `DS_HELD_REWIND=0`: every REWIND stops.)
            Op::Control(Control::Rewind { valid }) if (self.past.is_some() || self.past_wait.is_some()) && held_rewind() && (valid || unsafe { rd32(node.source.address + 4) } & (1 << 31) != 0) => None,
            Op::Control(Control::Rewind { .. }) => Some("REWIND"),
            Op::Control(Control::Conditional { .. }) => Some("COND_EXEC"),
            // (Past a label wait at depth 1, a chained buffer is followed: it replaces the rest of
            // the region, `Flow::Chain`, and a drop rewinds by buffer and region as across buffers,
            // `past_wait_settle`. GTA VI's segments end in one: after REWINDs passed, 252 of 490
            // stretches stopped there after 1.8 commands, rw1. Calls still stop. `DS_HELD_CHAIN=0`:
            // every indirect buffer stops.)
            Op::Control(Control::Buffer { chain: true, .. }) if self.past_wait.is_some() && self.past.is_none() && self.depth == 1 && held_chain() => None,
            Op::Control(Control::Buffer { .. }) if self.past.is_some() || self.past_wait.is_some() => Some("indirect buffer"),
            _ => None,
        }
    }

    /// WAIT_REG_MEM recorded into held batches (`Cp::past_start`): a wait
    /// passes on its own label writes, else on memory or another queue's
    /// promise; otherwise the stretch stops there.
    fn held_wait(&mut self, control: u32, a: u64, wide: bool, reference: u64, mask: u64) -> Flow {
        let func = control & 7;
        if (control >> 4) & 3 != 1 || !valid(a, 8) {
            return Flow::Next;
        }
        // Past a label wait, a wait for the same value passes when that one
        // does (the stretch settles on it).
        if self.past_wait.as_deref().is_some_and(|w| w.a == a && w.wide == wide && w.control & 7 == func && w.reference == reference && w.mask == mask) {
            return Flow::Next;
        }
        let pass = |v: u64| compare(func, v & mask, reference & mask);
        let read = move || if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
        let at = self.cur_packet;
        // Its own write comes last.
        if let Some((v, bytes)) = self.exec.as_ref().and_then(|e| e.open_promise(a)) {
            let v = if wide { v } else { v & 0xFFFF_FFFF };
            if !(wide && bytes < 8) && pass(v) {
                if let Some(e) = self.exec.as_mut() {
                    e.order_after_open_writes();
                }
                label_event(&self.name, b'o', a, v, reference, at);
                return Flow::Next;
            }
            label_event(&self.name, b'x', a, v, reference, at);
            self.held_stop("label wait (its own value)", at);
            return Flow::Next;
        }
        if pass(read()) {
            if let Some(e) = self.exec.as_mut() {
                e.note_held_reads(&[(a, if wide { 8 } else { 4 })], 3);
            }
            if self.past_wait.is_some() {
                self.held_polls.push((a, wide, func, mask, reference));
            }
            label_event(&self.name, b'i', a, read(), reference, at);
            return Flow::Next;
        }
        if let Some((seq, by_cpu, _)) = promised(a, wide, func, mask, reference) {
            if let Some(e) = self.exec.as_mut() {
                e.depend_on(seq, by_cpu);
            }
            label_event(&self.name, b'p', a, read(), reference, at);
            return Flow::Next;
        }
        if self.submitted_at.is_some_and(|since| missed_write(a, wide, func, mask, reference, since)) || counter_passed(a, wide, func, mask, reference, false) {
            label_event(&self.name, b'm', a, read(), reference, at);
            return Flow::Next;
        }
        label_event(&self.name, b'x', a, read(), reference, at);
        self.held_stop("label wait", at);
        Flow::Next
    }

    pub fn chunk_start(&mut self) {
        // (Marks seen in an earlier run: its buffers may have been written again.)
        self.marks = super::rewinds::Marks::of_a_worker();
        if let Some(e) = self.exec.as_mut() {
            e.stopped = false;
            e.stop_why = "";
            e.chunk_reads.clear();
            e.chunk_staged.clear();
            e.chunk_slot_reads.clear();
            e.chunk_snaps.clear();
            e.stale_reads.clear();
            e.stale_writes.clear();
        }
    }

    /// Closes the batch a chunk recorded into.
    pub fn chunk_finish(&mut self) {
        if let Some(e) = self.exec.as_mut() {
            e.close();
        }
    }

    /// A multi-draw packet with a fixed count as one indirect command, its records taken by the GPU
    /// (`tune bundle_draws`): the processor neither waits for them nor records draw after draw. The
    /// start instance reaches the vertex stage as gl_BaseInstance, each draw's own. None: drawn one
    /// by one, with the records read here.
    fn draw_bundle(&mut self, indexed: bool, first: u64, locations: ir::Locations, inst_loc: u32, draw_index: ir::DrawIndex, count: u32, stride: u64) -> Option<String> {
        let way = super::tune::bundle_draws();
        if way == 0 || count == 0 {
            return None;
        }
        let not = |k: usize| {
            BUNDLES[k].fetch_add(1, Ordering::Relaxed);
            None
        };
        if locations.base_vertex != 0 || self.base_register() != 0 {
            return not(1);
        }
        if draw_index.register(0).is_some() {
            return not(2);
        }
        if inst_loc != 0 && !self.cpu_args_base_ok(0, inst_loc) {
            return not(3);
        }
        if self.args_refused(ir::Locations { start_instance: 0, ..locations }, inst_loc) != 0 {
            return not(4);
        }
        if self.multi_draw_at(self.cur_packet) != 0 || self.multi_to < count {
            return not(5);
        }
        let size = if indexed {
            self.index_size().filter(|_| self.index_count != 0).and_then(|sz| Some((sz, super::exec::index_room(self.index_base, sz, self.index_count)?)))
        } else {
            Some((0, 3))
        };
        let Some((sz, most)) = size.filter(|_| count <= BUNDLE_MOST && stride % 4 == 0) else { return not(6) };
        let bytes = (count as u64 - 1) * stride + Draw::record_bytes(indexed);
        if way == 1 || !self.exec.as_mut().is_some_and(|e| e.bundle_reach(first, bytes, way > 2)) {
            return not(7);
        }
        if !self.exec.as_mut().is_some_and(|e| e.args_fit(count as u64)) {
            return not(10);
        }
        self.repeat_ok = false;
        if let Some(e) = self.exec.as_mut() {
            e.bundle = Some((first, count, stride));
        }
        let base_inst = (inst_loc != 0).then(|| (inst_loc - 0x8C) as u16);
        self.draw(super::exec::DrawArgs { count: most, instances: 1, index: indexed.then_some((self.index_base, sz)), base_vertex: Some(0), first_instance: 0, base_inst, gpu: Some(first) });
        if let Some(e) = self.exec.as_mut() {
            e.bundle = None;
        }
        if self.last_draw == super::exec::NEEDS_CPU_ARGS {
            return not(8);
        }
        BUNDLES[0].fetch_add(1, Ordering::Relaxed);
        BUNDLES[9].fetch_add(count as u64, Ordering::Relaxed);
        Some(format!("{count} draws as one command ({})", std::mem::take(&mut self.last_draw)))
    }

    /// The first draw not executed yet of the multi-draw packet at `packet`.
    fn multi_draw_at(&self, packet: u64) -> u32 {
        if self.multi_first.0 == packet { self.multi_first.1 } else { 0 }
    }

    /// Execution goes on at `p`, inside a multi-draw packet if it names a draw. Returns the packet.
    fn go_on_at(&mut self, p: super::par::Place) -> u64 {
        self.multi_first = p;
        p.0
    }

    /// Executes the packets in [from, to) of a run (a parallel worker):
    /// returns the place where the executor stopped (the command there
    /// and the rest are left to the main command processor), or None.
    pub fn run_chunk(&mut self, from: super::par::Place, to: super::par::Place) -> Option<super::par::Place> {
        self.multi_first = from;
        if let Some(e) = self.exec.as_mut() {
            e.images_at = super::images::IMAGES_REPLACED.load(Ordering::Acquire);
        }
        let stopped = self.run_chunk_packets(from.0, to);
        self.multi_to = u32::MAX;
        stopped.map(|at| (at, self.multi_draw_at(at)))
    }

    /// Counts a compute queue's packet that orders later work after earlier work, or may
    /// (`orders`, `tune title_order`): on the queue's own thread and in a run's chunks alike.
    fn note_order(&mut self, op: &Op) {
        if self.compute && orders(op) {
            if let Some(e) = self.exec.as_mut() {
                e.title_ordered();
            }
        }
    }

    fn run_chunk_packets(&mut self, from: u64, to: super::par::Place) -> Option<u64> {
        let f = Fetched::new(from, 0);
        let mut cur = from;
        let mut commands = 0u64;
        let mut last = crate::hostarch::cycles();
        while (cur, self.multi_draw_at(cur)) < to {
            if super::shutting_down() || !valid(cur, 4) {
                return Some(cur);
            }
            let h = f.rd(cur);
            let header = Header::new(h);
            let n = match header.framing() {
                Framing::Packet { payload } => payload,
                Framing::Filler => {
                    cur += 4;
                    continue;
                }
                _ => return Some(cur),
            };
            let opcode = header.opcode();
            let next = cur + 4 * (n + 1);
            let kept = if self.compute { matches!(opcode, op::WRITE_DATA | op::WAIT_REG_MEM | op::WAIT_REG_MEM64) } else { matches!(opcode, op::RELEASE_MEM | op::WAIT_REG_MEM | op::WAIT_REG_MEM64) };
            // (Multi-draws: in a run only where it holds them, `run_multi`.)
            let multi = matches!(opcode, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI) && !self.compute;
            if (next > to.0 && cur != to.0) || !valid(cur, 4 * (n + 1)) || !(is_command(opcode) || is_state(opcode) || opcode == op::NOP || par_event(opcode, self.compute) || kept || multi || (!self.compute && gfx_run_event(opcode, n, f.rd(cur + 4)))) {
                return Some(cur);
            }
            PACKETS.fetch_add(1, Ordering::Relaxed);
            self.cur_packet = cur;
            if super::exec::replay_census_on() {
                super::exec::CUR_PACKET.with(|c| c.set(cur));
            }
            self.cur_opcode = opcode;
            let p = |i: u64| f.rd(cur + 4 * (1 + i));
            // A timestamp or label wait the run holds (`run_pass`); else it
            // and the rest go to the main command processor.
            if kept {
                let node = ir::decode(cur, h, n, &p);
                // (They don't come by `packet`, and count as ordering all the same.)
                self.note_order(&node.op);
                let ok = match node.op {
                    Op::Memory(Memory::Write { destination, fixed_address, address, data }) => self.chunk_write_data(destination, fixed_address, address, data, &p),
                    op => self.chunk_pass(&op, cur),
                };
                if !ok {
                    super::par::COMMANDS.fetch_add(commands, Ordering::Relaxed);
                    self.drop_ahead();
                    return Some(cur);
                }
                cur = next;
                continue;
            }
            // Stages prepared ahead within the chunk, as in `run`.
            let command = is_command(opcode) || multi;
            if is_command(opcode) && !self.ahead.is_empty() {
                if self.ahead.front().is_some_and(|c| c.at == cur) {
                    let c = self.ahead.pop_front().unwrap();
                    *self.cur_ahead.borrow_mut() = c.stages;
                } else {
                    self.drop_ahead();
                }
            }
            // A dispatch whose pipeline turns out missing scans the chunk's
            // commands after it for more first uses, as `run` does: without
            // it a chunk compiled its new programs one after another (a 5-3
            // first visit froze 11.1 s, ~15 particle programs of ~0.7 s on
            // one of queue 0x50's workers, 2026-11-01 night).
            if command && ((matches!(opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) && super::compile::at_first_uses()) || (matches!(opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI) && super::compile::gfx_ahead())) {
                self.compile_ctx.set(Some((f.base, next, to.0)));
            }
            let node = ir::decode(cur, h, n, &p);
            self.multi_to = if cur == to.0 { to.1 } else { u32::MAX };
            let flow = self.packet(&node, &p);
            self.compile_ctx.set(None);
            if command {
                for s in self.take_ahead().iter().flatten() {
                    s.cancel();
                }
            }
            if self.exec.as_ref().is_some_and(|e| e.stopped) {
                super::par::COMMANDS.fetch_add(commands, Ordering::Relaxed);
                self.drop_ahead();
                return Some(cur);
            }
            self.multi_first = (0, 0);
            if !matches!(flow, Flow::Next) {
                self.drop_ahead();
                return Some(next);
            }
            commands += command as u64;
            if command {
                if let Some(v) = self.chunk_costs.as_mut() {
                    let now = crate::hostarch::cycles();
                    v.push(now.wrapping_sub(last).min(u32::MAX as u64) as u32);
                    last = now;
                }
            }
            cur = next;
        }
        super::par::COMMANDS.fetch_add(commands, Ordering::Relaxed);
        self.drop_ahead();
        None
    }

    /// A packet the graphics queue's runs hold although it is neither state
    /// nor a command (this queue's main command processor, planning; since
    /// 2026-11-07 evening: the vista +3.7%): `RUN_PASS_TS` the title's GPU
    /// timestamp (RELEASE_MEM of the GPU clock without an interrupt: written
    /// by the planner, `cpu_timestamp`), `RUN_PASS_WAIT` a
    /// label wait that holds in guest memory now (the work that wrote the
    /// label is done; the planner gives the run the view the wait would, a
    /// worker orders its batch after the label's writer, `Exec::xq_label`).
    /// Neither orders the run's later commands after its earlier ones on the
    /// hardware, so no dependency inside the run comes with them. A census of
    /// a vista frame: these ended a third of its serial runs.
    fn run_pass(&mut self, op: &Op) -> Option<u8> {
        if let Op::Wait(w) = op {
            // (Read as `wait` reads it.)
            if !self.compute && self.main_gfx && valid(w.at.address, 8) {
                self.before_fetch(w.at.address, 8);
            }
        }
        self.run_pass_here(op)
    }

    /// Whether a graphics run holds a multi-draw packet (since 2026-11-07
    /// evening: the vista +6.4%, Doran +0.6%): a chunk's worker reads its
    /// count and records as the main command processor would; the planner
    /// waits for GPU work still writing them first, as for indirect draws'
    /// arguments. Inside a synchronization-free run no earlier command can
    /// have written them (the hardware's fetch needs a sync packet after
    /// such writes).
    fn run_multi(&self, opc: u32) -> bool {
        !self.compute && self.main_gfx && matches!(opc, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI)
    }

    /// Whether a run may begin at a packet `opc`: at a draw or dispatch, and (`tune
    /// run_multi_start`) at a multi-draw, which a run holds anyway (`run_multi`). Without the
    /// latter all multi-draws after a run's end stayed here up to the next plain command: 97% of
    /// one title's draws come from such packets, 4.3 each.
    fn begins_run(&self, opc: u32) -> bool {
        is_command(opc) || super::tune::run_multi_start() != 0 && self.run_multi(opc)
    }

    /// `run_pass` without preparing the label's read (the scan ahead).
    fn run_pass_here(&self, op: &Op) -> Option<u8> {
        if self.compute || !self.main_gfx {
            return None;
        }
        match op {
            Op::Release(r) => {
                if r.data_kind() == 3 && !r.raises() {
                    return Some(RUN_PASS_TS);
                }
                // (Its chunk's batch writes it: `Cp::plain_label_late`.)
                (super::exec::late_labels_on() && plain_label(r).is_some()).then_some(RUN_PASS_LABEL)
            }
            Op::Wait(w) => {
                let a = w.at.address;
                if !w.at.compares_memory() || !valid(a, 8) {
                    return None;
                }
                let v = if w.at.wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
                w.test.satisfied(v).then_some(RUN_PASS_WAIT)
            }
            _ => None,
        }
    }

    /// A parallel worker meets a packet `run_pass` let into its run: records
    /// a timestamp in its batch, or orders its batch after a passed label's
    /// writer. False: the chunk stops there (the main command processor goes
    /// on from it).
    fn chunk_pass(&mut self, op: &Op, at: u64) -> bool {
        let (a, wide, test) = match op {
            Op::Release(r) => {
                if let Some((a, v, n)) = plain_label(r) {
                    if self.plain_label_late(a, v, n) {
                        return true;
                    }
                    let words = [v as u32, (v >> 32) as u32];
                    return self.exec.as_mut().is_some_and(|e| e.gpu_cp_write(a, &words[..n as usize / 4], Some((v, n)), true));
                }
                if r.data_kind() != 3 || r.raises() {
                    return false;
                }
                // (Its planner wrote it: `run_pass`.)
                let Some(e) = self.exec.as_mut() else { return false };
                e.note_sync();
                self.fence_pending = false;
                RUN_PASSED[2].fetch_add(1, Ordering::Relaxed);
                return true;
            }
            Op::Wait(w) => (w.at.address, w.at.wide, w.test),
            _ => return false,
        };
        if self.chunk_waits.binary_search(&at).is_err() {
            return false;
        }
        let v = if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
        // A wait for a label this chunk's batch writes (`gfx_handshakes`; the label's packet
        // and the wait lie between the same two commands, so in one chunk): as `wait` passes
        // on the recording batch's own value, the work after it ordered after that write. A
        // label the batch no longer holds open, or another value: the chunk stops here.
        if !self.compute && gfx_handshakes() {
            let pass = |x: u64| test.satisfied(x);
            let Some(e) = self.exec.as_mut() else { return false };
            if e.label_is_late(a) {
                e.write_late_labels();
            }
            match e.open_promise(a) {
                Some((own, bytes)) if !(wide && bytes < 8) && pass(if wide { own } else { own & 0xFFFF_FFFF }) => {
                    e.order_after_open_writes();
                    HS_STATS[1].fetch_add(1, Ordering::Relaxed);
                    return true;
                }
                Some(_) => {
                    HS_STATS[2].fetch_add(1, Ordering::Relaxed);
                    return false;
                }
                None if !pass(v) => {
                    HS_STATS[2].fetch_add(1, Ordering::Relaxed);
                    return false;
                }
                None => {}
            }
        }
        if let Some(e) = self.exec.as_mut() {
            e.xq_label(a, wide, v);
        }
        RUN_PASSED[3].fetch_add(1, Ordering::Relaxed);
        true
    }

    /// A worker's chunk: its run's segment in the graphics queue's
    /// handshake census (`gpu::hscensus`).
    pub fn set_hs_seg(&mut self, seg: u64) {
        if let Some(e) = self.exec.as_mut() {
            e.hs_seg = seg;
        }
    }

    /// The graphics queue's handshake census (`gpu::hscensus`; the main
    /// command processor at each packet): a packet a run through cache
    /// actions, partial flushes and label handshakes would still end at ends
    /// the stretch; a serial command is a segment of its own.
    fn hs_census_packet(&mut self, node: &Node) {
        let opcode = node.opcode();
        let multi = matches!(opcode, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI);
        let pass = is_state(opcode)
            || is_command(opcode)
            || multi
            || matches!(
                opcode,
                op::SET_BASE
                    | op::INDEX_TYPE
                    | op::INDEX_BASE
                    | op::INDEX_BUFFER_SIZE
                    | op::NUM_INSTANCES
                    | op::CONTEXT_CONTROL
                    | op::INDIRECT_BUFFER
                    | op::ACQUIRE_MEM
                    | op::WRITE_DATA
                    | op::RELEASE_MEM
                    | op::WAIT_REG_MEM
                    | op::WAIT_REG_MEM64
            )
            || matches!(node.op, Op::Nop | Op::Marker(_))
            || matches!(node.op, Op::Sync(IrSync::Event { event, .. }) if matches!(event & 0x3F, 7 | 0x10));
        if !pass {
            super::hscensus::boundary();
        }
        if (is_command(opcode) || multi) && self.par.is_none() {
            let seg = super::hscensus::next_segment();
            if let Some(e) = self.exec.as_mut() {
                e.hs_seg = seg;
            }
        }
    }

    /// A worker's chunk: the guest ranges CP writes of its run's earlier
    /// chunks write (`Exec::run_writes`).
    pub fn set_run_writes(&mut self, w: Vec<(u64, u64)>) {
        if let Some(e) = self.exec.as_mut() {
            e.run_writes = w;
        }
    }

    /// A compute queue's packet its run holds through a label handshake
    /// (planning; since 2026-11-07 night: queue 0x50's own work 6.7 -> 3.4
    /// ms a flip, the vista +6.5%, Doran +8.6%): `COMPUTE_PASS_WRITE` a WRITE_DATA
    /// to memory of 1-16 dwords (a worker performs it on the GPU, as this
    /// command processor does after work: `Exec::gpu_cp_write`, its label
    /// promised when its batch is submitted), `RUN_PASS_WAIT` a label wait
    /// that holds in guest memory now or on a value a WRITE_DATA earlier in
    /// the run writes (`writes`: label, value, bytes).
    fn compute_pass(&mut self, op: &Op, writes: &[(u64, u64, u8)]) -> Option<u8> {
        if !self.compute || !super::fe2::on() {
            return None;
        }
        match *op {
            Op::Memory(Memory::Write { destination, address: a, data, .. }) => {
                (matches!(destination, 1 | 2 | 5) && (1..=16).contains(&data.count) && a % 4 == 0 && valid(a, 4 * data.count as u64)).then_some(COMPUTE_PASS_WRITE)
            }
            Op::Wait(ir::Wait { at, test }) => {
                let (a, wide) = (at.address, at.wide);
                if !at.compares_memory() || !valid(a, 8) {
                    return None;
                }
                // A write earlier in the run decides it (the last one there).
                if let Some(&(_, v, bytes)) = writes.iter().rev().find(|w| w.0 == a) {
                    let v = if wide && bytes < 8 { return None } else if wide { v } else { v & 0xFFFF_FFFF };
                    return test.satisfied(v).then_some(RUN_PASS_WAIT_OWN);
                }
                self.before_fetch(a, 8);
                let v = if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
                test.satisfied(v).then_some(RUN_PASS_WAIT)
            }
            _ => None,
        }
    }

    /// A compute queue's worker performs a WRITE_DATA its run holds
    /// (`compute_pass`) on the GPU in its batch; false: the chunk stops
    /// there.
    fn chunk_write_data(&mut self, dst: u32, no_incr: bool, a: u64, data: ir::Body, p: &dyn Fn(u64) -> u32) -> bool {
        let count = data.count as u64;
        let p = |i: u64| p(data.first as u64 + i);
        if !matches!(dst, 1 | 2 | 5) || count == 0 || !valid(a, 4 * count) {
            return false;
        }
        let vals: Vec<u32> = (0..count).map(|i| p(i)).collect();
        let label = match (count, no_incr) {
            (1, _) => Some((vals[0] as u64, 4u8)),
            (2, false) => Some((vals[0] as u64 | (vals[1] as u64) << 32, 8u8)),
            _ => None,
        };
        let gpu_vals = if no_incr { vec![*vals.last().unwrap()] } else { vals.clone() };
        let Some(e) = self.exec.as_mut() else { return false };
        if !e.gpu_cp_write(a, &gpu_vals, label, false) {
            return false;
        }
        super::replay::note_cp_write(a, 4 * gpu_vals.len() as u64);
        self.fence_pending = false;
        // (Its queue's write, as `gpu_cp_write` notes the main command
        // processor's.)
        let queue = kept_name(self.name.rsplit_once("-par").map_or(self.name.as_str(), |x| x.0));
        let mut g = LAST_WRITE.lock();
        let m = g.get_or_insert_with(Default::default);
        if m.len() > 1 << 16 {
            m.clear();
        }
        m.insert(a & !7, (queue, label.map(|l| l.0).unwrap_or(gpu_vals[0] as u64), self.cur_packet, a));
        RUN_PASSED[0].fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Why this worker's chunk stopped.
    pub fn worker_stop_why(&self) -> &'static str {
        self.exec.as_ref().map_or("", |e| e.stop_why)
    }

    /// The image whose overwrite stopped this worker's chunk (`tune cp_classes`; else 0).
    pub fn worker_stop_image(&self) -> u64 {
        self.exec.as_ref().map_or(0, |e| e.stop_image)
    }

    /// After a label wait of the graphics queue: the CPU may have written
    /// data before releasing it, so shared batch-start copies are dropped
    /// (`gpu::precache`), unless the label holds what a GPU queue's CP wrote
    /// last (the queues synchronize this way ~250 times per frame).
    fn end_copy_scope_after_wait(&mut self, a: u64, wide: bool) {
        if !valid(a, if wide { 8 } else { 4 }) || (self.held.is_some() && self.past.is_none() && self.past_wait.is_none()) {
            // (A compute queue's view: the epoch now, whatever the label.)
            self.fe2_sync(None);
            return;
        }
        // Front end 2: passed on another queue's promise or a latched CP
        // write, no CPU write released the wait: the CPU writes the title
        // ordered before it came before the writer's synchronization, which
        // the promise's epoch (or the epoch now) covers; no epoch ends.
        if self.last_wait_gpu && super::fe2::on() {
            // (A value not seen here as the CPU's: the counter's history
            // starts again, `passed_again`.)
            self.passed.remove(&(a & !7));
            EPOCH_GPU_WAITS.fetch_add(1, Ordering::Relaxed);
            self.fe2_adopt_epoch(if self.last_wait_kind == b'P' { self.last_wait_epoch } else { super::precache::epoch() as u32 });
            return;
        }
        let quiet = super::fe2::on();
        // Front end 2: gone past, the wait released nothing yet; the
        // stretch checks as of the epoch at each check and is checked again
        // at its label, where its view is taken.
        if quiet && self.last_wait_kind == b'G' && self.past_wait.is_some() && super::tune::past_check() {
            QUIET_WAITS[1].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let now = unsafe { if wide { rd64(a) } else { rd32(a) as u64 } };
        let last = last_write(a);
        let by_gpu = last.as_ref().is_some_and(|(q, v, _)| q.starts_with("gpu-") && if wide { *v == now } else { *v as u32 == now as u32 });
        if by_gpu {
            self.passed.remove(&(a & !7));
            self.fe2_adopt(last.as_ref().map(|w| w.0.as_str()));
        } else if quiet && self.passed_again(a, now) {
            // The value this queue passed on last time at this counter
            // label: the CPU writes the title ordered before that write are
            // older than its view then (no wait can have been released by a
            // later write of the same value).
            QUIET_WAITS[0].fetch_add(1, Ordering::Relaxed);
        } else {
            super::precache::end_scope(1);
            self.fe2_sync(None);
            if super::exec::profiling_on() {
                let what = match last_write_at(a) {
                    None => "no CP write recorded",
                    Some((q, _, _, at)) if !q.starts_with("gpu-") => if at == a { "last written by a non-GPU queue" } else { "last written by a non-GPU queue (other half)" },
                    Some((_, _, _, at)) if !wide && at != a => if label_wrote(a, wide, now) { "a GPU queue's earlier value (slot's last write to the other half)" } else { "no GPU queue's value (slot's last write to the other half)" },
                    Some(_) => if label_wrote(a, wide, now) { "a GPU queue's earlier value" } else { "no GPU queue's value" },
                };
                let mut g = EPOCH_CLASSES.lock();
                let e = g.get_or_insert_with(HashMap::new).entry((self.name.clone(), self.last_wait_kind, what)).or_default();
                e.0 += 1;
                e.1.insert(a);
                drop(g);
                let mut g = EPOCH_REPEATS.lock();
                let r = g.get_or_insert_with(HashMap::new).entry((self.name.clone(), a)).or_insert((u64::MAX, 0, 0, self.last_wait_func));
                if r.0 == now {
                    r.1 += 1;
                } else {
                    r.2 += 1;
                    r.0 = now;
                }
                drop(g);
                let by = match last {
                    Some((q, v, _)) if (if wide { v == now } else { v as u32 == now as u32 }) => format!("written by {q}"),
                    Some((q, _, _)) => format!("{q} wrote another value"),
                    None => "no CP write recorded".into(),
                };
                *EPOCH_WAITS.lock().get_or_insert_with(HashMap::new).entry((self.name.clone(), a, by)).or_default() += 1;
            }
        }
    }

    /// The epoch the label at `a` that the last wait passed on orders before
    /// the work after it (front end 2), and what wrote
    /// it: a promise (its writer's view then), a latched CP write (the epoch
    /// now), a GPU queue's CP write in memory (that queue's view, the epoch
    /// now without one), else the CPU (later than any check made so far).
    fn label_needs(&self, a: u64, wide: bool) -> (u32, &'static str) {
        let now = super::precache::epoch() as u32;
        match self.last_wait_kind {
            b'P' => (self.last_wait_epoch, "checks older than its label's promise"),
            b'L' => (now, "checks older than its label's latched write"),
            _ if !valid(a, if wide { 8 } else { 4 }) => (now.saturating_add(1), "checks older than its label's CPU write"),
            _ => {
                let v = unsafe { if wide { rd64(a) } else { rd32(a) as u64 } };
                match last_write(a) {
                    Some((q, w, _)) if q.starts_with("gpu-") && (if wide { w == v } else { w as u32 == v as u32 }) => (super::fe2::view_of(&q).unwrap_or(now), "checks older than its label's GPU write"),
                    _ => (now.saturating_add(1), "checks older than its label's CPU write"),
                }
            }
        }
    }

    /// An epoch ends at the REWIND at `at`, whose mark is new: the marks ahead are read first.
    fn end_scope_at_rewind(&mut self, at: u64) {
        self.marks.look(at + 8, self.packet_end, |a| valid(a, 4).then(|| unsafe { rd32(a) }));
        super::precache::end_scope(2);
        self.fe2_sync(None);
    }

    /// After a word of memory was read that decides what runs (COND_EXEC, a branch): the title's CPU
    /// may have written data before it set the word. Where REWINDs pass without ending an epoch
    /// (`tune rewind_marks`, `rewinds::in_use`) one ends here; else the REWINDs around such a packet
    /// end enough of them. (GTA VI: one a frame.)
    fn end_scope_after_read(&mut self) {
        if super::tune::rewind_marks() && super::rewinds::in_use() {
            super::precache::end_scope(2);
            self.fe2_sync(None);
        }
    }

    /// A title submission starts (its command buffers follow): CPU writes
    /// come between submissions, so shared batch-start copies of the
    /// graphics queue are dropped (`gpu::precache`).
    pub fn new_submission(&mut self) {
        CUR_SUB.with(|c| c.set(self.sub_index));
        if self.held.is_none() || self.past.is_some() || self.past_wait.is_some() {
            super::precache::end_scope(0);
            self.fe2_sync(None);
        }
        // (Its buffers may lie where earlier ones did.)
        self.marks.clear();
    }

    /// Front end 2 (compute queues, `fe2::views_on`): this queue
    /// synchronized; its checks need pages current as of the epoch now, or
    /// as of the view `adopt`.
    fn fe2_sync(&self, adopt: Option<u32>) {
        if let Some(c) = self.fe2_view.as_ref() {
            if super::fe2::sync_view(c, adopt.unwrap_or_else(|| super::precache::epoch() as u32)) {
                super::fe2::note_raise(self.compute);
                if super::fe2census::on() {
                    super::fe2census::note_raise(&self.name);
                }
            }
        }
    }

    /// This command processor records part `chunk` of run `run` (`par::
    /// Run::id`; 0: none): uploads the run's parts share (`Exec::
    /// fe2_share`).
    pub fn fe2_set_run(&mut self, run: u64, chunk: usize) {
        if let Some(e) = self.exec.as_mut() {
            e.fe2_run = (run, chunk.min(super::fe2::RUN_CHUNKS as usize + 1) as u32);
        }
    }

    /// A parallel worker records a chunk of a run planned at view `v`
    /// (`par::Run::fe2_view`).
    pub fn fe2_set_view(&self, v: u32) {
        if let (Some(c), true) = (self.fe2_view.as_ref(), v != super::fe2::NO_VIEW) {
            let _ = super::fe2::sync_view(c, v);
        }
    }

    /// A wait passed on a value the CP of queue `writer` wrote: that
    /// queue's view (the epoch now for queues without one).
    fn fe2_adopt(&self, writer: Option<&str>) {
        if self.fe2_view.is_some() {
            self.fe2_sync(Some(writer.and_then(super::fe2::view_of).unwrap_or_else(|| super::precache::epoch() as u32)));
        }
    }

    /// A wait that passed at once on `now` at label `a` as released by the
    /// CPU: whether this queue passed on that same value last time there and
    /// the label is a counter (at least three values seen, each greater than
    /// the one before); notes the value either way (front end 2).
    fn passed_again(&mut self, a: u64, now: u64) -> bool {
        let at_once = self.last_wait_kind == b'I';
        if self.passed.len() > 4096 {
            self.passed.clear();
        }
        let e = self.passed.entry(a & !7).or_insert((now, 1, true));
        if e.0 == now {
            return at_once && e.2 && e.1 >= 3;
        }
        e.2 &= now > e.0;
        e.1 = e.1.saturating_add(1);
        e.0 = now;
        false
    }

    /// The view a label write recorded now is promised with (`promise`):
    /// this queue's, the epoch now without one.
    fn fe2_promise_view(&self) -> u32 {
        match self.fe2_view.as_ref().map(|c| c.load(Ordering::Acquire)) {
            Some(v) if v != super::fe2::NO_VIEW => v,
            _ => super::precache::epoch() as u32,
        }
    }

    /// This queue's checks need at least epoch `v` from here on (front
    /// end 2); one without a view yet takes the epoch now.
    fn fe2_adopt_epoch(&self, v: u32) {
        if let Some(c) = self.fe2_view.as_ref() {
            let v = if c.load(Ordering::Acquire) == super::fe2::NO_VIEW { super::precache::epoch() as u32 } else { v };
            self.fe2_sync(Some(v));
        }
    }

    /// What the batches this worker closed write (`DS_RUN_PROBE`).
    pub fn worker_writes(&self) -> super::ranges::Ranges {
        self.exec.as_ref().map(|e| e.closed_writes()).unwrap_or_default()
    }

    /// The pages the batches this worker closed copy into the mirror that `writes` writes.
    pub fn worker_uploads_in(&self, writes: &super::ranges::Ranges) -> Vec<u64> {
        self.exec.as_ref().filter(|_| !writes.is_empty()).map(|e| e.closed_uploads_in(writes)).unwrap_or_default()
    }

    /// Those batches no longer copy `pages` (`Exec::keep_without`).
    pub fn worker_keep_without(&mut self, pages: &[u64]) -> bool {
        self.exec.as_mut().is_some_and(|e| e.keep_without(pages))
    }

    /// Why the chunk this worker recorded cannot run after work that writes `writes`: its batches
    /// copy such pages into the mirror or read them from copies made at their start, or the CPU read
    /// them for it (`par::commit`). `uploads_fine`: those copies were looked at (`worker_keep_without`).
    pub fn worker_stale(&self, writes: &super::ranges::Ranges, uploads_fine: bool) -> Option<&'static str> {
        if self.exec.as_ref().is_some_and(|e| e.images_at != super::images::IMAGES_REPLACED.load(Ordering::Acquire)) {
            return Some("an image replaced since it was recorded");
        }
        let e = self.exec.as_ref().filter(|_| !writes.is_empty())?;
        if !uploads_fine && e.closed_uploads_over(writes) {
            Some("uploads over earlier writes")
        } else if e.chunk_staged_over(writes) {
            // (Whatever was found of the others: guest memory has the writes by now, these do not.)
            Some("CPU copies of earlier writes")
        } else if e.closed_copies_over(writes) {
            Some("copies of earlier writes")
        } else if e.chunk_slot_reads_over(writes) {
            Some("slot reads of earlier writes")
        } else if e.chunk_snaps_over(writes) {
            Some("small copies of earlier writes")
        } else if e.chunk_reads_over(writes) {
            if gfx_handshakes() && !self.compute {
                // (Indirect draws' arguments, by their size: `HS_ARG_PAGES`.)
                for &(a, _) in e.chunk_reads.iter().filter(|r| matches!(r.1, 16 | 20) && writes.overlaps(r.0, r.1)) {
                    hs_arg_learn(a);
                }
            }
            Some("CPU reads of earlier writes")
        } else {
            None
        }
    }

    /// Diagnosis (`gpu::parstale`): the chunk is dropped for `why` (`worker_stale`).
    pub fn worker_note_stale(&self, why: &str, writes: &[super::parstale::Write]) {
        if let Some(e) = self.exec.as_ref() {
            e.note_stale(why.starts_with("uploads"), writes);
        }
    }

    /// Diagnosis (`gpu::parstale`): what this command processor noted as written since asked last.
    pub fn take_stale_writes(&mut self) -> Vec<super::parstale::Write> {
        self.exec.as_mut().map(|e| std::mem::take(&mut e.stale_writes)).unwrap_or_default()
    }

    /// Submits the batches this worker closed (the main command processor,
    /// in program order); the last one's sequence.
    pub fn worker_submit(&mut self) -> Option<u64> {
        self.exec.as_mut().and_then(|e| e.submit_closed())
    }

    /// The pages the batches this worker closed upload (`Exec::closed_uploads`).
    pub fn worker_uploads(&self) -> Vec<(u64, u64)> {
        self.exec.as_ref().map(|e| e.closed_uploads()).unwrap_or_default()
    }

    /// Drops the batches this worker closed (a cancelled parallel run).
    pub fn worker_discard(&mut self) {
        if let Some(e) = self.exec.as_mut() {
            e.discard_closed();
        }
    }

    /// A held run's chunk begins on this worker (`Exec::held_chunk_begin`).
    pub fn held_chunk_begin(&mut self, writes: Arc<super::ranges::Ranges>, keys: Arc<HashMap<super::images::ImageKey, u8>>, fills: Arc<[(u64, u64)]>) {
        if let Some(e) = self.exec.as_mut() {
            e.held_chunk_begin(writes, keys, fills);
        }
    }

    /// The held chunk's end: its record (`Exec::held_chunk_end`).
    pub fn held_chunk_end(&mut self) -> super::exec::HeldChunk {
        self.exec.as_mut().map(|e| e.held_chunk_end()).unwrap_or_default()
    }

    /// Batches its executor closed and holds.
    pub fn closed_count(&self) -> usize {
        self.exec.as_ref().map_or(0, |e| e.closed_count())
    }

    /// Drops its executor's closed batches after the first `keep` (`Exec::discard_closed_tail`).
    pub fn discard_closed_tail(&mut self, keep: usize) {
        if let Some(e) = self.exec.as_mut() {
            e.discard_closed_tail(keep);
        }
    }

    /// Submits its executor's first `n` closed batches (`Exec::submit_closed_first`).
    pub fn submit_closed_first(&mut self, n: usize) -> Option<u64> {
        self.exec.as_mut().and_then(|e| e.submit_closed_first(n))
    }

    /// Whether `apply_state` changes anything for packets of `opcode` (its match's arms; the
    /// planner's walk calls it for these only).
    #[inline]
    fn acts_on_state(opcode: u32) -> bool {
        matches!(
            opcode,
            op::SET_CONTEXT_REG
                | op::SET_CONTEXT_REG_INDEX
                | op::SET_SH_REG
                | op::SET_SH_REG_INDEX
                | op::SET_UCONFIG_REG
                | op::SET_UCONFIG_REG_INDEX
                | op::LOAD_CONTEXT_REG_INDEX
                | op::LOAD_SH_REG_INDEX
                | op::LOAD_UCONFIG_REG
                | op::INDEX_TYPE
                | op::INDEX_BASE
                | op::INDEX_BUFFER_SIZE
                | op::NUM_INSTANCES
                | op::SET_BASE
                | op::DRAW_INDIRECT
                | op::DRAW_INDEX_INDIRECT
                | op::DRAW_INDEX_INDIRECT_MULTI
                | op::DRAW_INDIRECT_MULTI
        )
    }

    /// Applies a packet's state effects to `st` and its saved contexts as `packet` would: the
    /// state packets, and the user SGPRs an indirect draw sets. False: a context pop without a
    /// push, or an unknown context operation.
    fn apply_state(st: &mut ChunkState, contexts: &mut Vec<Vec<u32>>, node: &Node, p: &dyn Fn(u64) -> u32) -> bool {
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::StateChange);
        match node.op {
            Op::State(State::Load { bank, address: a, pairs }) => {
                if pairs == 0 || !valid(a, 8 * pairs as u64) {
                    return true;
                }
                for i in 0..pairs as u64 {
                    let (o, val) = unsafe { (rd32(a + 8 * i), rd32(a + 8 * i + 4)) };
                    st.write(bank, (o & 0xFFFF) as usize, val);
                }
            }
            Op::State(state) => return guest_gpu::state::apply(st, contexts, context_defaults(), &state, p),
            // The base vertex, start instance and draw index a draw hands to user SGPRs: a
            // multi-draw's of its last record, up to the first unreadable one, of its count (from
            // memory); with 8-bit indices none.
            Op::Draw(Draw::Indirect { indexed, offset, locations }) => {
                let a = st.control.draw_indirect_base + offset as u64;
                if valid(a, Draw::record_bytes(indexed)) && (!indexed || st.index_drawn()) {
                    st.draw_registers(indexed, a, locations, None);
                }
            }
            Op::Draw(Draw::IndirectMulti { indexed, offset, locations, draw_index, max_count, count_address, stride }) => {
                if indexed && !st.index_drawn() {
                    return true;
                }
                let mut count = max_count;
                if let Some(ca) = count_address {
                    count = if valid(ca, 4) { count.min(unsafe { rd32(ca) }) } else { 0 };
                }
                let rec = Draw::record_bytes(indexed);
                let stride = if stride != 0 { stride as u64 } else { rec };
                let first = st.control.draw_indirect_base + offset as u64;
                let readable = (0..count.min(1 << 16)).take_while(|&i| valid(first + i as u64 * stride, rec)).last();
                let Some(i) = readable else { return true };
                st.draw_registers(indexed, first + i as u64 * stride, locations, draw_index.register(i));
            }
            _ => {}
        }
        true
    }

    /// Census (`HS_CENSUS`): from `from`, the stretch a compute queue's run
    /// would be if WRITE_DATA, label waits and flushes left it open; counted
    /// once per stretch (`hs_until`).
    fn handshake_census(&mut self, f: &Fetched, from: u64, end: u64) {
        if self.hs_until.0 == end && from < self.hs_until.1 {
            return;
        }
        let mut c = from;
        let mut n = 0u64;
        while c < end && valid(c, 4) {
            let h = f.rd(c);
            let header = Header::new(h);
            let len = match header.framing() {
                Framing::Packet { payload } => payload,
                Framing::Filler => {
                    c += 4;
                    continue;
                }
                _ => break,
            };
            if header.predicated() {
                break;
            }
            let opc = header.opcode();
            let next = c + 4 * (len + 1);
            if next > end || !valid(c, 4 * (len + 1)) {
                break;
            }
            if is_command(opc) {
                n += 1;
            } else if opc == op::NOP {
                if !matches!(ir::decode(c, h, len, &|i: u64| f.rd(c + 4 * (1 + i))).op, Op::Nop | Op::Marker(_)) {
                    break;
                }
            } else if !(opc == op::SET_BASE || is_state(opc) || matches!(opc, op::EVENT_WRITE | op::ACQUIRE_MEM | op::WAIT_REG_MEM | op::WAIT_REG_MEM64) || (opc == op::WRITE_DATA && len <= 4)) {
                break;
            }
            c = next;
        }
        self.hs_until = (end, c);
        let par_min = (super::tune::par_min_compute() as usize).max(super::par::floor()) as u64;
        HS_CENSUS[0].fetch_add(1, Ordering::Relaxed);
        HS_CENSUS[1].fetch_add(n, Ordering::Relaxed);
        if n >= par_min {
            HS_CENSUS[2].fetch_add(n, Ordering::Relaxed);
        }
    }

    /// The planner's scan of the run at `from` (`par_plan`, `plan_ahead`): its commands up to
    /// the first packet a run cannot hold. Label waits' reads are prepared as it passes them
    /// (`run_pass`); runs' timestamps are only noted (`PlanScan::stamps`): the run may be cut
    /// shorter, or not be split at all.
    fn plan_scan(&mut self, f: &Fetched, from: u64, end: u64, max: usize) -> PlanScan {
        // The run's commands, its end and the indirect arguments read in it.
        let mut ends: Kept<u64> = Kept::new();
        let mut ats: Kept<u64> = Kept::new();
        let mut draws: Kept<u32> = Kept::new();
        // (Its programs, followed through the register writes: pixel, vertex, compute.)
        let mut progs: Kept<u64> = Kept::new();
        let (by_program, large_own) = (super::tune::cost_by_program(), super::tune::large_packet_costs());
        const PROGS: [u32; 3] = [0x008, 0x0C8, 0x20C];
        let mut prog = PROGS.map(|r| self.reg(Space::Sh, r));
        let mut args: Kept<(u64, u64)> = Kept::new();
        // (A count or a dispatch among them: the CPU reads those.)
        let mut cpu_args = false;
        let bundles = super::tune::bundle_draws() > 1;
        // (Some packet of the run is one of those.)
        let mut bundled = false;
        let (mut draw_base, mut disp_base) = (self.draw_indirect_base, self.dispatch_indirect_base);
        let mut c = from;
        let mut why = 0x130usize;
        let mut sync = false;
        // Whether the chunks' indirect dispatches read their arguments on
        // the GPU (`Exec::dispatch_gpu_indirect`; every queue's runs since
        // 2026-11-09, the compute queues' since 2026-10-19: the graphics
        // queue's planning waited ~1-3 ms twice a frame at the swamp for
        // the tessellation preparation's arguments, FINDINGS.md; captures
        // and interpreter checks read them here).
        let gpu_dispatch_args = super::tune::gpu_indirect() && !super::capture::capturing() && !super::verify::enabled() && !(super::exec::enabled() && super::emucheck::wanted(self));
        // The run's signature: its packet headers (opcode and size), the
        // same when the title records the same pass again.
        let mut sig = 0xcbf2_9ce4_8422_2325u64;
        // The label waits it holds (`run_pass`): packet, label, 64-bit; those
        // a write earlier in the run meets (`compute_pass`): packets; its
        // CP writes: label, value, bytes (labels) and packet, address, bytes.
        let mut passed: Vec<(u64, u64, bool)> = Vec::new();
        let mut stamps: Vec<u64> = Vec::new();
        let mut own_waits: Vec<u64> = Vec::new();
        let mut cwrites: Vec<(u64, u64, u8)> = Vec::new();
        let mut cp_writes: Vec<(u64, u64, u64)> = Vec::new();
        // (The labels it writes: `RUN_PASS_LABEL`.)
        let mut labels: Kept<u64> = Kept::new();
        // `gfx_handshakes` (not for work held past a wait or a run): the plain labels the run
        // writes with their last values and sizes, the events and acquires it holds, and
        // whether it holds a dispatch (whose work may write a later draw's arguments).
        let gfx_hs = !self.compute && self.main_gfx && self.held.is_none() && self.past.is_none() && self.past_wait.is_none() && gfx_handshakes();
        let mut label_values: Vec<(u64, u64, u8)> = Vec::new();
        let mut hs_events = 0u64;
        let mut dispatched = false;
        let run_end = loop {
            if c >= end || !valid(c, 4) {
                break c;
            }
            let h = f.rd(c);
            let header = Header::new(h);
            sig = (sig ^ h as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let n = match header.framing() {
                Framing::Packet { payload } => payload,
                Framing::Filler => {
                    c += 4;
                    continue;
                }
                _ => break c,
            };
            if header.predicated() {
                why = 0x133;
                break c;
            }
            let opc = header.opcode();
            let next = c + 4 * (n + 1);
            if next > end || !valid(c, 4 * (n + 1)) {
                break c;
            }
            // (Register writes, most of a run's packets, are state that no check below takes.)
            if matches!(opc, op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX | op::SET_SH_REG | op::SET_SH_REG_INDEX | op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX) {
                if by_program && matches!(opc, op::SET_SH_REG | op::SET_SH_REG_INDEX) {
                    for (v, r) in prog.iter_mut().zip(PROGS) {
                        if let Some(x) = sh_value(r, n, |i| f.rd(c + 4 * (1 + i))) {
                            *v = x;
                        }
                    }
                }
                c = next;
                continue;
            }
            let at = c;
            let p = |i: u64| f.rd(at + 4 * (1 + i));
            let node = ir::decode(at, h, n, &p);
            if is_command(opc) || self.run_multi(opc) {
                // (`gfx_handshakes`: arguments read before the work writing them was done,
                // some time before; the run ends before the draw, `HS_ARG_PAGES`.)
                if gfx_hs && dispatched && matches!(node.op, Op::Draw(Draw::Indirect { offset, .. } | Draw::IndirectMulti { offset, .. }) if hs_arg_known(draw_base + offset as u64)) {
                    HS_STATS[4].fetch_add(1, Ordering::Relaxed);
                    why = 0x134;
                    break c;
                }
                dispatched |= matches!(node.op, Op::Dispatch(_));
                ends.push(next);
                ats.push(at);
                progs.push(if matches!(node.op, Op::Dispatch(_)) { prog[2] as u64 } else { (prog[0] as u64 | (prog[1] as u64) << 32) & !LARGE });
                draws.push(match node.op {
                    // (One command where its records stay on the GPU, `draw_bundle`.)
                    Op::Draw(ref d @ Draw::IndirectMulti { max_count, count_address: None, .. }) if !(bundles && may_bundle(d)) => max_count.clamp(1, 1 << 16),
                    _ => 1,
                });
                if large_own && large_packet(draws[draws.len() - 1], super::tune::multi_share() as u32) {
                    let last = progs.len() - 1;
                    progs[last] |= LARGE;
                }
                match node.op {
                    Op::Draw(Draw::Indirect { indexed, offset, .. }) => args.push((draw_base + offset as u64, Draw::record_bytes(indexed))),
                    Op::Draw(ref d @ Draw::IndirectMulti { indexed, offset, max_count, count_address, stride, .. }) => {
                        let whole = bundles && may_bundle(d);
                        bundled |= whole;
                        cpu_args |= !whole;
                        // Its count (from memory) and its records at their
                        // largest count.
                        if let Some(ca) = count_address {
                            args.push((ca, 4));
                        }
                        let rec = Draw::record_bytes(indexed);
                        let stride = if stride != 0 { stride as u64 } else { rec };
                        let most = max_count.min(1 << 16) as u64;
                        if most > 0 {
                            args.push((draw_base + offset as u64, (most - 1) * stride + rec));
                        }
                    }
                    // Dispatch arguments the chunks let the GPU read
                    // (`Exec::dispatch_gpu_indirect`) need no wait here
                    // (one per run start cost queue 0x50's runs a GPU round
                    // trip of ~2.5 ms, twice per flip with parallel runs).
                    Op::Dispatch(Dispatch::Indirect { .. }) if gpu_dispatch_args => {}
                    Op::Dispatch(Dispatch::Indirect { arguments, .. }) => {
                        cpu_args = true;
                        args.push((arguments.resolve(disp_base), 12))
                    }
                    _ => {}
                }
                if ends.len() >= max {
                    why = 0x131;
                    break next;
                }
            } else if opc == op::NOP {
                if let Some(private) = private_op(&node, &p) {
                    why = 0x100 + (private as usize).min(0x2F);
                    break c;
                }
            } else if let Op::State(State::DispatchIndirectBase(base)) = node.op {
                disp_base = base;
            } else if let Op::State(State::DrawIndirectBase(base)) = node.op {
                draw_base = base;
            } else if par_event(opc, self.compute) {
                sync = true;
            } else if gfx_hs && gfx_run_event(opc, n, p(0)) {
                sync = true;
                hs_events += 1;
            } else if gfx_hs && matches!(node.op, Op::Wait(w) if own_label_wait(&w, &label_values)) {
                // (A wait for the value the run wrote there last: its chunk passes it on
                // its batch's own write, `chunk_pass`.)
                own_waits.push(at);
            } else if let Some(k) = self.run_pass(&node.op) {
                match node.op {
                    Op::Release(r) if k == RUN_PASS_TS => stamps.push(r.address),
                    Op::Release(r) => {
                        let a = r.address & !7;
                        if !labels.contains(&a) {
                            labels.push(a);
                        }
                        if let Some(l) = plain_label(&r).filter(|_| gfx_hs) {
                            label_values.retain(|x| x.0 & !7 != l.0 & !7);
                            label_values.push(l);
                        }
                    }
                    // (A wait for a label the run writes: after the run.)
                    Op::Wait(w) if labels.contains(&(w.at.address & !7)) => {
                        why = opc as usize;
                        break c;
                    }
                    Op::Wait(w) => passed.push((at, w.at.address, w.at.wide)),
                    _ => {}
                }
            } else if let Some(k) = self.compute_pass(&node.op, &cwrites) {
                match node.op {
                    Op::Memory(Memory::Write { fixed_address, address: a, data, .. }) => {
                        match (data.count, fixed_address) {
                            (1, _) => cwrites.push((a, p(data.word(0)) as u64, 4)),
                            (2, false) => cwrites.push((a, addr64(p(data.word(0)), p(data.word(1))), 8)),
                            _ => {}
                        }
                        cp_writes.push((at, a, if fixed_address { 4 } else { 4 * data.count as u64 }));
                    }
                    Op::Wait(w) if k == RUN_PASS_WAIT => passed.push((at, w.at.address, w.at.wide)),
                    _ => own_waits.push(at),
                }
            } else if !is_state(opc) {
                // EVENT_WRITE by event type (statistics: partial flushes
                // and cache events order only GPU work).
                why = if opc == op::EVENT_WRITE { 0x200 + (p(0) & 0x3F) as usize } else { opc as usize };
                break c;
            }
            c = next;
        };
        if gfx_hs {
            HS_STATS[0].fetch_add(own_waits.len() as u64, Ordering::Relaxed);
            HS_STATS[3].fetch_add(hs_events, Ordering::Relaxed);
        }
        PlanScan { ends, ats, draws, progs, args, cpu_args, bundled, passed, stamps, own_waits, cp_writes, sync, sig, why, run_end }
    }

    /// The costs of the run `sig` of `n` commands, planned now; one seen for the first time begins
    /// with its programs' (`tune cost_by_program`).
    fn run_cost<'a>(all: &'a mut HashMap<u64, RunCost>, known: &super::fx::Map<u64, f32>, sig: u64, n: usize, frame: u64, progs: &[u64], draws: Option<&[u32]>) -> &'a mut RunCost {
        let on = super::tune::cost_by_program();
        let rc = all.entry(sig).or_insert_with(|| {
            let costs = if on { costs_by_program(known, progs, draws) } else { vec![f32::NAN; n] };
            let with = costs.iter().filter(|c| c.is_finite()).count() as u64;
            BY_PROGRAM[0].fetch_add(1, Ordering::Relaxed);
            BY_PROGRAM[1].fetch_add(with, Ordering::Relaxed);
            BY_PROGRAM[2].fetch_add(n as u64 - with, Ordering::Relaxed);
            RunCost { costs, draws: Vec::new(), progs: Vec::new(), seen: frame }
        });
        rc.seen = frame;
        if on {
            // (Each time: the same headers may come with other programs.)
            rc.progs.clear();
            rc.progs.extend_from_slice(progs);
            if let Some(d) = draws.filter(|d| rc.draws != *d) {
                rc.draws = d.to_vec();
            }
        }
        rc
    }

    /// `tune multi_share`: where `m` workers' chunks of a run begin (command, draw), and what each
    /// was expected to cost, by what the split went by (`par::Laps`). None: not cut inside a packet.
    fn share_run(&mut self, draws: &[u32], progs: &[u64], m: usize, sig: u64) -> Option<(Vec<(usize, u32)>, (usize, Vec<f64>))> {
        let n = draws.len();
        // (`plan_chunks`' key and entry.)
        let sig = (sig ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let frame = super::FRAMES.load(Ordering::Relaxed);
        let rc = Self::run_cost(&mut self.run_costs, &self.prog_costs, sig, n, frame, progs, Some(draws));
        if rc.costs.len() != n {
            return None;
        }
        if rc.draws != draws {
            rc.draws = draws.to_vec();
        }
        let weights = share_weights(&rc.costs, draws);
        let measured = rc.costs.iter().any(|c| c.is_finite());
        let mut places = share_places(&weights, draws, super::par::main_weight(), m, super::tune::multi_share() as u32);
        // (Fewer commands than chunks: cut only inside one, the largest in halves at least.)
        if n <= m && places.iter().all(|p| p.1 == 0) {
            let (i, &d) = draws.iter().enumerate().max_by_key(|d| d.1)?;
            places = vec![(i, d / 2)];
        }
        let inside = places.iter().filter(|p| p.1 != 0);
        if inside.clone().next().is_none() {
            return None;
        }
        let mut packets: Vec<usize> = inside.clone().map(|p| p.0).collect();
        SHARED[2].fetch_add(packets.len() as u64, Ordering::Relaxed);
        packets.dedup();
        SHARED[1].fetch_add(packets.len() as u64, Ordering::Relaxed);
        SHARED[0].fetch_add(1, Ordering::Relaxed);
        let before = |&(i, k): &(usize, u32)| weights[..i].iter().sum::<f64>() + if k == 0 { 0.0 } else { weights[i] * k as f64 / draws[i] as f64 };
        let at: Vec<f64> = places.iter().map(before).chain([weights.iter().sum()]).collect();
        let est = at.windows(2).map(|w| w[1] - w[0]).collect();
        Some((places, (if measured { 0 } else { 1 }, est)))
    }

    /// A split run's chunks (`par_plan`, `plan_ahead`) and the walks of the command stream for
    /// their start states and the run's end state (`tune past_runs`; not for a held run).
    /// `timing`: `tune cp_classes`' counters.
    #[allow(clippy::too_many_arguments)]
    fn plan_chunks(&mut self, f: &Fetched, from: u64, ends: &[u64], ats: &[u64], draws: Option<&[u32]>, progs: &[u64], run_end: u64, n: usize, chunks: usize, chunk_min: usize, sig: u64, held_run: bool, timing: bool, whole: bool) -> PlanChunks {
        let shared = draws.filter(|d| !whole && shares(d, super::tune::multi_share() as u32)).and_then(|d| self.share_run(d, progs, chunks - 1, sig));
        // The main command processor's chunk first (`par::main_weight`
        // times a worker's), then equal ones for the workers' queue.
        // (Cut inside packets: `share_run` has the places.)
        let (mut main_n, m) = if shared.is_some() { (0, 1) } else { recording_split(n, chunks, chunk_min, super::par::main_weight(), whole) };
        let draws = draws.filter(|_| shared.is_none());
        // (`draws`, a multi-draw's records counted: the shares are of the draws.)
        if let Some(d) = draws.filter(|_| !whole) {
            let w = super::par::main_weight();
            main_n = commands_for_share(d, w / (w + m as f64), chunk_min, n - m * chunk_min);
        }
        let per = (n - main_n) / m;
        // At equal recording cost when the run was measured before, else at
        // equal command counts.
        let sig = (sig ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let frame = super::FRAMES.load(Ordering::Relaxed);
        let costed = {
            if self.run_costs.len() > 512 && (self.run_costs_pruned != frame || !super::tune::plan_fast()) {
                self.run_costs_pruned = frame;
                self.run_costs.retain(|_, r| r.seen + 120 >= frame);
            }
            let rc = Self::run_cost(&mut self.run_costs, &self.prog_costs, sig, n, frame, progs, draws);
            if rc.costs.len() == n {
                cost_firsts(&rc.costs, main_n, n, m, chunk_min)
            } else {
                None
            }
        };
        let by_draws = || draws.and_then(|d| cost_firsts(&d.iter().map(|&x| x as f32).collect::<Vec<_>>(), main_n, n, m, chunk_min));
        if costed.is_some() {
            PAR_COSTED.fetch_add(1, Ordering::Relaxed);
        }
        let by_cost = costed.is_some();
        let firsts: Vec<usize> = costed.or_else(by_draws).unwrap_or_else(|| (0..m).map(|i| main_n + i * per).collect());
        // What each chunk was expected to cost, by what the split went by (`par::Laps`).
        let est = {
            let costs = self.run_costs.get(&sig).filter(|_| by_cost).map(|r| &r.costs);
            let sum = |a: usize, b: usize| match (costs, draws) {
                (Some(c), _) => c[a..b].iter().map(|&x| x as f64).sum(),
                (None, Some(d)) => d[a..b].iter().map(|&x| x as f64).sum(),
                (None, None) => (b - a) as f64,
            };
            let each = (0..firsts.len()).map(|i| sum(firsts[i], firsts.get(i + 1).copied().unwrap_or(n))).collect();
            (if by_cost { 0 } else if draws.is_some() { 1 } else { 2 }, each)
        };
        let mut starts: Vec<super::par::Place> = firsts.iter().map(|&i| (if i == 0 { from } else { ends[i - 1] }, 0)).collect();
        let (mut firsts, mut est) = (firsts, est);
        if let Some((places, shares)) = shared {
            // (A part of the first command is the command processor's: its part is not empty.)
            main_n = places[0].0.max(1);
            starts = places.iter().map(|&(i, k)| if k != 0 { (ats[i], k) } else { (if i == 0 { from } else { ends[i - 1] }, 0) }).collect();
            firsts = places.iter().map(|p| p.0).collect();
            est = shares;
        }
        // The state at each chunk's start.
        let mut st = self.chunk_state();
        let mut states: Vec<Box<ChunkState>> = Vec::new();
        // (No run holds context operations: `is_state`.)
        let mut contexts = Vec::new();
        let mut c = from;
        // (`tune plan_check`: the same a register at a time.)
        let mut check = super::tune::plan_check().then(|| self.chunk_state());
        for &(s, _) in &starts {
            while c < s {
                let h = f.rd(c);
                let header = Header::new(h);
                let Framing::Packet { payload: n } = header.framing() else {
                    c += 4;
                    continue;
                };
                let at = c;
                let opc = header.opcode();
                let p = |i: u64| f.rd(at + 4 * (1 + i));
                match opc {
                    _ if st.set_in_one_copy(opc, n, f, at) => {}
                    _ if timing && matches!(opc, op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI) => {
                        let t = Instant::now();
                        Self::apply_state(&mut st, &mut contexts, &ir::decode(at, h, n, &p), &p);
                        PLAN_WALK[1].fetch_add(1, Ordering::Relaxed);
                        PLAN_WALK[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    // (Draws, dispatches, NOPs and events change no chunk state.)
                    _ if Self::acts_on_state(opc) => {
                        Self::apply_state(&mut st, &mut contexts, &ir::decode(at, h, n, &p), &p);
                    }
                    _ => {}
                }
                if timing {
                    PLAN_WALK[0].fetch_add(1, Ordering::Relaxed);
                }
                if let Some(st2) = check.as_mut() {
                    Self::apply_state(st2, &mut contexts, &ir::decode(at, h, n, &p), &p);
                }
                c += 4 * (n + 1);
            }
            if let Some(st2) = check.as_ref() {
                plan_check_states(&st, st2, s);
            }
            if timing {
                let tc = Instant::now();
                states.push(Box::new(st.clone()));
                PLAN_CLONE_NS.fetch_add(tc.elapsed().as_nanos() as u64, Ordering::Relaxed);
            } else {
                states.push(Box::new(st.clone()));
            }
        }
        // The state at the run's end (`tune past_runs`: the graphics command
        // processor goes on from there before collecting the chunks).
        let mut end_unknown: Vec<u32> = Vec::new();
        let end_state = (super::tune::past_runs() && self.main_gfx && !held_run).then(|| {
            let tc = timing.then(Instant::now);
            let mut st = st.clone();
            if let Some(tc) = tc {
                PLAN_CLONE_NS.fetch_add(tc.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let mut c = c;
            while c < run_end {
                let h = f.rd(c);
                let header = Header::new(h);
                let Framing::Packet { payload: n } = header.framing() else {
                    c += 4;
                    continue;
                };
                let at = c;
                let opc = header.opcode();
                let p = |i: u64| f.rd(at + 4 * (1 + i));
                // (As the walk to the chunks' starts.)
                if !st.set_in_one_copy(opc, n, f, at) && Self::acts_on_state(opc) {
                    let node = ir::decode(at, h, n, &p);
                    if let Op::Draw(draw) = node.op {
                        st.note_unknown(&draw, &mut end_unknown);
                    }
                    Self::apply_state(&mut st, &mut contexts, &node, &p);
                }
                if let Some(st2) = check.as_mut() {
                    Self::apply_state(st2, &mut contexts, &ir::decode(at, h, n, &p), &p);
                }
                c += 4 * (n + 1);
            }
            if let Some(st2) = check.as_ref() {
                plan_check_states(&st, st2, run_end);
            }
            st
        });
        PlanChunks { main_n, firsts, starts, states, end_state, end_unknown, sig, est }
    }

    /// The stop "next run" of a stretch recorded past a run: the next run planned now, before
    /// the run before it is collected (`past_settle` waits for its chunks), as `par_plan`
    /// would plan it then: its scan, its split and its chunks' start states, which read only
    /// the command stream and this command processor's state (exact: a check mode made each
    /// plan again after the collect, 41,473 runs at the heavy Castlewall view, the same chunk
    /// starts and states in all; FINDINGS.md 2026-11-18). What depends on the run before
    /// being collected (label waits' effects on the view, fast clears, homes, indirect
    /// arguments' reads, the batch before the run, the workers) stays in `par_plan`. Returns
    /// whether the run splits (the main graphics command processor's rule).
    fn plan_ahead(&mut self, f: &Fetched, from: u64, end: u64) -> bool {
        let t = Instant::now();
        self.pre_plan = None;
        let scan = self.plan_scan(f, from, end, PAR_MAX);
        let n = scan.ends.len();
        let par_min = super::par::graphics_min();
        let chunk_min = (par_min / 3).clamp(super::tune::par_chunk().min(PAR_CHUNK_MIN), PAR_CHUNK_MIN);
        let by_draws = super::tune::run_multi_start() >= 2;
        let Some((chunks, chunk_min)) = run_chunks(&scan.draws, by_draws, super::tune::multi_share() as u32, par_min, chunk_min, (super::par::workers() + 1) * super::par::split()) else {
            self.par_skip = (end, scan.run_end);
            self.par_skip_n = n;
            self.par_skip_from = from;
            return false;
        };
        let start = self.chunk_state();
        let whole = self.main_gfx && !self.compute && super::par::whole_run() && scan.pure_direct();
        let chunks = self.plan_chunks(f, from, &scan.ends, &scan.ats, by_draws.then_some(&scan.draws[..]), &scan.progs, scan.run_end, n, chunks, chunk_min, scan.sig, false, false, whole);
        self.pre_plan = Some(Box::new(PrePlan { from, end, buf: self.cur_buf, sub: self.sub_index, start, scan, chunks }));
        PLAN_AHEAD[0].fetch_add(1, Ordering::Relaxed);
        PLAN_AHEAD[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        true
    }

    /// The plan made ahead for the run at `from` (`plan_ahead`) if it is this run's: in the
    /// same command buffer and submission, not held, from the same state.
    fn take_pre_plan(&mut self, from: u64, end: u64, held_run: bool) -> Option<Box<PrePlan>> {
        let p = self.pre_plan.take()?;
        if p.from == from && p.end == end && p.buf == self.cur_buf && p.sub == self.sub_index && !held_run && chunk_states_equal(&p.start, &self.chunk_state(), &[]) {
            PLAN_AHEAD[1].fetch_add(1, Ordering::Relaxed);
            Some(p)
        } else {
            PLAN_AHEAD[2].fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// Splits the synchronization-free run that starts with the command at
    /// `from` into chunks when it is long enough: the first stays here, the
    /// others go to the workers' queue now (`gpu::par`).
    fn par_plan(&mut self, f: &Fetched, from: u64, end: u64) {
        if self.compute && super::tune::cp_classes() && self.name.strip_prefix("gpu-acb").and_then(|h| u64::from_str_radix(h.trim_start_matches("0x"), 16).ok()) == Some(super::tune::cp_classes_acb()) {
            self.handshake_census(f, from, end);
        }
        // (Profile: `tune cp_classes`, `PLAN_PHASES`.)
        let _cpu = super::cpu_profile::scope(super::cpu_profile::Part::Parallel);
        let _detail = super::timeline::detail("record: parallel planning");
        let mut lap = PlanLaps(super::tune::cp_classes().then(Instant::now));
        let k = if self.compute { compute_workers() } else { super::par::workers() };
        // Inside a stretch past a label wait (`held_runs_ok`): a held run (`par::Run::held`).
        let held_run = self.held.is_some();
        // A plan made ahead at the stop "next run" (`plan_ahead`), taken when it is this run's.
        let (mut scan, ahead) = match self.take_pre_plan(from, end, held_run) {
            Some(p) => {
                let p = *p;
                (p.scan, Some(p.chunks))
            }
            None => (self.plan_scan(f, from, end, PAR_MAX), None),
        };
        // `tune par_cut`: a run a chunk of which was dropped at its turn before ends before that
        // chunk's first command, as at the command limit (`PAR_MAX`): scanned again up to
        // there. (Noted under the whole run's signature, `par_collect`; a note lasts
        // `CUT_FRAMES` frames, then the run is tried whole once more.)
        let mut cut_sig = 0;
        if ahead.is_none() && self.main_gfx && !self.compute && !held_run && super::tune::par_cut() {
            cut_sig = scan.sig;
            let frame = super::FRAMES.load(Ordering::Relaxed);
            match self.run_cuts.get(&cut_sig).copied() {
                Some((_, noted)) if frame > noted + CUT_FRAMES => {
                    self.run_cuts.remove(&cut_sig);
                }
                Some((cut, _)) if cut > 0 && cut < scan.ends.len() => {
                    scan = self.plan_scan(f, from, end, cut);
                    super::par::CUTS[1].fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
        }
        let whole = self.main_gfx && !self.compute && !held_run && super::par::whole_run() && scan.pure_direct();
        let PlanScan { ends, ats, draws, progs, mut args, cpu_args, bundled, passed, stamps, own_waits, cp_writes, sync, sig, why, run_end } = scan;
        let n = ends.len();
        super::par::note_run(n, why, self.compute);
        let par_min = if self.compute { (super::tune::par_min_compute() as usize).max(super::par::floor()) } else { super::par::graphics_min() };
        let chunk_min = (par_min / 3).clamp(super::tune::par_chunk().min(PAR_CHUNK_MIN), PAR_CHUNK_MIN);
        let by_draws = super::tune::run_multi_start() >= 2 && !self.compute;
        let most = (k + 1) * super::par::split();
        // (A held run's parts within its stretch's share: `fe2::RUN_CHUNKS`.)
        let most = if held_run { most.min((super::fe2::RUN_CHUNKS as usize).saturating_sub(self.past_wait.as_deref().map_or(0, |w| w.part as usize) + 2)) } else { most };
        // (A held run is not cut inside a packet: its parts' counts are its stretch's.)
        let by_draws = by_draws && !(held_run && shares(&draws, super::tune::multi_share() as u32));
        let split = run_chunks(&draws, by_draws, super::tune::multi_share() as u32, par_min, chunk_min, most).filter(|_| !held_run || n >= super::tune::held_min());
        let Some((chunks, chunk_min)) = split else {
            // Not again before execution passes this run's end.
            self.par_skip = (end, run_end);
            self.par_skip_n = n;
            self.par_skip_from = from;
            if self.main_gfx && super::tune::cp_classes() {
                self.run_watch = Some((run_end, super::precache::epoch() as u32, Instant::now()));
                RUN_EPOCHS[0].fetch_add(1, Ordering::Relaxed);
            }
            lap.mark(0);
            PLAN_PHASES[1].fetch_add(1, Ordering::Relaxed);
            return;
        };
        // Held: not planned where planning would stop the stretch (it is recorded by this
        // command processor alone, as before, until its own stop): fast clears pending (a run
        // applies them at its start), indirect arguments its held work writes or that its
        // label's writer wrote before (`past_conflicts_hit`).
        if held_run {
            let a = self.past_wait.as_deref().map_or(0, |w| w.a);
            let skip = super::images::with(|im| !im.pending_clear_keys().is_empty())
                || (!args.is_empty() && (past_conflicts_hit(a, &args) || self.exec.as_ref().is_some_and(|e| e.held_writes_now().overlaps_any(&args))));
            if skip {
                self.par_skip = (end, run_end);
                self.par_skip_n = n;
                self.par_skip_from = from;
                HELD_RUNS[10].fetch_add(1, Ordering::Relaxed);
                return;
            }
            // Its own fast clears whose values are known are applied now, before the run (as
            // the pending ones are at a run's start, below: its workers would stop at their
            // images' first uses).
            if let Some(e) = self.exec.as_mut() {
                let n = e.resolve_own_held_clears();
                HELD_RUNS[12].fetch_add(n as u64, Ordering::Relaxed);
            }
        }
        lap.mark(2);
        // (A run's timestamps are written now, by its planner, in stream order: their values
        // stay monotonic; its chunks pass them.)
        for a in stamps {
            if let (Some(t), Some(e)) = (cpu_timestamp(a), self.exec.as_ref()) {
                e.title_stamp(a, t, true);
            }
        }
        // The label waits the run holds take their effect on this queue's
        // view now, as each would when reached (`end_copy_scope_after_wait`):
        // the run's commands before one are checked as of a view no older
        // than theirs, and those after it see what the CPU wrote before the
        // label. In the main command processor's own chunk it passes again.
        for &(pk, a, wide) in &passed {
            self.last_wait_kind = b'I';
            self.last_wait_gpu = false;
            self.end_copy_scope_after_wait(a, wide);
            // (Held: read now, checked when the stretch settles, as `held_wait` notes it.)
            if held_run {
                if let Some(e) = self.exec.as_mut() {
                    e.note_held_reads(&[(a, if wide { 8 } else { 4 })], 3);
                }
                if self.past_wait.is_some() {
                    let w = |i: u64| f.rd(pk + 4 * (1 + i));
                    let (reference, mask) = if wide { (addr64(w(3), w(4)), addr64(w(5), w(6))) } else { (w(3) as u64, w(4) as u64) };
                    self.held_polls.push((a, wide, w(0) & 7, mask, reference));
                }
            }
            RUN_PASSED[1].fetch_add(1, Ordering::Relaxed);
        }
        // (`gfx_handshakes`: the waits for labels the run writes, as `end_copy_scope_after_wait`
        // leaves one passed on the recording batch's own write: no epoch ends, the label's
        // history of values passed on starts again.)
        if !self.compute && !own_waits.is_empty() {
            for &pk in &own_waits {
                let a = addr64(f.rd(pk + 8), f.rd(pk + 12));
                self.passed.remove(&(a & !7));
            }
            self.fe2_adopt_epoch(0);
        }
        // Pending fast clears are applied now (a worker cannot apply one at
        // the image's first use in program order, so each stopped its chunk:
        // ~4 times per frame in the courtyard). The run's start is a
        // synchronization point; the clear lands before every use in it.
        let clears = super::images::with(|im| im.pending_clear_keys());
        if !clears.is_empty() {
            if let Some(e) = self.exec.as_mut() {
                e.resolve_fast_clears(&clears);
            }
        }
        // Indirect arguments are read when the chunks run: GPU work still
        // writing them completes first.
        if super::homes::any_watched() {
            if let Some(e) = self.exec.as_mut() {
                e.evict_watched_homes();
            }
        }
        if !args.is_empty() && !super::tune::plan_fast() {
            args.sort_unstable();
            let mut merged: Vec<(u64, u64)> = Vec::new();
            for &(a, n) in args.iter() {
                match merged.last_mut() {
                    Some(m) if a <= m.0 + m.1 + 4096 => m.1 = m.1.max(a + n - m.0),
                    _ => merged.push((a, n)),
                }
            }
            if cpu_args || !self.args_submitted(&merged, bundled) {
                self.sync_reads(&merged);
            }
        } else if !args.is_empty() {
            // The records come from a few arrays, interleaved (sorting
            // thousands per run was ~13% of the graphics CP's busy time at
            // a vista): each extends the open range it continues (one per
            // array), then the few ranges left are sorted and merged; the
            // same ranges as sorting them all (gaps of up to 4 KiB closed).
            let mut open: Vec<(u64, u64)> = Vec::new();
            for &(a, n) in args.iter() {
                let e = a + n;
                match open.iter_mut().rev().take(8).find(|r| a <= r.1 + 4096 && e + 4096 >= r.0) {
                    Some(r) => {
                        r.0 = r.0.min(a);
                        r.1 = r.1.max(e);
                    }
                    None => open.push((a, e)),
                }
            }
            open.sort_unstable();
            let mut merged: Vec<(u64, u64)> = Vec::new();
            for (a, e) in open {
                match merged.last_mut() {
                    Some(m) if a <= m.0 + m.1 + 4096 => m.1 = m.1.max(e - m.0),
                    _ => merged.push((a, e - a)),
                }
            }
            if cpu_args || !self.args_submitted(&merged, bundled) {
                self.sync_reads(&merged);
            }
        }
        lap.mark(3);
        // (Held: a fast clear or a read of its own held work stopped the stretch here; it
        // settles before the command, `run`.)
        if held_run && (self.exec.as_ref().is_some_and(|e| e.stopped) || self.held.as_ref().is_some_and(|h| h.stop.is_some())) {
            HELD_RUNS[11].fetch_add(1, Ordering::Relaxed);
            return;
        }
        // The chunks: planned ahead, else now.
        let pc = match ahead {
            Some(pc) => pc,
            None => self.plan_chunks(f, from, &ends, &ats, by_draws.then_some(&draws[..]), &progs, run_end, n, chunks, chunk_min, sig, held_run, lap.0.is_some(), whole),
        };
        let PlanChunks { main_n, firsts, starts, states, end_state, end_unknown, sig, est } = pc;
        lap.mark(4);
        let mut workers = Vec::new();
        for i in 0..k.min(starts.len()) {
            match self.par_pool.worker(i, &self.name, self.compute) {
                Some(w) => workers.push(w),
                None => break,
            }
        }
        if workers.is_empty() {
            return;
        }
        self.drop_ahead();
        if main_n == 0 {
            super::par::WHOLE_RUNS.fetch_add(1, Ordering::Relaxed);
            super::par::WHOLE_COMMANDS.fetch_add(n as u64, Ordering::Relaxed);
        }
        // What this queue's batch being recorded writes: the workers cannot
        // see it unsubmitted, so a batch with writes is submitted before
        // they start and they wait for it like for any submitted work (the
        // run handed over first measured level: 2026-10-17, 2026-11-03).
        // (Held: nothing is submitted before the stretch settles; the workers stop on reading
        // what its held work writes, `par::Run::held_writes`.)
        let main_writes = if held_run { Default::default() } else { self.exec.as_ref().map(|e| e.unsubmitted_writes()).unwrap_or_default() };
        if lap.0.is_some() && !main_writes.is_empty() {
            // (Profile: how much of them the forwarded copies cover.)
            let ranges: Vec<(u64, u64)> = main_writes.iter().collect();
            let left = super::forward::uncovered(&ranges);
            PLAN_MAIN_WRITES[0].fetch_add(1, Ordering::Relaxed);
            PLAN_MAIN_WRITES[1].fetch_add(left.as_ref().is_some_and(|v| v.is_empty()) as u64, Ordering::Relaxed);
            PLAN_MAIN_WRITES[2].fetch_add(ranges.len() as u64, Ordering::Relaxed);
            PLAN_MAIN_WRITES[3].fetch_add(left.map_or(ranges.len(), |v| v.len()) as u64, Ordering::Relaxed);
        }
        lap.mark(7);
        // (Workers may use the images it reloaded or cleared: they would wait for it.)
        if self.exec.as_ref().is_some_and(|e| e.fixes_recorded()) {
            self.submit_gpu("parallel run");
        }
        if !main_writes.is_empty() {
            // (A batch with no command that writes only labels and stamps goes
            // on as this command processor's own part of the run: a batch,
            // its submission and a batch start less; since 2026-11-07 night:
            // the vista x1.006, Doran x1.008, FINDINGS.md.)
            // A whole-run handoff has no local first chunk to own those effects. Publish
            // them before any worker can read them, including label/stamp-only batches.
            if main_n != 0 && self.main_gfx && !self.compute && self.exec.as_ref().is_some_and(|e| e.only_effect_writes()) {
                PRE_RUN_KEPT.fetch_add(1, Ordering::Relaxed);
            } else {
                self.submit_gpu("parallel run");
            }
        }
        lap.mark(8);
        let queue = states.into_iter().enumerate().map(|(i, st)| (st, starts[i], if i + 1 < starts.len() { starts[i + 1] } else { (run_end, 0) })).collect();
        let mut run = super::par::Run::new(queue);
        run.timed = true;
        run.laps = super::par::Laps::new(est);
        let mut approved: Vec<u64> = passed.iter().map(|w| w.0).chain(own_waits.iter().copied()).collect();
        approved.sort_unstable();
        run.passed_waits = std::sync::Arc::from(approved);
        run.cp_writes = std::sync::Arc::from(cp_writes);
        if held_run {
            if let (Some(e), Some(w)) = (self.exec.as_ref(), self.past_wait.as_deref_mut()) {
                // (The stretch's parts share front end 2's uploads from its first held run on,
                // `Exec::fe2_share`: what it uploaded so far is its part's.)
                if !w.sharing {
                    e.claim_held_uploads(w.share, w.part);
                    w.sharing = true;
                }
                run.held = true;
                run.id = w.share;
                run.part_base = w.part;
                run.held_writes = Arc::new(e.held_writes_now());
                run.held_keys = Arc::new(e.held_note_keys());
                run.held_fills = e.held_fill_blocks();
                w.runs += 1;
            }
            let (share, part) = self.past_wait.as_deref().map_or((0, 0), |w| (w.share, w.part));
            self.fe2_set_run(share, part as usize);
            HELD_RUNS[0].fetch_add(1, Ordering::Relaxed);
            HELD_RUNS[1].fetch_add(starts.len() as u64, Ordering::Relaxed);
            HELD_RUNS[8].fetch_add((n - main_n) as u64, Ordering::Relaxed);
        }
        if self.main_gfx && !self.compute && super::hscensus::on() && !held_run {
            run.hs_seg = super::hscensus::next_segment();
            if let Some(e) = self.exec.as_mut() {
                e.hs_seg = run.hs_seg;
            }
        }
        // (Its workers check as of this command processor's view now.)
        run.fe2_view = self.fe2_view.as_ref().map_or(super::fe2::NO_VIEW, |c| c.load(Ordering::Acquire));
        let run = Arc::new(run);
        // Its own part, queued before the workers' chunks: part 0 of the run
        // (not past a run or held: then it has none before them).
        if self.past.is_none() && self.held.is_none() {
            self.fe2_set_run(run.id, 0);
        }
        lap.mark(9);
        if self.main_gfx && !self.compute && !held_run && super::tune::submit_hold_run() != 0 {
            super::par::announce(&run);
        }
        for w in &workers {
            w.give(run.clone());
        }
        self.par_pool.wake();
        lap.mark(10);
        super::par::RUNS.fetch_add(1, Ordering::Relaxed);
        super::par::CHUNKS.fetch_add(starts.len() as u64, Ordering::Relaxed);
        if let Some(e) = self.exec.as_mut() {
            // (Diagnosis, `gpu::parstale`: what it wrote before this run is not the run's.)
            e.stale_writes.clear();
            if !held_run {
                e.par_writes = Some(run.writes.clone());
            }
        }
        let buf = self.cur_buf;
        self.par = Some(ParRun { starts, end: run_end, next: 0, run, waited_ns: 0, sync, sig, n, firsts, writes: Default::default(), end_state, end_unknown, buf, sub: self.sub_index, held: held_run, unheld: None, cut_sig, from });
        lap.mark(5);
        PLAN_PHASES[6].fetch_add(1, Ordering::Relaxed);
    }

    /// The main command processor reached the next chunk of the parallel
    /// run: its own work so far goes to the GPU, then the chunk's batches
    /// (its worker submits them once given the turn, or did when the chunk
    /// before ran to its end); execution continues with the chunk's end
    /// state from its end, or from the packet where the worker stopped.
    /// Returns where to continue.
    fn par_collect(&mut self) -> u64 {
        if self.par.as_ref().is_some_and(|p| p.held) {
            return self.held_collect();
        }
        // (Its own part of the run ends here.)
        self.fe2_set_run(0, 0);
        if self.past_ok() {
            return self.past_start();
        }
        let (run, i, to, last) = {
            let pr = self.par.as_mut().unwrap();
            let i = pr.next;
            pr.next += 1;
            if pr.sync {
                self.fence_pending = true;
            }
            (pr.run.clone(), i, if i + 1 < pr.starts.len() { pr.starts[i + 1] } else { (pr.end, 0) }, pr.next == pr.starts.len())
        };
        self.submit_gpu("par");
        if super::parstale::on() {
            let w = self.take_stale_writes();
            run.stale_writes.lock().extend(w);
        }
        run.grant(i);
        let (done, waited) = run.collect(i, &self.name, || "wait: parallel chunk".into());
        self.stop_rest = (0, 0);
        if let (Some(s), Some(pr), true) = (done.stopped, self.par.as_ref(), self.main_gfx && super::tune::cp_classes()) {
            note_stop_place((pr.sig, i, s.0.wrapping_sub(pr.from), done.why, done.image));
            self.stop_rest = (s.0, to.0);
        }
        // (Before the run ends below.)
        let cost_key = self.par.as_ref().filter(|p| p.sig != 0 && !done.costs.is_empty()).and_then(|p| Some((p.sig, p.n, *p.firsts.get(i)?, p.parts(i))));
        // `tune par_cut`: the chunk was dropped at its turn (`par::commit`): its run ends before
        // it from now on.
        if let Some(pr) = self.par.as_ref().filter(|p| p.cut_sig != 0 && done.stopped == p.starts.get(i).copied() && matches!(done.why, "uploads over earlier writes" | "copies of earlier writes" | "CPU reads of earlier writes")) {
            if let Some(&first) = pr.firsts.get(i).filter(|&&c| c > 0) {
                let frame = super::FRAMES.load(Ordering::Relaxed);
                if self.run_cuts.len() > 1024 {
                    self.run_cuts.retain(|_, c| c.1 + CUT_FRAMES >= frame);
                }
                let sig = pr.cut_sig;
                let e = self.run_cuts.entry(sig).or_insert((first, frame));
                if first <= e.0 {
                    *e = (first, frame);
                }
                super::par::CUTS[0].fetch_add(1, Ordering::Relaxed);
            }
        }
        match self.par.as_mut() {
            Some(pr) if last => {
                if self.main_gfx && super::runprobe::on() {
                    pr.writes.extend(&done.writes);
                    super::runprobe::run_end(pr.waited_ns + waited, std::mem::take(&mut pr.writes));
                }
                self.par = None;
            }
            Some(pr) => {
                pr.waited_ns += waited;
                if !done.writes.is_empty() {
                    pr.writes.extend(&done.writes);
                }
            }
            None => {}
        }
        if done.stopped.is_some() {
            super::par::note_stop(done.why);
        }
        if let Some((sig, n, first, parts)) = cost_key {
            self.note_chunk_costs(sig, n, first, &done.costs, parts);
        }
        // This queue's later work and CP effects follow the chunk's batches
        // (a label written after the run must wait for them).
        if let (Some(seq), Some(e)) = (done.last, self.exec.as_mut()) {
            e.depend_on(seq, false);
        }
        self.upload_dropped(&done.up);
        self.set_chunk_state(&done.state);
        match done.stopped {
            Some(s) => {
                super::par::STOPS.fetch_add(1, Ordering::Relaxed);
                self.go_on_at(s)
            }
            None => self.go_on_at(to),
        }
    }

    /// The command processor reached the next chunk of a held run (`par::Run::held`): its own
    /// batch so far is closed (a segment of the stretch's commit, `held_commit`), the chunk's
    /// record awaited (its worker posts it once recorded) and merged into its held executor
    /// (`Exec::merge_held_chunk`); then it goes on as `par_collect` does, as the stretch's next
    /// part (`Exec::fe2_share`). A failed chunk (its batches dropped) is recorded here from its
    /// start, the rest of the run cancelled. Returns where to continue.
    fn held_collect(&mut self) -> u64 {
        let (run, i, from, to, last, unheld) = {
            let pr = self.par.as_mut().unwrap();
            let i = pr.next;
            pr.next += 1;
            (pr.run.clone(), i, pr.starts[i], if i + 1 < pr.starts.len() { pr.starts[i + 1] } else { (pr.end, 0) }, pr.next == pr.starts.len(), pr.unheld.is_some())
        };
        // Its own work before the chunk: closed, a segment of the stretch's commit (or, the
        // stretch settled, to the GPU).
        let marker = if unheld {
            self.submit_gpu("par");
            0
        } else {
            self.exec.as_mut().map_or(0, |e| e.close_held())
        };
        let tw = super::timeline::wait_start();
        let (done, waited) = run.collect_held(i);
        tw.end(&self.name, || "wait: held chunk".into());
        HELD_RUNS[4].fetch_add(waited, Ordering::Relaxed);
        let cost_key = self.par.as_ref().filter(|p| p.sig != 0 && !done.costs.is_empty()).and_then(|p| Some((p.sig, p.n, *p.firsts.get(i)?, p.parts(i))));
        let mut taken: Option<Box<Unheld>> = None;
        if last {
            taken = self.par.take().and_then(|p| p.unheld);
        } else if let Some(pr) = self.par.as_mut() {
            pr.waited_ns += waited;
        }
        if let Some((sig, n, first, parts)) = cost_key {
            self.note_chunk_costs(sig, n, first, &done.costs, parts);
        }
        if done.stopped.is_some() {
            super::par::note_stop(done.why);
            super::par::STOPS.fetch_add(1, Ordering::Relaxed);
            HELD_RUNS[2].fetch_add(1, Ordering::Relaxed);
        }
        if unheld {
            return self.unheld_collect(&run, i, from, to, done, taken);
        }
        // An earlier chunk of the run filled metadata this one names: recorded again here from its
        // start (the registers are the chunk before's end), the rest of the run cancelled. So is one
        // that may name an image replaced since it began (`images::IMAGES_REPLACED`).
        let replaced = done.held.as_deref().is_some_and(|h| h.images_at != super::images::IMAGES_REPLACED.load(Ordering::Acquire));
        if replaced || done.held.as_deref().is_some_and(|h| self.exec.as_ref().is_some_and(|e| e.chunk_missed_fill(h, &run.held_fills))) {
            note_why(&HELD_DROPS, if replaced { "an image replaced since it was recorded" } else { "metadata an earlier chunk filled" });
            if let Some(w) = self.past_wait.as_deref_mut() {
                w.segs.push(HeldSeg::Cp(marker));
            }
            if self.par.is_some() {
                self.par_cancel();
            } else {
                self.held_cancelled();
            }
            return self.go_on_at(from);
        }
        let failed = done.held.is_none();
        if let Some(w) = self.past_wait.as_deref_mut() {
            w.segs.push(HeldSeg::Cp(marker));
            if let Some(h) = done.held.as_deref().filter(|h| h.batches > 0) {
                w.segs.push(HeldSeg::Chunk(done.worker, h.batches));
                if w.counts.len() <= done.worker {
                    w.counts.resize(done.worker + 1, 0);
                }
                w.counts[done.worker] += h.batches;
            }
            w.part = run.part_base + i as u32 + 1;
        }
        if let (Some(h), Some(e)) = (done.held.as_deref(), self.exec.as_mut()) {
            e.merge_held_chunk(h);
        }
        if failed {
            // (Later chunks may have left pages to its claims: they go too, `held_cancelled`
            // takes a new share.)
            if self.par.is_some() {
                self.par_cancel();
            } else {
                self.held_cancelled();
            }
        }
        let (share, part) = self.past_wait.as_deref().map_or((0, 0), |w| (w.share, w.part));
        self.fe2_set_run(share, part as usize);
        self.set_chunk_state(&done.state);
        match done.stopped {
            Some(s) => self.go_on_at(s),
            None => self.go_on_at(to),
        }
    }

    /// A chunk of a held run whose stretch settled (`Unheld`), checked as the stretch was: its
    /// CPU reads against what other queues wrote during the stretch, its images' pending clears
    /// and reloads, its placed ranges at the label's epoch (pages written since its checks
    /// uploaded first, `tune past_repair`). Then its batches go to the GPU (its image notes to
    /// the image cache); else they are dropped, the rest of the run cancelled (later chunks may
    /// have left pages to its uploads), and the chunk is recorded here from its start (`from`).
    /// `taken`: the run's state when this was its last chunk. Returns where to continue.
    fn unheld_collect(&mut self, run: &super::par::Run, i: usize, from: super::par::Place, to: super::par::Place, done: super::par::Done, taken: Option<Box<Unheld>>) -> u64 {
        HELD_RUNS[13].fetch_add(1, Ordering::Relaxed);
        let mut verdict: Result<Vec<(u64, u64)>, &'static str> = Err("failed");
        if let Some(h) = done.held.as_deref() {
            let u: Option<&Unheld> = match taken.as_deref() {
                Some(u) => Some(u),
                None => self.par.as_ref().and_then(|p| p.unheld.as_deref()),
            };
            if let (Some(u), Some(e)) = (u, self.exec.as_mut()) {
                verdict = if h.images_at != super::images::IMAGES_REPLACED.load(Ordering::Acquire) {
                    Err("an image replaced since it was recorded")
                } else if h.reads.iter().any(|&(a, n)| u.writes.overlaps(a, n)) {
                    Err("read what other queues wrote")
                } else if super::exec::metas_filled(&h.metas, &u.writes) {
                    Err("metadata other queues wrote, of no image known")
                } else if !h.keys.is_empty() && super::images::any_pending() && {
                    let keys: Vec<super::images::ImageKey> = h.keys.iter().copied().collect();
                    super::images::with(|im| im.clears_pending(&keys) || im.overwrites_pending(&keys))
                } {
                    Err("images with pending clears or reloads")
                } else if let Some(need) = u.need.filter(|&n| h.want_min < n) {
                    e.chunk_stale_for(&h.ranges, &h.up, &u.up, need).ok_or("a check failed")
                } else {
                    Ok(Vec::new())
                };
            }
        }
        // Pages written since its checks: uploaded first (`tune past_repair`).
        if let Ok(stale) = &verdict {
            if !stale.is_empty() && !(super::tune::past_repair() && self.exec.as_mut().is_some_and(|e| e.repair_now(stale))) {
                verdict = Err("checks older than its label");
            }
        }
        match (verdict, done.held.as_deref()) {
            (Ok(_), Some(h)) => {
                if !h.clears.is_empty() || !h.over.is_empty() {
                    super::images::with(|im| im.apply_held(&h.clears, &h.over));
                }
                if !h.fills.is_empty() {
                    super::images::with(|im| im.apply_held_fills(&h.fills, &h.keys));
                }
                let seq = if h.batches > 0 { self.par_pool.get(done.worker).and_then(|w| w.with_cp(|c| c.submit_closed_first(h.batches))) } else { None };
                if let (Some(s), Some(e)) = (seq, self.exec.as_mut()) {
                    e.depend_on(s, false);
                }
                let part = run.part_base + i as u32 + 1;
                self.fe2_set_run(if self.par.is_some() { run.id } else { 0 }, part as usize);
                self.set_chunk_state(&done.state);
                match done.stopped {
                    Some(s) => self.go_on_at(s),
                    None => self.go_on_at(to),
                }
            }
            (r, _) => {
                HELD_RUNS[14].fetch_add(1, Ordering::Relaxed);
                note_why(&HELD_DROPS, match r {
                    Err(w) => w,
                    Ok(_) => "failed",
                });
                // (Its batches: the first ones its worker's executor holds; the rest of the run's
                // follow them.)
                if self.par.is_some() {
                    self.par_cancel();
                } else {
                    self.held_truncate(&[]);
                }
                self.fe2_set_run(0, 0);
                self.go_on_at(from)
            }
        }
    }

    /// Whether a parallel run may be planned while recording past a label wait (`tune
    /// held_runs`): its chunks are recorded held (`par::Run::held`).
    fn held_runs_ok(&self) -> bool {
        super::tune::held_runs()
            && self.past.is_none()
            && self.past_wait.as_deref().is_some_and(|w| w.share != 0 && (w.part as usize) + 4 < super::fe2::RUN_CHUNKS as usize)
            && self.held.as_ref().is_some_and(|h| h.stop.is_none())
            && !self.exec.as_ref().is_some_and(|e| e.stopped)
    }

    /// A held run was cancelled (its workers left it): its chunks posted but not collected
    /// drop their batches (after the collected ones in each worker's executor), and the stretch
    /// takes a new share from here (their claims stay under the old one).
    fn held_cancelled(&mut self) {
        HELD_RUNS[5].fetch_add(1, Ordering::Relaxed);
        let counts = self.past_wait.as_deref().map(|w| w.counts.clone()).unwrap_or_default();
        self.held_truncate(&counts);
        if let Some(w) = self.past_wait.as_deref_mut() {
            w.share = super::par::new_run_id();
            w.part = 0;
        }
        let share = self.past_wait.as_deref().map_or(0, |w| w.share);
        // (What the stretch uploaded so far is the new share's first part.)
        if let Some(e) = self.exec.as_ref() {
            e.claim_held_uploads(share, 0);
        }
        self.fe2_set_run(share, 0);
    }

    /// Drops the closed batches of each worker's executor after the first `counts[i]` (none
    /// kept past `counts`' end).
    fn held_truncate(&self, counts: &[usize]) {
        for i in 0..self.par_pool.count() {
            let keep = counts.get(i).copied().unwrap_or(0);
            if let Some(w) = self.par_pool.get(i) {
                w.with_cp(|c| {
                    if c.closed_count() > keep {
                        c.discard_closed_tail(keep);
                    }
                });
            }
        }
    }

    /// The stretch's held work goes to the GPU in program order (`Exec::past_commit` with held
    /// runs): the command processor's closed batches up to each marker, each collected chunk's
    /// batches from its worker's executor (this queue's later work follows them), then the
    /// rest of its own.
    fn held_commit(&mut self, segs: &[HeldSeg], counts: &[usize]) {
        let Some(e) = self.exec.as_mut() else { return };
        e.past_commit_begin();
        e.submit_repair_first();
        let mut own = 0usize;
        for s in segs {
            match *s {
                HeldSeg::Cp(marker) => {
                    if marker > own {
                        if let Some(e) = self.exec.as_mut() {
                            e.submit_closed_first(marker - own);
                        }
                        own = marker;
                    }
                }
                HeldSeg::Chunk(wi, k) => {
                    let seq = self.par_pool.get(wi).and_then(|w| w.with_cp(|c| c.submit_closed_first(k)));
                    HELD_RUNS[3].fetch_add(k as u64, Ordering::Relaxed);
                    if let (Some(s), Some(e)) = (seq, self.exec.as_mut()) {
                        e.depend_on(s, false);
                    }
                }
            }
        }
        if let Some(e) = self.exec.as_mut() {
            e.submit_closed();
        }
        // (Nothing should be left in the workers' executors: a cancelled run's batches were
        // dropped at its cancel. A held run being collected keeps its chunks' there.)
        for (i, &c) in counts.iter().enumerate().filter(|_| self.par.is_none()) {
            if c > 0 {
                if let Some(w) = self.par_pool.get(i) {
                    w.with_cp(|cp| {
                        let left = cp.closed_count();
                        if left > 0 {
                            HELD_RUNS[9].fetch_add(left as u64, Ordering::Relaxed);
                            cp.discard_closed_tail(0);
                        }
                    });
                }
            }
        }
    }

    /// Whether a wait on `a` that does not pass at once is gone past: the
    /// graphics command processor at command-buffer depth 1 with nothing
    /// held, the label last written by queue 0x50 (since 2026-10-27; any
    /// compute queue's, or none, were the switch `past_waits` removed on
    /// 2026-11-01).
    fn past_wait_ok(&self, a: u64) -> bool {
        self.main_gfx
           
            && !self.settling
            && self.held.is_none()
            && self.past.is_none()
            && self.past_wait.is_none()
            && self.par.is_none()
            && self.depth == 1
            && self.exec.is_some()
            && !super::capture::capturing()
            && last_write(a).is_some_and(|(q, _, _)| q == "gpu-acb0x50")
            && past_backoff_pass(a)
    }

    /// Why a wait on a label queue 0x50 wrote last is not gone past (`past_wait_ok`'s first
    /// condition that fails; None: not the graphics CP's, or not 0x50's label).
    fn past_wait_not(&self, a: u64) -> Option<&'static str> {
        if !self.main_gfx || !last_write(a).is_some_and(|(q, _, _)| q == "gpu-acb0x50") {
            return None;
        }
        Some(if self.settling {
            "settling a stretch"
        } else if self.past.is_some() {
            "recording past a run"
        } else if self.past_wait.is_some() {
            "in a stretch already"
        } else if self.held.is_some() {
            "held otherwise"
        } else if self.par.is_some() {
            "in a parallel run"
        } else if self.depth != 1 {
            "nested command buffer"
        } else if self.exec.is_none() || super::capture::capturing() {
            "no executor or capturing"
        } else {
            "backoff after drops"
        })
    }

    /// Goes past a label wait (`past_wait_ok`): this command processor's
    /// work so far to the GPU, its state noted, then on from the packet after
    /// the wait with its executor held (`Exec::past_begin`) until the label
    /// is promised or a stop (`past_wait_settle`).
    fn past_wait_start(&mut self, control: u32, a: u64, wide: bool, reference: u64, mask: u64, at: u64) -> Flow {
        self.submit_gpu("wait");
        self.held_polls.clear();
        self.past_wait = Some(Box::new(PastWait {
            control,
            a,
            wide,
            reference,
            mask,
            at,
            buf: self.cur_buf,
            sub: self.sub_index,
            region: self.region,
            state: self.chunk_state(),
            stack: self.ctx_stack.clone(),
            markers: self.markers.clone(),
            pred: self.pred.clone(),
            fence_pending: self.fence_pending,
            began: Instant::now(),
            ticks: 0,
            share: if super::tune::held_runs() && held_backoff_pass(a) { super::par::new_run_id() } else { 0 },
            part: 0,
            segs: Vec::new(),
            counts: Vec::new(),
            runs: 0,
            sharing: false,
        }));
        self.held = Some(Box::new(HeldCp { stop: None, commands: 0 }));
        label_event(&self.name, b'G', a, 0, reference, at);
        super::exec::journal_begin();
        if let Some(e) = self.exec.as_mut() {
            e.past_begin_growing();
        }
        PAST_WAITS[0].fetch_add(1, Ordering::Relaxed);
        Flow::Next
    }

    /// Whether the label gone past passes now (in memory or promised).
    fn past_wait_passes(&self) -> bool {
        let Some(w) = self.past_wait.as_deref() else { return false };
        let func = w.control & 7;
        let v = if w.wide { unsafe { rd64(w.a) } } else { (unsafe { rd32(w.a) }) as u64 };
        compare(func, v & w.mask, w.reference & w.mask) || promised(w.a, w.wide, func, w.mask, w.reference).is_some()
    }

    /// Recording past a label wait stopped, or the label was promised: the
    /// label passes (waited for here after a stop), then what was recorded
    /// past the wait is checked: no CPU read of what the batches submitted
    /// and the CP writes recorded meanwhile write (`exec::journal_end`), no
    /// image used with a fast clear or reload pending. Then it goes to the
    /// GPU after the label's writer (`Exec::past_commit`) and execution goes
    /// on at the stop; else it is dropped (`Exec::past_drop`) and execution
    /// goes back to the wait, which passes now. Returns where.
    fn past_wait_settle(&mut self) -> Option<u64> {
        // (As in `past_settle`.)
        let first = std::mem::replace(&mut self.multi_first, (0, 0));
        // (A run held planning passed over, `tune held_runs`, may be planned once the stretch
        // settled: its label passed, its clears applied at its start.)
        if super::tune::held_runs() {
            self.par_skip = (0, 0);
        }
        let mut w = self.past_wait.take().unwrap();
        let held = self.held.take();
        let (why, at) = held.as_ref().and_then(|h| h.stop).unwrap_or(("stopped", w.at));
        let commands = held.as_ref().map_or(0, |h| h.commands);
        let promised_first = why == "promised";
        let t = Instant::now();
        self.settling = true;
        let flow = self.wait(w.control, w.a, w.wide, w.reference, w.mask, w.at);
        self.settling = false;
        let waited = t.elapsed();
        // The batch that promised the label, when it is not complete yet: the stretch's first
        // submission waits for it (`exec::commit_after`).
        let writer = promised(w.a, w.wide, w.control & 7, w.mask, w.reference).map_or(0, |p| p.0);
        // Front end 2: the stretch was checked before its label's writer
        // synchronized for the last time ahead of the label, and the CPU may
        // have written pages it bound in between (the title's per-frame
        // blocks, written after the graphics queue's submission and before
        // the compute queue's whose label it waits on): then it is checked
        // again as of the epoch its label needs (`tune past_check`), and
        // recorded again when a page was written since (`DS_FE2_STRETCH_AUDIT=1`:
        // counted, kept).
        let needs = (super::fe2::on() && (super::tune::past_check() || super::fe2::stretch_audit())).then(|| self.label_needs(w.a, w.wide));
        let audit = super::fe2::stretch_audit();
        let writes = super::exec::journal_end();
        PAST_WAITS[3].fetch_add(commands, Ordering::Relaxed);
        PAST_WAITS[4].fetch_add(w.began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if promised_first {
            PAST_WAITS[5].fetch_add(1, Ordering::Relaxed);
        } else {
            PAST_WAITS[6].fetch_add(1, Ordering::Relaxed);
            PAST_WAITS[7].fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
            note_why(&PAST_WAIT_STOPS, why);
            if PAST_WAITS[6].load(Ordering::Relaxed) <= 40 && valid(at, 4) {
                let op = (unsafe { rd32(at) } >> 8) & 0xFF;
                // The packets from the wait to the stop (same buffer only).
                let mut seq = Vec::new();
                if w.sub == self.sub_index && w.buf == self.cur_buf && w.region == self.region && w.at < at && at - w.at < 4096 {
                    let mut c = w.at;
                    while c < at && seq.len() < 24 && valid(c, 4) {
                        let h = unsafe { rd32(c) };
                        let header = Header::new(h);
                        let n = match header.framing() {
                            Framing::Packet { payload } => payload,
                            Framing::Filler => {
                                c += 4;
                                continue;
                            }
                            _ => break,
                        };
                        let o = header.opcode();
                        seq.push(if o == op::WRITE_DATA && valid(c + 8, 8) { format!("WRITE_DATA->{:#x}", addr64(unsafe { rd32(c + 8) }, unsafe { rd32(c + 12) })) } else { op_name(o) });
                        c += 4 * (n + 1);
                    }
                }
                let writer = last_write(w.a).map(|x| x.0).unwrap_or_else(|| "cpu".into());
                crate::info!("gpu[{}]: past the wait at {:#x} on {:#x} (written by {writer}): stopped ({why}) at {at:#x} (opcode {op:#x}) after {commands} commands and {} us, {} submission(s) on; waited {} us for the label; packets: {}", self.name, w.at, w.a, w.began.elapsed().as_micros(), self.sub_index - w.sub, waited.as_micros(), seq.join(" "));
            }
        }
        // Label waits the stretch passed on memory (`held_polls`): a write of such a label by a
        // batch submitted while the stretch ran (the value read after it landed) is no conflict
        // while the wait passes on memory now and nothing unfinished writes the label: the
        // console's command processor, reaching the wait here, passes it the same.
        let polls = std::mem::take(&mut self.held_polls);
        let e = self.exec.as_mut().unwrap();
        let conflict = writes.overlaps_any(e.held_reads()) && {
            let mut kept = 0u64;
            let mut real = false;
            for r in e.held_reads().iter().filter(|r| writes.overlaps(r.0, r.1)) {
                let good = polls.iter().any(|&(a, wide, func, mask, reference)| {
                    a == r.0 && r.1 == if wide { 8 } else { 4 } && valid(a, 8) && {
                        let v = if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
                        compare(func, v & mask, reference & mask) && !super::exec::unfinished_write(a & !3, r.1)
                    }
                });
                if good {
                    kept += 1;
                } else {
                    real = true;
                    break;
                }
            }
            if !real {
                PAST_POLLS[0].fetch_add(kept, Ordering::Relaxed);
                PAST_POLLS[1].fetch_add(1, Ordering::Relaxed);
            }
            real
        };
        let dropped = if matches!(flow, Flow::Stop) {
            Some("shutdown")
        } else if conflict {
            Some("read what other queues wrote")
        } else if e.held_uploads_over(&writes) {
            Some("uploads over what other queues wrote")
        } else if super::exec::metas_filled(e.held_metas(), &writes) {
            Some("metadata other queues wrote, of no image known")
        } else if !e.held_keys().is_empty() && super::images::any_pending() && {
            let keys: Vec<super::images::ImageKey> = e.held_keys().iter().copied().collect();
            super::images::with(|im| im.clears_pending(&keys) || im.overwrites_pending(&keys))
        } {
            Some("images with pending clears or reloads")
        } else if let Some((_, why)) = needs.filter(|&(n, _)| e.past_checks_want() < n && !e.past_current_for(n) && !audit && !(super::tune::past_repair() && e.past_repair())) {
            Some(why)
        } else if super::tune::past_drop() {
            Some("dropped (past_drop)")
        } else {
            None
        };
        label_event(&self.name, if dropped.is_some() { b'D' } else { b'C' }, w.a, commands, w.reference, at);
        if let Some(d) = dropped {
            note_why(&PAST_WAIT_DROPS, d);
            if d == "read what other queues wrote" {
                // The next stretch on this label stops before these reads.
                let hits: Vec<(u64, u64)> = e.held_reads().iter().copied().filter(|r| writes.overlaps(r.0, r.1)).take(PAST_CONFLICTS_MAX).collect();
                past_conflicts_note(w.a, &hits);
            }
            if d == "read what other queues wrote" && super::exec::trace_past_drops() {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < super::exec::trace_past_drops_max() {
                    let hits: Vec<String> = e
                        .held_reads()
                        .iter()
                        .enumerate()
                        .filter(|(_, r)| writes.overlaps(r.0, r.1))
                        .take(3)
                        .map(|(i, r)| format!("{} {:#x}+{:#x} written by {}", e.held_read_kind(i), r.0, r.1, super::exec::journal_writers(r.0, r.1).join(", ")))
                        .collect();
                    crate::info!("gpu[{}]: stretch past the wait at {:#x} on {:#x} dropped after {commands} commands ({} of its {} CPU reads written meanwhile): {}", self.name, w.at, w.a, e.held_reads().iter().filter(|r| writes.overlaps(r.0, r.1)).count(), e.held_reads().len(), hits.join("; "));
                }
            }
            e.past_drop();
            PAST_WAITS[2].fetch_add(1, Ordering::Relaxed);
            // (A held run being collected is cancelled: its chunks lie after the wait. Held
            // runs' chunks: their batches in the workers' executors.)
            if self.par.as_ref().is_some_and(|p| p.held) {
                self.par_cancel();
            }
            if w.counts.iter().any(|&c| c > 0) {
                self.held_truncate(&[]);
            }
            if w.share != 0 {
                self.fe2_set_run(0, 0);
            }
            if w.runs > 0 {
                HELD_RUNS[7].fetch_add(1, Ordering::Relaxed);
            }
            if d != "shutdown" {
                if w.runs > 0 {
                    held_backoff_note(w.a, true);
                } else {
                    past_backoff_note(w.a, true);
                }
            }
            // Back to the wait.
            self.set_chunk_state(&w.state);
            self.ctx_stack = std::mem::take(&mut w.stack);
            if let Some(c) = &mut self.ir_check {
                c.set_contexts(&self.ctx_stack);
            }
            self.markers = std::mem::take(&mut w.markers);
            self.pred = w.pred.take();
            self.fence_pending = w.fence_pending;
            self.drop_ahead();
            if w.sub != self.sub_index {
                self.rewind_sub = Some((w.sub, w.buf, w.at, w.region.1));
                return None;
            }
            if w.buf != self.cur_buf || w.region.1 != self.region.1 {
                self.rewind = Some((w.buf, w.at, w.region.1));
                return None;
            }
            return Some(w.at);
        }
        // The label passed: front end 2's view as after any wait (the
        // writer's, or the epoch now; the stretch checked as of the epoch
        // at each check), taken before its held batches go to the GPU: the
        // label writes among them are promised with it. (The default front
        // end's scopes stay as before.)
        if super::fe2::on() {
            self.end_copy_scope_after_wait(w.a, w.wide);
        }
        // (A held run being collected goes on: its remaining chunks are checked as they are
        // collected, `unheld_collect`; the stretch's uploaded pages are current for them.)
        let up = if self.par.as_ref().is_some_and(|p| p.held) { self.exec.as_ref().map(|e| e.past_up().clone()) } else { None };
        super::exec::commit_after(writer);
        if w.segs.is_empty() && w.counts.iter().all(|&c| c == 0) {
            self.exec.as_mut().unwrap().past_commit();
        } else {
            self.held_commit(&w.segs, &w.counts);
        }
        super::exec::commit_after(0);
        match (self.par.as_mut(), up) {
            (Some(pr), Some(up)) => {
                pr.unheld = Some(Box::new(Unheld { writes, need: needs.map(|x| x.0), up }));
                self.fe2_set_run(w.share, w.part as usize);
            }
            _ => {
                if w.share != 0 {
                    self.fe2_set_run(0, 0);
                }
            }
        }
        if w.runs > 0 {
            HELD_RUNS[6].fetch_add(1, Ordering::Relaxed);
        }
        PAST_WAITS[1].fetch_add(1, Ordering::Relaxed);
        if w.runs > 0 {
            held_backoff_note(w.a, false);
        }
        past_backoff_note(w.a, false);
        if why == "label" {
            self.submit_gpu("label");
        }
        self.multi_first = first;
        Some(at)
    }

    /// Settles what was recorded past a parallel run or a label wait.
    fn settle_held(&mut self) -> Option<u64> {
        if self.past_wait.is_some() {
            self.past_wait_settle()
        } else {
            self.past_settle()
        }
    }

    /// Whether to go past the parallel run at its first collect (`tune
    /// past_runs`): the graphics command processor, its end state walked.
    fn past_ok(&self) -> bool {
        super::tune::past_runs()
            && self.main_gfx
            && self.held.is_none()
            && self.exec.is_some()
            && !super::capture::capturing()
            && self.par.as_ref().is_some_and(|p| p.next == 0 && p.end_state.is_some())
    }

    /// Goes past the parallel run: this command processor's work so far to
    /// the GPU and the first chunk's turn given as at a collect, then on
    /// from the run's end with its walked end state, the executor held
    /// (`Exec::past_begin`) until a stop (`past_settle`). Returns the run's
    /// end.
    fn past_start(&mut self) -> u64 {
        let mut pr = self.par.take().unwrap();
        if pr.sync {
            self.fence_pending = true;
        }
        if self.shape() {
            crate::info!("cb shape: past a run of {} chunks from {:#x} to {:#x}, depth {}", pr.starts.len(), pr.starts.first().map_or(0, |s| s.0), pr.end, self.depth);
        }
        self.submit_gpu("par");
        pr.run.grant(0);
        let end_state = pr.end_state.take().unwrap();
        let end_unknown = std::mem::take(&mut pr.end_unknown);
        let end = pr.end;
        self.set_chunk_state(&end_state);
        let region = self.region;
        let across = self.depth == 1 && pr.starts.iter().map(|s| s.0).chain([pr.end]).all(|a| Self::in_region(region, a));
        self.past = Some(Box::new(Past { pr, end_state, end_unknown, across, region, stack: self.ctx_stack.clone(), markers: self.markers.clone(), pred: self.pred.clone(), fence_pending: self.fence_pending, began: Instant::now() }));
        self.held = Some(Box::new(HeldCp { stop: None, commands: 0 }));
        if let Some(e) = self.exec.as_mut() {
            e.past_begin();
        }
        super::par::PAST[0].fetch_add(1, Ordering::Relaxed);
        end
    }

    /// Recording past a run stopped (`HeldCp::stop`): the run's chunks are
    /// collected as `par_collect` does and checked: no chunk stopped, the
    /// end state the same as walked, no CPU read past the run of what the
    /// chunks wrote nor a page of it copied into the mirror, no image used past it with a fast clear or reload
    /// pending (the chunks note theirs while they record). Then what was
    /// recorded past the run goes to the GPU after the chunks
    /// (`Exec::past_commit`) and execution goes on at the stop; else it is
    /// dropped (`Exec::past_drop`) and execution goes on from the run's end
    /// (or a stopped chunk's stop, as `par_collect` would). Returns where.
    fn past_settle(&mut self) -> Option<u64> {
        // (The stop inside a multi-draw packet: only where what was recorded is kept.)
        let first = std::mem::replace(&mut self.multi_first, (0, 0));
        let past = self.past.take().unwrap();
        let region = past.region;
        let held = self.held.take();
        let (why, at) = held.as_ref().and_then(|h| h.stop).unwrap_or(("stopped", past.pr.end));
        let t = Instant::now();
        let first_start = past.pr.starts.first().map_or(0, |s| s.0);
        let mut pr = past.pr;
        let mut writes = super::ranges::Ranges::new();
        let mut end_state: Option<ChunkState> = None;
        let mut stopped: Option<(super::par::Place, ChunkState)> = None;
        let mut up = Vec::new();
        while pr.next < pr.starts.len() {
            let i = pr.next;
            pr.next += 1;
            pr.run.grant(i);
            let (done, waited) = pr.run.collect(i, &self.name, || format!("wait: parallel chunk (settling at {why})"));
            pr.waited_ns += waited;
            if let (Some(seq), Some(e)) = (done.last, self.exec.as_mut()) {
                e.depend_on(seq, false);
            }
            if pr.sig != 0 && !done.costs.is_empty() {
                if let Some(&first) = pr.firsts.get(i) {
                    let (sig, n) = (pr.sig, pr.n);
                    self.note_chunk_costs(sig, n, first, &done.costs, pr.parts(i));
                }
            }
            writes.extend(&done.writes);
            if let Some(s) = done.stopped {
                super::par::note_stop(done.why);
                super::par::STOPS.fetch_add(1, Ordering::Relaxed);
                stopped = Some((s, done.state));
                up = done.up;
                break;
            }
            end_state = Some(done.state);
        }
        super::par::PAST[3].fetch_add(held.as_ref().map_or(0, |h| h.commands), Ordering::Relaxed);
        super::par::PAST[4].fetch_add(past.began.elapsed().saturating_sub(t.elapsed()).as_nanos() as u64, Ordering::Relaxed);
        super::par::PAST[5].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let e = self.exec.as_mut().unwrap();
        let dropped = if stopped.is_some() {
            Some("a chunk stopped")
        } else if !end_state.as_ref().is_some_and(|s| chunk_states_equal(s, &past.end_state, &past.end_unknown)) {
            Some("end state")
        } else if writes.overlaps_any(e.held_reads()) {
            Some("read the run's writes")
        } else if e.held_uploads_over(&writes) {
            Some("uploads over the run's writes")
        } else if super::exec::metas_filled(e.held_metas(), &writes) {
            Some("metadata the run wrote, of no image known")
        } else if !e.held_keys().is_empty() && super::images::any_pending() && {
            let keys: Vec<super::images::ImageKey> = e.held_keys().iter().copied().collect();
            super::images::with(|im| im.clears_pending(&keys) || im.overwrites_pending(&keys))
        } {
            Some("images with pending clears or reloads")
        } else if super::tune::past_drop() {
            Some("dropped (past_drop)")
        } else {
            None
        };
        super::par::note_past(why, dropped);
        if dropped.is_none() {
            e.past_commit();
            super::par::PAST[1].fetch_add(1, Ordering::Relaxed);
            if why == "label" {
                self.submit_gpu("label");
            }
            self.multi_first = first;
            return Some(at);
        }
        e.past_drop();
        super::par::PAST[2].fetch_add(1, Ordering::Relaxed);
        // (Execution goes on from the run's end: the next run is planned again.)
        self.pre_plan = None;
        // Back to where collecting the run would have left it.
        self.ctx_stack = past.stack;
        if let Some(c) = &mut self.ir_check {
            c.set_contexts(&self.ctx_stack);
        }
        self.markers = past.markers;
        self.pred = past.pred;
        self.fence_pending = past.fence_pending;
        self.drop_ahead();
        // (The command buffer and title submission the stop or the last
        // run's end is in.)
        let stopped_buf = stopped.as_ref().map(|_| pr.buf);
        let last_buf = pr.buf;
        let run_sub = pr.sub;
        let to = match stopped {
            Some((s, st)) => {
                self.set_chunk_state(&st);
                if pr.next < pr.starts.len() {
                    self.par = Some(pr);
                    self.upload_dropped(&up);
                }
                self.go_on_at(s)
            }
            None => {
                if let Some(st) = &end_state {
                    self.set_chunk_state(st);
                }
                pr.end
            }
        };
        // The run ended in an earlier command buffer: the worker goes back
        // (into an earlier title submission: a stretch past a run that went
        // on into later submissions, `tune past_subs`).
        let buf = if stopped_buf.is_some() { stopped_buf.unwrap() } else { last_buf };
        if run_sub != self.sub_index {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 40 {
                crate::info!("gpu[{}]: stretch past a run dropped ({}; stop: {why}) back into submission {run_sub} at {to:#x} from submission {} (the run gone past from {first_start:#x})", self.name, dropped.unwrap_or("?"), self.sub_index);
            }
            self.rewind_sub = Some((run_sub, buf, to, region.1));
            return None;
        }
        if buf != self.cur_buf || region.1 != self.region.1 {
            self.rewind = Some((buf, to, region.1));
            return None;
        }
        Some(to)
    }

    /// Folds the per-command costs a chunk measured (its first command:
    /// `first`) into its run's costs (`tune par_cost`): smoothed; a chunk's
    /// first command (it carries the chunk's setup) only when unknown, as
    /// the mean of the others.
    /// `parts`: the draw its first command began at, and the command its end lies in with the draw
    /// it ended before (`tune multi_share`).
    fn note_chunk_costs(&mut self, sig: u64, n: usize, first: usize, costs: &[u32], parts: (u32, (usize, u32))) {
        let Some(rc) = self.run_costs.get_mut(&sig) else { return };
        let (from, (last, to)) = parts;
        if rc.costs.len() == n && (from != 0 || to != 0) {
            // A packet's part stands for the packet by its share of the draws.
            let RunCost { costs: known, draws, progs, .. } = rc;
            for (j, &c) in costs.iter().enumerate() {
                let at = first + j;
                let (Some(slot), Some(&d)) = (known.get_mut(at), draws.get(at)) else { break };
                let lo = if j == 0 { from } else { 0 };
                let hi = if at == last && to != 0 { to } else { d };
                if hi <= lo || !teaches(j == 0 && from == 0 && hi == d, progs.get(at)) {
                    continue;
                }
                let v = c as f32 * d as f32 / (hi - lo) as f32;
                if let Some(&p) = progs.get(at) {
                    note_program_cost(&mut self.prog_costs, p, c as f32 / (hi - lo) as f32);
                }
                *slot = if slot.is_finite() { 0.5 * *slot + 0.5 * v } else { v };
            }
            return;
        }
        if rc.costs.len() != n {
            return;
        }
        // (A chunk that begins with a large packet, `teaches`.)
        let d = rc.draws.get(first).map_or(1, |&d| d.max(1));
        if let (Some(&p), Some(&c), Some(slot)) = (rc.progs.get(first).filter(|p| teaches(true, Some(p))), costs.first(), rc.costs.get_mut(first)) {
            let v = c as f32;
            note_program_cost(&mut self.prog_costs, p, v / d as f32);
            *slot = if slot.is_finite() { 0.5 * *slot + 0.5 * v } else { v };
        }
        if costs.len() < 2 {
            return;
        }
        let mut sum = 0.0f64;
        for (j, &c) in costs.iter().enumerate().skip(1) {
            let Some(slot) = rc.costs.get_mut(first + j) else { break };
            let v = c as f32;
            if let Some(&p) = rc.progs.get(first + j) {
                let d = rc.draws.get(first + j).map_or(1, |&d| d.max(1));
                note_program_cost(&mut self.prog_costs, p, v / d as f32);
            }
            *slot = if slot.is_finite() { 0.5 * *slot + 0.5 * v } else { v };
            sum += c as f64;
        }
        if let Some(slot) = rc.costs.get_mut(first) {
            if !slot.is_finite() {
                *slot = (sum / (costs.len() - 1) as f64) as f32;
            }
        }
    }

    /// Abandons the parallel run in progress (execution left it): the
    /// workers drop the batches of chunks whose turn did not come (none had:
    /// execution leaves a run only from the main command processor's own
    /// chunk or the rest of a stopped one); their chunks are executed here.
    fn par_cancel(&mut self) {
        let Some(pr) = self.par.take() else { return };
        pr.run.cancel();
        super::par::CANCELLED.fetch_add(1, Ordering::Relaxed);
        if pr.held {
            self.held_cancelled();
        }
    }

    /// A chunk of the run being collected was dropped at its turn: the pages it would have uploaded
    /// (`par::Done::up`) that are still lacking go to the GPU before the next chunk's turn, which
    /// may have left them to it (`Exec::upload_dropped`). Not possible: the rest of the run is
    /// cancelled and recorded here.
    fn upload_dropped(&mut self, up: &[(u64, u64)]) {
        if up.is_empty() || self.par.is_none() {
            return;
        }
        if !self.exec.as_mut().is_some_and(|e| e.upload_dropped(up)) {
            self.par_cancel();
        }
    }

    /// The executing command's stage preparations made ahead ([vertex,
    /// pixel] for draws, [compute, -] for dispatches), once.
    pub fn take_ahead(&self) -> [Option<Arc<super::ahead::Slot>>; 2] {
        std::mem::take(&mut *self.cur_ahead.borrow_mut())
    }

    /// Drops the preparations made ahead (execution took another path).
    fn drop_ahead(&mut self) {
        for c in self.ahead.drain(..) {
            for s in c.stages.iter().flatten() {
                s.cancel();
            }
        }
    }

    /// The commands after a label wait that blocked (`tune wait_ahead`):
    /// from `from` with this command processor's registers, through
    /// register writes, flushes, cache actions, end-of-pipe events, CP
    /// writes and further label waits (what a stage reads is checked again
    /// when it is used, `ahead::take`), up to any other control packet, the
    /// buffer's end or WAIT_SCAN_MAX commands. A synchronization-free run
    /// long enough for the parallel workers ends it before its first
    /// command (they prepare their own). The stages are prepared by this
    /// command processor while it waits (`wait`), not handed to workers.
    fn scan_through(&mut self, f: &Fetched, from: u64, end: u64) -> Vec<AheadCmd> {
        let (cmds, why, ns) = self.scan_commands(f, from, end, None, false);
        super::ahead::note_wait_scan(cmds.len(), why, ns);
        cmds
    }

    /// A dispatch's pipeline is missing (its program's first use with this
    /// state): the commands after it in its buffer are scanned as at a label
    /// wait (`scan_commands`, through synchronization and long runs) and
    /// their compute stages handed to the compile workers (`gpu::compile`).
    pub fn prefetch_compiles(&self, written: &dyn Fn(u64, u64) -> bool) {
        let Some((base, from, end)) = self.compile_ctx.take() else { return };
        // Read in place (the scan does not copy the buffer).
        let f = Fetched { base, words: Vec::new(), live: false };
        let (cmds, why, ns) = self.scan_commands(&f, from, end, Some(written), false);
        super::compile::note_scan_end(false, why, cmds.len());
        let slots: Vec<Arc<super::ahead::Slot>> = cmds.into_iter().filter_map(|c| c.stages[0].clone()).collect();
        super::compile::submit(slots, ns);
    }

    /// A draw waits for its missing pipeline (`exec::draw`, `compile::gfx_ahead`): the commands
    /// after it in its buffer (a parallel worker's: in its chunk) are scanned as for a
    /// dispatch's first use, and their draws handed to the compile workers, which prepare their
    /// stages from the registers the scan saw and queue the pipelines missing for the
    /// background graphics workers (`compile::submit_draws`), those of draws that always wait
    /// first: the draws after it find theirs made or in flight instead of compiling them one
    /// after another (2026-11-19: a new player's first walk waited 13.1 s at 125 draws, 73 of
    /// them on the graphics command processor in bursts of 10-21).
    pub fn prefetch_gfx(&self, written: &dyn Fn(u64, u64) -> bool) {
        let Some((base, from, end)) = self.compile_ctx.take() else { return };
        let f = Fetched { base, words: Vec::new(), live: false };
        let (cmds, why, ns) = self.scan_commands(&f, from, end, Some(written), true);
        let found = cmds.len();
        super::compile::note_scan_end(true, why, found);
        let draws: Vec<_> = cmds
            .into_iter()
            .filter_map(|c| {
                let [vs, ps] = c.stages;
                match (vs, c.gfx) {
                    (Some(vs), Some(g)) if vs.regs().kind == super::shaders::StageKind::Vertex => Some((vs, ps, g)),
                    _ => None,
                }
            })
            .collect();
        // (`DS_COMPILE_TRACE=1`: the first scans, what they found and why they ended.)
        if super::exec::compile_trace_on() {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 40 {
                crate::info!("compile ahead: scan at a waiting draw on {}: {found} commands, {} draws (ended by {why:#x}, {} bytes to the end)", self.name, draws.len(), end.saturating_sub(from));
            }
        }
        super::compile::submit_draws(draws, ns);
    }

    /// Direct dispatches of program `addr` of 1 to `small` workgroups right
    /// after the current command, up to `max`, before a dispatch of another
    /// program, a draw or a call (`exec`: the first
    /// dispatch of a run of them makes the program batchable, else its
    /// first pipeline is made for the run's first dispatches and again
    /// batched: cs 0x8026f4100 2.1 and 2.7 s in a first session).
    pub fn streak_after(&self, addr: u64, small: u64, max: u32) -> u32 {
        let (n, why) = self.streak_scan(addr, small, max);
        if super::exec::compile_trace_on() {
            crate::info!("streak lookahead: cs {addr:#x} {n} more (ended by {why})");
        }
        n
    }

    fn streak_scan(&self, addr: u64, small: u64, max: u32) -> (u32, String) {
        let Some((_, from, end)) = self.compile_ctx.get() else { return (0, "no buffer".into()) };
        let (mut lo, mut hi) = (self.reg(Space::Sh, 0x20C), self.reg(Space::Sh, 0x20D));
        let (mut cur, mut n) = (from, 0u32);
        for _ in 0..256 {
            if n >= max {
                return (n, "the count".into());
            }
            if cur >= end || !valid(cur, 4) {
                return (n, "the buffer's end".into());
            }
            let h = unsafe { rd32(cur) };
            let header = Header::new(h);
            let words = match header.framing() {
                Framing::Packet { payload } => payload,
                Framing::Filler => {
                    cur += 4;
                    continue;
                }
                _ => return (n, "a header".into()),
            };
            let next = cur + 4 * (words + 1);
            if h & 1 != 0 || next > end || !valid(cur, 4 * (words + 1)) {
                return (n, "a predicated or cut packet".into());
            }
            let at = cur;
            let p = |i: u64| unsafe { rd32(at + 4 * (1 + i)) };
            let opcode = header.opcode();
            let node = ir::decode(at, h, words, &p);
            match node.op {
                Op::State(State::Set { bank: Bank::Shader, first, values }) => {
                    for i in 0..values.count {
                        match first + i {
                            0x20C => lo = p(values.word(i)),
                            0x20D => hi = p(values.word(i)),
                            _ => {}
                        }
                    }
                }
                Op::Dispatch(dispatch) => {
                    let a = ((lo as u64) | ((hi as u64 & 0xFF) << 32)) << 8;
                    if a != addr {
                        return (n, format!("a dispatch of cs {a:#x}"));
                    }
                    if let Dispatch::Direct { groups: g, .. } = dispatch {
                        let g = g[0] as u64 * g[1] as u64 * g[2] as u64;
                        if g > 0 && g <= small {
                            n += 1;
                        }
                    }
                }
                Op::State(State::Load { bank: Bank::Shader, address: a, pairs }) => {
                    // As `load_pairs`: memory holds {offset, value} pairs
                    // (the title loads each dispatch's user data this way).
                    let count = pairs as u64;
                    if count > 0 && !valid(a, 8 * count) {
                        return (n, "a register load's pairs".into());
                    }
                    for i in 0..count {
                        let (o, val) = unsafe { (rd32(a + 8 * i), rd32(a + 8 * i + 4)) };
                        match o & 0xFFFF {
                            0x20C => lo = val,
                            0x20D => hi = val,
                            _ => {}
                        }
                    }
                }
                _ if opcode == op::NOP => {
                    if let Some(private) = private_op(&node, &p) {
                        return (n, format!("private packet {private:#x}"));
                    }
                }
                Op::Draw(Draw::Auto { .. } | Draw::Indexed { .. } | Draw::IndexOffset { .. } | Draw::Indirect { .. }) | Op::Control(Control::Buffer { .. } | Control::Branch { .. }) => return (n, format!("opcode {opcode:#x}")),
                _ => {}
            }
            cur = next;
        }
        (n, "the packet limit".into())
    }

    /// The scan of `scan_through` (`whole`: also through runs the parallel
    /// workers would record, and on through the buffers the command processor
    /// reads next, `ScanPath`, but for one GPU work still writes, as it
    /// answers for a range): the commands, why it ended, its nanoseconds.
    fn scan_commands(&self, f: &Fetched, from: u64, end: u64, whole: Option<&dyn Fn(u64, u64) -> bool>, want_gfx: bool) -> (Vec<AheadCmd>, usize, u64) {
        use super::ahead::{END_ARGS, END_BUFFER, END_HEADER, END_INVALID, END_MAX, END_PREDICATED};
        const WAIT_SCAN_MAX: usize = 1024;
        let t0 = Instant::now();
        let goes_on = whole.filter(|_| super::compile::scan_goes_on());
        let whole = whole.is_some();
        // Runs this command processor would split among parallel workers.
        let par_min = if !whole && f.words.is_empty() && !super::capture::capturing() && (if self.compute { compute_workers() > 0 } else { super::par::workers() > 0 }) {
            if self.compute { (super::tune::par_min_compute() as usize).max(super::par::floor()) } else { super::par::graphics_min() }
        } else {
            usize::MAX
        };
        let mut why = END_BUFFER;
        let mut path = match goes_on {
            Some(written) => {
                let mut bufs = self.sub_bufs.get(self.cur_buf + 1..).unwrap_or(&[]).to_vec();
                bufs.extend(self.queued_bufs.as_ref().map(|f| f()).unwrap_or_default());
                ScanPath::new(&self.callers, bufs, written)
            }
            None => ScanPath::new(&[], Vec::new(), &|_, _| false),
        };
        let (mut sh, mut ctx) = std::mem::take(&mut *self.scan_regs.borrow_mut());
        sh.clear();
        sh.extend_from_slice(&self.regs.sh);
        ctx.clear();
        ctx.extend_from_slice(&self.regs.ctx);
        let mut st = ScanState { sh, ctx, prim: self.reg(Space::Uc, REG_PRIMITIVE_TYPE), control: self.control_state() };
        // The context-state stack a graphics scan follows (`pop::CONTEXT_STATE`, as `walk_state`).
        let mut stack: Vec<Vec<u32>> = if want_gfx { self.ctx_stack.clone() } else { Vec::new() };
        let mut cmds: Vec<AheadCmd> = Vec::new();
        // The synchronization-free run being scanned: its first command's
        // index and its commands.
        let (mut run_first, mut run_len) = (0usize, 0usize);
        // The program of the last small direct dispatches and how many in a
        // row: a run makes it batchable before the workers prepare it (as
        // execution's `cs_streak` would at the run's fourth dispatch; they
        // compiled it unbatched first, then it was made again batched: 11-25
        // first uses, 5.7-7.5 s in a first session's walk).
        let mut streak = (0u64, 0u32);
        let mut past_clear = false;
        let (mut cur, mut end) = (from, end);
        loop {
            if cur >= end {
                match path.leave() {
                    Some(r) => {
                        (cur, end) = r;
                        continue;
                    }
                    None => {
                        why = path.stop;
                        break;
                    }
                }
            }
            if cmds.len() >= if whole && super::compile::all_cpus() { 8 * WAIT_SCAN_MAX } else { WAIT_SCAN_MAX } {
                why = END_MAX;
                break;
            }
            if !valid(cur, 4) {
                why = END_INVALID;
                break;
            }
            let h = f.rd(cur);
            let header = Header::new(h);
            let n = match header.framing() {
                Framing::Packet { payload } => payload,
                Framing::Filler => {
                    cur += 4;
                    continue;
                }
                _ => {
                    why = END_HEADER;
                    break;
                }
            };
            // Predicated packets may be skipped at execution.
            if header.predicated() {
                why = END_PREDICATED;
                break;
            }
            let opcode = header.opcode();
            let next = cur + 4 * (n + 1);
            if next > end || !valid(cur, 4 * (n + 1)) {
                why = END_BUFFER;
                break;
            }
            let at = cur;
            let p = |i: u64| f.rd(at + 4 * (1 + i));
            let node = ir::decode(at, h, n, &p);
            let mut command: Option<[Option<super::shaders::StageRegs>; 2]> = None;
            let mut gfx: Option<super::exec::GfxRegs> = None;
            // (An indexed indirect draw drawn with its start instance as Vulkan's first instance,
            // as `cpu_args_base_ok` decides: its vertex stage's slot, `want_gfx`.)
            let mut base_inst: Option<u16> = None;
            let mut wave64 = true;
            let mut sync = false;
            match node.op {
                Op::Nop | Op::Marker(_) => {}
                _ if opcode == op::NOP => {
                    // Private packets (flips, branches, draws, state) end
                    // the scan; debug markers do not. A graphics scan
                    // (`want_gfx`) follows the context-state stack and passes
                    // the display-buffer wait and workload notes, as
                    // `walk_state` does (its scans ended at them after 9-33
                    // commands with 3-13 KiB of their buffer left, 2026-11-19).
                    let passed = want_gfx
                        && match node.op {
                            Op::Frame(Frame::WaitSafe { .. } | Frame::Workload) | Op::Memory(Memory::LodStats { .. }) => true,
                            Op::State(state @ State::Context(_)) => guest_gpu::state::apply(&mut st, &mut stack, context_defaults(), &state, &p),
                            _ => false,
                        };
                    if !passed {
                        why = 0x100 + (p(1) as usize).min(0x2F);
                        break;
                    }
                }
                // GPU-side synchronization, CP writes and label waits:
                // passed (they end synchronization-free runs).
                // (Those a run holds, `run_pass`, `run_multi`, leave it open.)
                Op::Release(_) | Op::Wait(_) if self.run_pass_here(&node.op).is_some() => {}
                Op::Draw(Draw::IndirectMulti { .. }) if !want_gfx && (whole || self.run_multi(opcode)) => {}
                Op::Draw(Draw::IndirectMulti { .. }) if !want_gfx => {
                    why = opcode as usize;
                    break;
                }
                Op::Sync(IrSync::Event { .. } | IrSync::Acquire { .. }) | Op::Release(_) | Op::Wait(_) | Op::Memory(Memory::Write { .. }) => sync = true,
                // (A copy by the command processor and its wait for the ones before change no
                // state the scan keeps.)
                Op::Sync(IrSync::PfpSyncMe) | Op::Memory(Memory::Dma(_)) if whole => sync = true,
                // (What follows a REWIND is there once its valid bit is set, as the command processor
                // has it, `walk`. Before that it may be anything: the scan ends.)
                Op::Control(Control::Rewind { valid: true }) if super::compile::scan_rewind_allowed(whole) => sync = true,
                // (So does its copy of a word, but to a register: a title's timestamps ended one scan
                // in four at a cold start.)
                Op::Memory(Memory::Copy { destination, .. }) if whole && destination != 0 => sync = true,
                // As the command processor goes: into the buffer, and after a called one back.
                Op::Control(Control::Buffer { address, words, chain }) if goes_on.is_some() => {
                    match path.enter(address, words, (!chain).then_some((next, end))) {
                        Some(r) => {
                            (cur, end) = r;
                            continue;
                        }
                        None => {
                            why = path.stop;
                            break;
                        }
                    }
                }
                // (A draw's pipeline depends on the primitive type, which titles load this way with
                // `sceAgcDcbSetUcRegistersIndirect`; a dispatch's depends on none of them.)
                Op::State(State::Load { bank: Bank::Uconfig, .. }) if !want_gfx => {}
                // (Of these the scan keeps one register: the words of the others are not read.)
                Op::State(State::Set { bank: Bank::Uconfig, first, values }) if !(first..first.saturating_add(values.count)).contains(&REG_PRIMITIVE_TYPE) => {}
                Op::State(state @ (State::Set { .. } | State::IndexType(_) | State::IndexBase(_) | State::IndexCount(_) | State::Instances(_) | State::ContextControl | State::ClearContext | State::DispatchIndirectBase(_) | State::DrawIndirectBase(_))) => {
                    past_clear |= matches!(state, State::ClearContext);
                    guest_gpu::state::apply(&mut st, &mut stack, context_defaults(), &state, &p);
                }
                Op::State(State::Load { bank, address: a, pairs }) => {
                    // As `load_pairs`: memory holds {offset, value} pairs.
                    let count = pairs as u64;
                    if count > 0 && !valid(a, 8 * count) {
                        why = END_ARGS;
                        break;
                    }
                    for i in 0..count {
                        let (o, val) = unsafe { (rd32(a + 8 * i), rd32(a + 8 * i + 4)) };
                        st.write(bank, (o & 0xFFFF) as usize, val);
                    }
                }
                Op::Draw(draw @ (Draw::Auto { .. } | Draw::Indexed { .. } | Draw::IndexOffset { .. } | Draw::Indirect { .. } | Draw::IndirectMulti { .. })) => {
                    // (A multi-draw packet's draws share their programs and state: one command,
                    // with its first record's registers; the commands after it see the last's, as
                    // `draw_indirect_multi` leaves them. Wolverine draws most of its scene so.)
                    let mut last = None;
                    if let Draw::IndirectMulti { indexed, offset, locations, draw_index, max_count, count_address, stride } = draw {
                        let count = match count_address {
                            Some(a) if !guest_readable(a, 4) => 0,
                            Some(a) => max_count.min(unsafe { rd32(a) }),
                            None => max_count,
                        }
                        .min(1 << 16) as u64;
                        let rec = Draw::record_bytes(indexed);
                        let stride = if stride != 0 { stride as u64 } else { rec };
                        let first = st.control.draw_indirect_base + offset as u64;
                        if count == 0 {
                            cur = next;
                            continue;
                        }
                        if !guest_readable(first, (count - 1) * stride + rec) {
                            why = END_ARGS;
                            break;
                        }
                        let inst_loc = start_instance_register(locations.start_instance, &st.sh, &st.ctx);
                        let base = base_vertex_write(locations.base_vertex, 0, &st.sh, &st.ctx).0;
                        let takes = locations.base_vertex != 0 || base != 0 && base_in_register(super::shaders::ngg_addr_of(&ScanRegs { sh: &st.sh, ctx: &st.ctx }), base - 0x8C);
                        let registers = move |i: u64| {
                            let a = first + i * stride + if indexed { 12 } else { 8 };
                            let (bv, si) = unsafe { (rd32(a), rd32(a + 4)) };
                            [(base, if takes { bv } else { 0 }), (inst_loc, si), draw_index.register(i as u32).unwrap_or((0, 0))]
                        };
                        for (loc, v) in registers(0).into_iter().filter(|r| r.0 != 0) {
                            st.write(Bank::Shader, loc as usize, v);
                        }
                        last = Some(registers(count - 1));
                    }
                    if let Draw::Indirect { indexed, offset, locations } = draw {
                        // As `packet` does: the base vertex and start instance
                        // go to the user SGPRs the packet names.
                        let a = st.control.draw_indirect_base + offset as u64;
                        let k = if indexed { 3 } else { 2 };
                        if !valid(a, Draw::record_bytes(indexed)) {
                            why = END_ARGS;
                            break;
                        }
                        let (bv, si) = unsafe { (rd32(a + 4 * k), rd32(a + 4 * (k + 1))) };
                        let vtx_loc = locations.base_vertex;
                        let inst_loc = start_instance_register(locations.start_instance, &st.sh, &st.ctx);
                        if want_gfx && indexed && vtx_loc == 0 && (0x8C..0x8C + 32).contains(&inst_loc) && super::tune::cpu_args_base() && (super::hal::ready() && super::hal::caps().draw_parameters) && !super::shaders::cpu_args_program(super::shaders::ngg_addr_of(&ScanRegs { sh: &st.sh, ctx: &st.ctx })) {
                            base_inst = Some((inst_loc - 0x8C) as u16);
                        }
                        let (base, v) = base_vertex_write(vtx_loc, bv, &st.sh, &st.ctx);
                        if base != 0 {
                            st.write(Bank::Shader, base as usize, v);
                        }
                        if inst_loc != 0 && base_inst.is_none() {
                            st.write(Bank::Shader, inst_loc as usize, si);
                        }
                    }
                    let view = ScanRegs { sh: &st.sh, ctx: &st.ctx };
                    let ps = super::shaders::ps_addr_run(&view);
                    command = Some([
                        Some(super::shaders::StageRegs::capture(super::shaders::StageKind::Vertex, &view)),
                        (ps != 0).then(|| super::shaders::StageRegs::capture(super::shaders::StageKind::Pixel, &view)),
                    ]);
                    if want_gfx {
                        gfx = Some(super::exec::GfxRegs::capture(&|a| st.ctx.get(((a - 0x28000) / 4) as usize).copied().unwrap_or(0), st.prim).with_base_inst(base_inst));
                    }
                    for (loc, v) in last.into_iter().flatten().filter(|r| r.0 != 0) {
                        st.write(Bank::Shader, loc as usize, v);
                    }
                }
                Op::Dispatch(dispatch) => {
                    let (initiator, groups) = match dispatch {
                        Dispatch::Direct { groups: g, initiator } => (initiator, g[0] as u64 * g[1] as u64 * g[2] as u64),
                        Dispatch::Indirect { initiator, .. } => (initiator, 0),
                    };
                    wave64 = initiator & (1 << 15) == 0;
                    if super::tune::batch_cs() && groups > 0 && groups <= super::exec::BATCH_SMALL {
                        let a = ((st.sh.get(0x20C).copied().unwrap_or(0) as u64) | ((st.sh.get(0x20D).copied().unwrap_or(0) as u64 & 0xFF) << 32)) << 8;
                        streak = if streak.0 == a { (a, streak.1 + 1) } else { (a, 1) };
                        if streak.1 == super::exec::BATCH_STREAK && !super::shaders::batch_marked(a) {
                            if super::shaders::mark_batchable(a) {
                                let view = ScanRegs { sh: &st.sh, ctx: &st.ctx };
                                super::compile::submit_batched(super::shaders::StageRegs::capture(super::shaders::StageKind::Compute, &view), wave64);
                            }
                            super::exec::BATCHABLE_AHEAD.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    let view = ScanRegs { sh: &st.sh, ctx: &st.ctx };
                    command = Some([Some(super::shaders::StageRegs::capture(super::shaders::StageKind::Compute, &view)), None]);
                }
                _ => {
                    why = opcode as usize;
                    break;
                }
            }
            if sync {
                if run_len >= par_min {
                    break;
                }
                run_len = 0;
            }
            if let Some(stages) = command {
                if run_len == 0 {
                    run_first = cmds.len();
                }
                run_len += 1;
                let stages = stages.map(|r| r.map(|r| super::ahead::Slot::new(r, wave64)));
                cmds.push(AheadCmd { at, stages, gfx });
            }
            cur = next;
        }
        // A run the workers will record: its commands are theirs.
        if run_len >= par_min {
            cmds.truncate(run_first);
        }
        *self.scan_regs.borrow_mut() = (st.sh, st.ctx);
        super::compile::note_scan_buffers(path.entered);
        super::compile::SCANS_PAST_CLEAR.fetch_add(past_clear as u64, Ordering::Relaxed);
        (cmds, why, t0.elapsed().as_nanos() as u64)
    }

    /// A command buffer of `size` dwords at `addr` this command processor
    /// runs (`cb_census_on`).
    fn cb_note(&self, addr: u64, size: u32) {
        use std::hash::Hasher;
        if size == 0 || !valid(addr, 4 * size as u64) {
            return;
        }
        let words = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(addr as u64) as *const u32, size as usize) };
        let mut h = super::fx::FxHasher::default();
        hash_words(&mut h, words);
        let contents = h.finish();
        hash_words(&mut h, &self.regs.sh);
        hash_words(&mut h, &self.regs.ctx);
        hash_words(&mut h, &self.regs.uc);
        let with_regs = h.finish();
        h.write_u64(addr);
        let at = h.finish();
        let flip = super::FRAMES.load(Ordering::Relaxed);
        let (c, r, a) = CB_SEEN.with(|m| {
            let mut m = m.borrow_mut();
            if m.len() > 1 << 20 {
                m.clear();
            }
            let mut recent = |k: u64| m.insert(k, flip).is_some_and(|f| f < flip && flip - f <= CB_FLIPS);
            (recent(contents ^ 1), recent(with_regs ^ 2), recent(at ^ 3))
        });
        let s = &CB_CENSUS[self.compute as usize];
        let n = size as u64;
        s[0].fetch_add(1, Ordering::Relaxed);
        s[1].fetch_add(n, Ordering::Relaxed);
        for (k, hit) in [(2, c), (4, r), (6, a)] {
            if hit {
                s[k].fetch_add(1, Ordering::Relaxed);
                s[k + 1].fetch_add(n, Ordering::Relaxed);
            }
        }
    }

    /// Completes recorded GPU work (at synchronization points: the CP waits
    /// for shader work only where the packet stream asks it to).
    #[track_caller]
    fn sync(&mut self) {
        self.sync_for("");
    }

    /// `sync`, naming in the hitch report what the CPU waits to do.
    #[track_caller]
    fn sync_for(&mut self, why: &'static str) {
        self.fence_pending = false;
        if let Some(e) = self.exec.as_mut() {
            if e.busy() {
                let k = (self.cur_opcode as usize).min(255);
                SYNC_BY_OPCODE[k].fetch_add(1, Ordering::Relaxed);
                e.flush_what = (self.cur_opcode as u64, 0, 0);
            }
            if why.is_empty() {
                e.flush();
            } else {
                e.flush_for(why);
            }
        }
    }

    /// A memory copy that would be deferred behind earlier GPU work, done by the GPU in order
    /// with it (`Exec::gpu_cp_copy`); false: take the CPU path. (`DS_GPU_DMA=0`: always.)
    fn gpu_cp_copy(&mut self, dst: u64, src: u64, bytes: u64) -> bool {
        self.gpu_dma(dst, bytes, |e| {
            let ok = e.gpu_cp_copy(dst, src, bytes);
            DMA_ORDERED[2 + !ok as usize].fetch_add(1, Ordering::Relaxed);
            ok
        })
    }

    /// A fill with the dword `v`, as `gpu_cp_copy`'s copies: an engine resets its transient
    /// targets' metadata so each frame, and the next work that touches them waited for the CPU to.
    fn gpu_cp_fill(&mut self, dst: u64, v: u32, bytes: u64) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !*OFF.get_or_init(|| std::env::var("DS_GPU_FILL").ok().as_deref() == Some("0")) && self.gpu_dma(dst, bytes, |e| {
            let ok = e.gpu_cp_fill(dst, v, bytes);
            DMA_ORDERED[!ok as usize].fetch_add(1, Ordering::Relaxed);
            ok
        })
    }

    /// `record`: the GPU's form of a write of [dst, dst + bytes), taken where the write would wait
    /// for earlier GPU work.
    fn gpu_dma(&mut self, dst: u64, bytes: u64, record: impl FnOnce(&mut super::backend::VulkanQueue) -> bool) -> bool {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if self.held.is_some() || *OFF.get_or_init(|| std::env::var("DS_GPU_DMA").ok().as_deref() == Some("0")) {
            return false;
        }
        let Some(e) = self.exec.as_mut() else { return false };
        if !(e.busy() && (self.fence_pending || e.deferred_pending())) {
            return false;
        }
        if !super::forward::rewrite(dst, bytes, || record(e)) {
            return false;
        }
        self.fence_pending = false;
        super::replay::note_cp_write(dst, bytes);
        if super::smalltrack::on() {
            super::smalltrack::cp_write(dst, bytes, false);
        }
        true
    }

    /// Runs a CP memory effect now, or after this queue's outstanding GPU
    /// work and earlier deferred effects. `end_of_pipe` effects (RELEASE_MEM)
    /// always follow the GPU work; other CP writes follow it only after a
    /// partial flush or acquire (otherwise the CP does not wait for shaders),
    /// and later GPU work then waits for them (it may read what they write).
    /// Returns the batch sequence a deferred effect runs after.
    /// A memory write that would be deferred behind earlier GPU work, done by
    /// the GPU in order with it (`Exec::gpu_cp_write`); false: take the CPU
    /// path (switch off, nothing outstanding, or earlier CPU-side effects
    /// still pending, which it must not overtake).
    fn gpu_cp_write(&mut self, a: u64, data: &[u32], label: Option<(u64, u8)>, end_of_pipe: bool) -> bool {
        self.gpu_cp_store(a, 4 * data.len() as u64, data[0] as u64, label, end_of_pipe, |e| e.gpu_cp_write(a, data, label, end_of_pipe))
    }

    /// `gpu_cp_write` of `bytes` bytes that `store` records, the first of them `first` (for the diagnosis).
    fn gpu_cp_store(&mut self, a: u64, bytes: u64, first: u64, label: Option<(u64, u8)>, end_of_pipe: bool, store: impl FnOnce(&mut super::exec::Exec) -> bool) -> bool {
        // Writes recorded into held batches follow the work before them:
        // always recorded into its batch.
        let held = self.held.is_some();
        // A label write held until its waiter reaches its wait (`labelhold`): the CPU performs it.
        if !held && label.is_some_and(|(v, _)| super::labelhold::would_hold(&self.name, a, v)) {
            return false;
        }
        // `DS_NO_GPU_CPW=1` (diagnosis): CP writes are never performed by the GPU (CPU effects
        // after the work before them completes).
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !held && *OFF.get_or_init(|| std::env::var("DS_NO_GPU_CPW").ok().as_deref() == Some("1")) {
            return false;
        }
        if !held {
            super::replay::note_cp_write(a, bytes);
        }
        let needs_prior = end_of_pipe || self.fence_pending;
        let Some(e) = self.exec.as_mut() else { return false };
        // Nothing outstanding to follow: the CPU performs the write now.
        let refused = if !held && !(e.busy() && (needs_prior || e.deferred_pending())) {
            Some(0)
        } else if !store(e) {
            Some(2)
        } else {
            None
        };
        if let Some(k) = refused {
            if !held {
                super::exec::GPU_CP_REFUSED[k].fetch_add(1, Ordering::Relaxed);
            }
            return false;
        }
        if !end_of_pipe {
            super::exec::CPW_KINDS[self.compute as usize][(held as usize) << 1 | self.fence_pending as usize].fetch_add(1, Ordering::Relaxed);
            if self.fence_pending {
                super::exec::CPW_FENCES[self.compute as usize][self.fence_kind as usize & 127].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.fence_pending = false;
        if held {
            return true;
        }
        // Diagnostics (no latching: the value is not in memory yet).
        let mut g = LAST_WRITE.lock();
        let m = g.get_or_insert_with(Default::default);
        if m.len() > 1 << 16 {
            m.clear();
        }
        m.insert(a & !7, (kept_name(&self.name), label.map(|l| l.0).unwrap_or(first), self.cur_packet, a));
        true
    }

    /// An occlusion-counter dump (ZPASS_DONE, PIXEL_PIPE_STAT_DUMP) at `a`, in order with the CP
    /// writes before it: a title clears a query's counters with a WRITE_DATA right before the first
    /// dump, and where that is left to the GPU, counters stored at once were cleared after it. Such
    /// a query read "hidden", and what it stood for was drawn in shadow maps only.
    fn zpass_dump(&mut self, a: u64) {
        if !valid(a, ZPASS_BYTES) {
            return;
        }
        ZPASS_DUMPS.fetch_add(1, Ordering::Relaxed);
        let v = next_zpass();
        if self.gpu_cp_store(a, ZPASS_BYTES, v, None, false, |e| e.gpu_cp_counters(a, v)) {
            return;
        }
        let write = move || {
            for rb in 0..16u64 {
                unsafe { (::platform::guestspace::host(((a + 16 * rb)) as u64) as *mut u64).write_unaligned(v) };
            }
        };
        self.effect(false, Some((a, ZPASS_BYTES)), Box::new(write));
    }

    fn effect(&mut self, end_of_pipe: bool, write: Option<(u64, u64)>, f: Box<dyn FnOnce() + Send>) -> Option<u64> {
        self.effect_of(end_of_pipe, write, f, false)
    }

    /// `effect`; `flip`: `f` only marks a flip's frame ready to show.
    fn effect_of(&mut self, end_of_pipe: bool, write: Option<(u64, u64)>, f: Box<dyn FnOnce() + Send>, flip: bool) -> Option<u64> {
        if self.held.is_some() {
            // Held batches: nothing they do may happen before the work they
            // follow (CPU-side effects are not held).
            drop(f);
            self.held_stop("CP effect", self.cur_packet);
            return None;
        }
        if let Some((a, n)) = write {
            super::replay::note_cp_write(a, n);
            super::forward::written(a, n);
            if super::smalltrack::on() {
                super::smalltrack::cp_write(a, n, false);
            }
        }
        // Mirror mode: the pages it changes are copied into the mirror at
        // the next placement over them (`resident::cp_wrote`).
        let f = match write {
            Some((a, n)) if super::resident::mirror_mode() => Box::new(move || {
                f();
                super::resident::cp_wrote(a, n);
            }) as Box<dyn FnOnce() + Send>,
            // Front end 2: the mirror no longer holds what it changed.
            Some((a, n)) if super::fe2::on() => Box::new(move || {
                f();
                super::fe2::invalidate(a, n);
                super::resident::slots_written(a, n);
            }) as Box<dyn FnOnce() + Send>,
            _ => f,
        };
        let needs_prior = end_of_pipe || self.fence_pending;
        match self.exec.as_mut() {
            Some(e) if e.busy() && (needs_prior || e.deferred_pending()) => {
                let k = (self.cur_opcode as usize).min(255);
                let why = if end_of_pipe { 0 } else if self.fence_pending { 1 } else { 2 };
                DEFERRED_BY_OPCODE[k][why].fetch_add(1, Ordering::Relaxed);
                // (The first of each session past the menus: what the waits for "deferred CP
                // writes" are behind, `Exec::submit_for`.)
                static SAID: AtomicU64 = AtomicU64::new(0);
                if let Some((a, n)) = write {
                    if !end_of_pipe && super::FRAMES.load(Ordering::Relaxed) > 2500 && SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                        crate::info!("gpu[{}]: a CP write left to the CPU after earlier GPU work: packet {k:#x} at {:#x}, {a:#x}+{n:#x} ({})", self.name, self.cur_packet, ["end of pipe", "after a flush or acquire", "behind deferred effects"][why]);
                    }
                }
                self.fence_pending = false;
                let f = match write {
                    Some((a, n)) if super::tune::race_checks() => {
                        let (q, at, op) = (self.name.clone(), self.cur_packet, self.cur_opcode);
                        Box::new(move || {
                            f();
                            cpw_note(&q, a, n, at, op);
                        }) as Box<dyn FnOnce() + Send>
                    }
                    _ => f,
                };
                // (A flip marks its frame ready to show, `videoout::commit_flip`: nothing in guest
                // memory either.)
                let writes_nothing = write.is_none() && end_of_pipe && (self.cur_opcode as u32 == op::RELEASE_MEM as u32 || flip && super::tune::flip_raise());
                let seq = if writes_nothing {
                    e.raise_after_gpu(f)
                } else {
                    e.after_gpu(f, write, !end_of_pipe)
                };
                if let (Some(s), Some(w)) = (seq, write) {
                    super::exec::name_cp_write(s, self.cur_opcode as u32, w);
                }
                seq
            }
            _ => {
                if needs_prior {
                    self.fence_pending = false;
                }
                f();
                if let Some((a, n)) = write {
                    cpw_note(&self.name, a, n, self.cur_packet, self.cur_opcode);
                }
                None
            }
        }
    }

    /// Indirect draws' arguments (`reads`) that GPU work is still to write, for a parallel run
    /// whose draws take them on the GPU (`Exec::args_pending`): that work is submitted and not
    /// waited for. False: the caller waits (`sync_reads`).
    fn args_submitted(&mut self, reads: &[(u64, u64)], bundled: bool) -> bool {
        self.past_wait.is_none() && self.held.is_none() && !super::capture::capturing() && self.exec.as_mut().is_some_and(|e| e.submit_args(reads, bundled))
    }

    /// Makes memory the CP reads now current: completes this queue's GPU
    /// work (and deferred CP writes) that writes into `reads`. Indirect
    /// arguments are typically written by a culling dispatch shortly before;
    /// the draws after the first then find nothing pending.
    #[track_caller]
    fn sync_reads(&mut self, reads: &[(u64, u64)]) -> bool {
        // Past a label wait, a read that dropped a stretch on this label
        // before: the stretch stops before it (the packet runs again once
        // the label passed), keeping what it recorded.
        if let Some(w) = self.past_wait.as_deref() {
            if past_conflicts_hit(w.a, reads) {
                let at = self.cur_packet;
                self.held_stop("a read its label's writer wrote before", at);
                return false;
            }
        }
        if let (Some(e), true) = (self.exec.as_mut(), self.held.is_some()) {
            e.note_held_reads(reads, 4);
        }
        // A label held back (`late_label`) that this read covers: written, and the work before it
        // completed. (Madden 27 zeroes a GDS counter's save slot with one at a frame's end and
        // loads the counter from it, DMA_DATA to GDS, before the batch closed: it read the stale
        // count of an earlier pass, 236,903,763 tile quads, and the device was lost.)
        // (A held stretch does not wait: it stops before this packet. The label may be written by
        // the CPU after the batch, which no check of the GPU's writes sees.)
        if self.exec.as_ref().is_some_and(|e| e.late_labels_overlap(reads)) {
            super::exec::LATE_LABELS[3].fetch_add(1, Ordering::Relaxed);
            if self.held.is_some() {
                let at = self.cur_packet;
                self.held_stop("a read of a label held back", at);
                return false;
            }
            if let Some(e) = self.exec.as_mut() {
                e.write_late_labels();
            }
            self.sync();
            return true;
        }
        let mut waited = false;
        if let Some(e) = self.exec.as_mut() {
            if e.flush_if_writes(reads) {
                waited = true;
                let k = (self.cur_opcode as usize).min(255);
                // (The first waits of each session past the menus, by the reader.)
                static SAID: AtomicU64 = AtomicU64::new(0);
                if super::FRAMES.load(Ordering::Relaxed) > 2500 && SAID.fetch_add(1, Ordering::Relaxed) < 24 {
                    crate::info!("gpu[{}]: the command processor waited to read {:x?} (cp.rs:{}, packet {k:#x} at {:#x})", self.name, &reads[..reads.len().min(6)], std::panic::Location::caller().line(), self.cur_packet);
                }
                SYNC_BY_OPCODE[k].fetch_add(1, Ordering::Relaxed);
            }
        }
        waited
    }

    /// Completes all GPU work recorded so far and its deferred effects.
    pub fn finish(&mut self) {
        self.sync();
    }

    /// Hands recorded GPU work to the device without waiting.
    fn submit_gpu(&mut self, why: &'static str) {
        if let Some(e) = self.exec.as_mut() {
            e.submit_for(why);
        }
    }

    fn guest_work_digest(&self, tag: &[u8]) -> super::replay::Digest {
        let mut d = super::replay::Digest::new();
        d.bytes(tag);
        d.u64(self.cur_packet);
        for regs in [&self.regs.ctx, &self.regs.sh, &self.regs.uc] {
            let used = regs.iter().rposition(|&word| word != 0).map_or(0, |i| i + 1);
            d.words(&regs[..used]);
        }
        d.u64(self.index_base);
        d.u32(self.index_count);
        d.u32(self.num_instances);
        d.u64(self.draw_indirect_base);
        d.u64(self.dispatch_indirect_base);
        d
    }

    fn guest_work_record(&self, kind: &'static str, state: u64, digest: super::replay::Digest) {
        super::replay_guest::work(
            &self.name,
            super::replay_guest::WorkObservation { packet: self.cur_packet, kind, state, work: digest.finish() },
            self.held.is_some() || self.past.is_some() || self.past_wait.is_some(),
        );
    }

    fn guest_indirect_dispatch(&self, args: u64, initiator: u32) {
        if super::replay_guest::active() {
            let mut digest = self.guest_work_digest(b"dispatch-indirect");
            let state = digest.value();
            digest.u64(args);
            digest.u32(initiator);
            self.guest_work_record("dispatch-indirect", state, digest);
        }
    }

    /// Executes a dispatch (when GPU execution is enabled).
    /// An indirect dispatch with the GPU reading its arguments (see
    /// `Exec::dispatch_gpu_indirect`); false: not taken.
    fn dispatch_gpu_indirect_forced(&mut self, args: u64, initiator: u32) -> bool {
        if !super::exec::enabled() || self.exec_failed {
            return false;
        }
        let Some(mut e) = self.exec.take() else { return false };
        let taken = e.dispatch_gpu_indirect_as(self, args, initiator, true);
        self.exec = Some(e);
        if taken { self.guest_indirect_dispatch(args, initiator); }
        taken
    }

    fn dispatch_gpu_indirect(&mut self, args: u64, initiator: u32) -> bool {
        if !super::exec::enabled() || self.exec_failed {
            return false;
        }
        let Some(mut e) = self.exec.take() else { return false };
        let taken = e.dispatch_gpu_indirect(self, args, initiator);
        self.exec = Some(e);
        if taken { self.guest_indirect_dispatch(args, initiator); }
        taken
    }

    fn dispatch(&mut self, groups: [u32; 3], initiator: u32) {
        if super::replay_guest::active() {
            let mut digest = self.guest_work_digest(b"dispatch");
            let state = digest.value();
            digest.words(&groups);
            digest.u32(initiator);
            self.guest_work_record("dispatch", state, digest);
        }
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::Dispatch);
        let _detail = super::timeline::detail("record: dispatch wrapper");
        if super::frameprobe::on() && self.name == "gpu-gfx" {
            super::frameprobe::command();
        }
        self.note_run_epoch();
        if !super::exec::enabled() || self.exec_failed {
            self.note("dispatches are decoded but not executed (set DS_GPU=1 to run them)");
            return;
        }
        self.relay_exec = false;
        if self.exec.is_none() {
            if !self.make_exec() {
                return;
            }
        }
        let mut e = self.exec.take().unwrap();
        super::xwait::note_command(&self.name);
        float_mode_census(self, "cs", 0x212);
        e.dispatch(self, groups, initiator);
        self.exec = Some(e);
        self.split_if_due();
    }

    /// Resets the context registers to their clear-state values: zero, except
    /// the registers with a non-zero Agc register default (assumed to be the
    /// hardware clear state; e.g. CB_COLOR_CONTROL = 0x00CC0010, scissor
    /// bottom-right corners 0x40004000: the title leaves these unprogrammed
    /// for ordinary draws).
    fn clear_context(&mut self) {
        #[cfg(gpu_metal)]
        self.invalidate_draw_stages();
        self.regs.ctx.fill(0);
        self.ctx_dirty = true;
        for &(i, val) in context_defaults() {
            self.set_reg(Space::Ctx, i, val);
        }
    }

    /// The whole state now, as `walk_state` follows it (`gpu::frameprobe`).
    pub fn walk_start(&self) -> WalkState {
        WalkState { st: self.chunk_state(), stack: self.ctx_stack.clone(), unknown: Vec::new(), labels: Vec::new(), flip: None }
    }

    /// Applies the state effects of the packets in [addr, addr + 4 size) to
    /// `w` as `run` would, without executing anything: Ok(true) at a FLIP
    /// (the walk stops before it), Ok(false) at the buffer's end, Err at a
    /// packet whose effect cannot be known before it executes (COND_EXEC
    /// reads memory GPU work may write, an indirect buffer, a bad packet).
    /// The user SGPRs indirect draws set from their arguments (memory GPU
    /// work writes) are listed in `unknown`.
    pub fn walk_state(w: &mut WalkState, addr: u64, size: u32) -> Result<bool, &'static str> {
        let f = Fetched::new(addr, size);
        let end = addr + 4 * size as u64;
        let mut cur = addr;
        while cur < end {
            if !valid(cur, 4) {
                return Err("outside guest memory");
            }
            let h = f.rd(cur);
            let header = Header::new(h);
            let n = match header.framing() {
                Framing::Packet { payload } => payload,
                Framing::Filler => {
                    cur += 4;
                    continue;
                }
                Framing::Registers { payload } => {
                    cur += 4 * (payload + 1);
                    continue;
                }
                Framing::Bad => return Err("bad packet header"),
            };
            let opcode = header.opcode();
            if !valid(cur, 4 * (n + 1)) {
                return Err("packet outside guest memory");
            }
            let at = cur;
            let p = |i: u64| f.rd(at + 4 * (1 + i));
            let node = ir::decode(at, h, n, &p);
            match node.op {
                Op::Frame(Frame::Flip { .. }) => {
                    w.flip = Some((at, 4 * (n + 1)));
                    return Ok(true);
                }
                Op::Memory(Memory::Write { destination, fixed_address, address: a, data }) => match destination {
                    0 => return Err("WRITE_DATA to registers"),
                    1 | 2 | 5 if data.count > 0 => {
                        let v = |i: u32| p(data.word(i));
                        match (data.count, fixed_address) {
                            (1, _) => w.labels.push((a, v(0) as u64, 4)),
                            (2, false) => w.labels.push((a, addr64(v(0), v(1)), 8)),
                            (count, true) => w.labels.push((a, v(count - 1) as u64, 4)),
                            (count, false) => w.labels.extend((0..count).map(|i| (a + 4 * i as u64, v(i) as u64, 4u8))),
                        }
                    }
                    _ => {}
                },
                Op::Release(r) => match r.data_kind() {
                    1 => w.labels.push((r.address, r.data & 0xFFFF_FFFF, 4)),
                    2 => w.labels.push((r.address, r.data, 8)),
                    3 | 4 => w.labels.push((r.address, 0, 0)),
                    _ => {}
                },
                Op::Memory(Memory::Copy { destination: 0, .. }) => return Err("COPY_DATA to a register"),
                Op::Control(Control::Conditional { .. }) => return Err("COND_EXEC"),
                _ if opcode == op::INDIRECT_BUFFER => return Err("indirect buffer"),
                _ => {
                    if let Op::Draw(draw @ Draw::Indirect { .. }) = node.op {
                        w.st.note_unknown(&draw, &mut w.unknown);
                    }
                    if !Self::apply_state(&mut w.st, &mut w.stack, &node, &p) {
                        return Err("context state pop without push, or an unknown context state operation");
                    }
                }
            }
            cur = at + 4 * (n + 1);
        }
        Ok(false)
    }

    /// Diagnostics (`tune split_every`): ends the graphics queue's batch
    /// after every N commands recorded serially.
    fn split_if_due(&mut self) {
        let n = super::tune::split_every();
        if n == 0 || self.compute || self.par.is_some() {
            return;
        }
        if let Some(e) = self.exec.as_mut() {
            if e.serial_batch_len() as u64 >= n {
                SPLITS.fetch_add(1, Ordering::Relaxed);
                e.submit_for("split (diagnostics)");
            }
        }
    }

    /// Executes a draw (when GPU execution is enabled).
    /// A command of the serial run being watched (`RUN_EPOCHS`).
    fn note_run_epoch(&mut self) {
        if let Some((end, ep, t)) = self.run_watch {
            if self.cur_packet < end {
                RUN_EPOCHS[1].fetch_add(1, Ordering::Relaxed);
                if super::precache::epoch() as u32 == ep {
                    RUN_EPOCHS[2].fetch_add(1, Ordering::Relaxed);
                }
                RUN_EPOCHS[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            } else {
                self.run_watch = None;
            }
        }
    }

    fn draw(&mut self, args: super::exec::DrawArgs) {
        #[cfg(test)]
        DRAWN.with(|d| d.borrow_mut().push(args));
        if let Some(c) = &self.ir_check {
            c.draw(&args);
        }
        if super::replay_guest::active() {
            let mut digest = self.guest_work_digest(b"draw");
            let state = digest.value();
            digest.u32(args.count);
            digest.u32(args.instances);
            digest.u32(u32::from(args.index.is_some()));
            if let Some((address, size)) = args.index {
                digest.u64(address);
                digest.u32(size);
            }
            digest.u32(u32::from(args.base_vertex.is_some()));
            if let Some(vertex) = args.base_vertex { digest.u32(vertex as u32); }
            digest.u32(args.first_instance);
            digest.u32(u32::from(args.base_inst.is_some()));
            if let Some(instance) = args.base_inst { digest.u32(u32::from(instance)); }
            digest.u32(u32::from(args.gpu.is_some()));
            if let Some(address) = args.gpu { digest.u64(address); }
            self.guest_work_record("draw", state, digest);
        }
        // A patch list with the hull stage on: a tessellated draw (`draw_tess`).
        if self.reg(Space::Uc, 0x242) & 0x3F == 9 && self.reg(Space::Ctx, 0x2D5) & 4 != 0 && super::tune::tess() && super::hal::ready() && super::hal::caps().mesh_shader {
            if args.gpu.is_some_and(|a| self.exec.as_ref().is_some_and(|e| e.buffer_args_for(a))) {
                self.last_draw = super::exec::NEEDS_CPU_ARGS.into();
                return;
            }
            return self.draw_tess(args);
        }
        self.draw_plain(args)
    }

    /// A tessellated draw (`rdna::translate::tess`), in passes of up to `tess_tgs()`
    /// threadgroups: the merged LS-HS program as a dispatch (one workgroup per threadgroup of
    /// VGT_LS_HS_CONFIG.NUM_PATCHES patches), then the domain program over the pass's patches
    /// as a triangle list at tessellation factor 1. The registers both read are set for the
    /// pass and put back after it.
    fn draw_tess(&mut self, args: super::exec::DrawArgs) {
        use rdna::translate::tess::{self, Tess};
        let ls_hs = self.reg(Space::Ctx, 0x2D6);
        let tf = self.reg(Space::Ctx, 0x2DB);
        let stages = self.reg(Space::Ctx, 0x2D5);
        let (hw_ppt, in_cp, out_cp) = (ls_hs & 0xFF, (ls_hs >> 8) & 0x3F, (ls_hs >> 14) & 0x3F);
        // (A workgroup may hold fewer patches than the title's threadgroups: each has its own
        // off-chip slot, and the programs see only the relative patch ids and wave counts.)
        // Where the hull program's outputs for the title's count would pass its slot's end or meet
        // each other (`rdna::offchip`), a workgroup holds as many as fit.
        let sh_addr = |lo: u32| ((self.reg(Space::Sh, lo) as u64) << 8) | ((self.reg(Space::Sh, lo + 1) & 0xFF) as u64) << 40;
        let fit = tess_fit(sh_addr(0x148), sh_addr(0x108), hw_ppt, out_cp, 1 << tess_slot_log2());
        match fit {
            Some(n) if n < hw_ppt => TESS_FEWER.fetch_add(1, Ordering::Relaxed),
            Some(_) => 0,
            None => TESS_LAYOUT_UNKNOWN.fetch_add(1, Ordering::Relaxed),
        };
        let ppt = group_patches(fit.map_or(hw_ppt, |n| n.min(hw_ppt)), tess_ppt());
        if tess_new_config(ls_hs, tf, sh_addr(0x108)) {
            let how = fit.map_or("its slot's addresses not followed".to_string(), |n| format!("{n} fit its slot"));
            crate::info!("gpu[{}]: tessellated draws with VGT_LS_HS_CONFIG {ls_hs:#x}, VGT_TF_PARAM {tf:#x} and hull {:#x} ({hw_ppt} patches a threadgroup, {in_cp} control points in, {out_cp} out; {how}): {ppt} a workgroup (`DS_TESS_PPT`)", self.name, sh_addr(0x108));
        }
        let domain = tf & 3;
        let topology = (tf >> 5) & 7;
        let user_n = |rsrc2: u32| ((rsrc2 >> 1) & 0x1F) | ((rsrc2 >> 27) & 1) << 5;
        let hs_rsrc2 = self.reg(Space::Sh, 0x10B);
        let hs_user = user_n(hs_rsrc2);
        let ds_user = user_n(self.reg(Space::Sh, 0x8B));
        let per_instance = args.count.checked_div(in_cp).unwrap_or(0);
        // (More patches an instance than the domain pass can be told, `tess::ds_first`: the first instance alone is drawn.)
        let instanced = args.instances > 1 && per_instance <= tess::MOST_PER_INSTANCE;
        let patches = if instanced { per_instance.saturating_mul(args.instances) } else { per_instance };
        let why = if ppt == 0 || in_cp == 0 || out_cp == 0 {
            Some(format!("VGT_LS_HS_CONFIG {ls_hs:#x}"))
        } else if tess_too_long(patches, ppt, tess_tgs()) {
            Some(format!("{patches} patches, {ppt} a threadgroup: more than {TESS_MOST_PASSES} passes"))
        } else if args.gpu.is_some() {
            Some("indirect arguments".into())
        } else if domain == tess::DOMAIN_ISOLINE {
            Some("isoline domain".into())
        } else if hs_user > 32 || ds_user > 32 {
            Some(format!("user SGPRs: HS {hs_user}, DS {ds_user}"))
        } else {
            None
        };
        if let Some(why) = why {
            TESS_REFUSED.fetch_add(1, Ordering::Relaxed);
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::warn!("gpu[{}]: tessellated draw skipped ({why}; LS_HS_CONFIG {ls_hs:#x}, TF_PARAM {tf:#x})", self.name);
            }
            return;
        }
        // (Numbered through all instances, as the console fills its threadgroups.)
        if args.instances > 1 && !instanced {
            // (Its other instances are missing: counted with the draws left out.)
            TESS_REFUSED.fetch_add(1, Ordering::Relaxed);
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::warn!("gpu[{}]: tessellated draw of {} instances: the first alone is drawn ({per_instance} patches an instance, {} at most)", self.name, args.instances, tess::MOST_PER_INSTANCE);
            }
        }
        if patches == 0 {
            return;
        }
        let tf_bytes = if domain == tess::DOMAIN_TRI { 16 } else { 24 };
        let slot_log2 = tess_slot_log2();
        let base = Tess { mode: 0, ppt, in_cp, out_cp, domain, index_size: args.index.map_or(0, |(_, s)| s), param_sgpr: 0, slot_log2, tf_bytes, ccw: topology == 3, cull: false, instanced, level: 0, appended: false };
        // (The parameters follow a stage's user SGPRs where they fit: the 16 compute registers for
        // the hull pass, 32 for the domain pass; else they are appended to its data.)
        let hs = Tess { mode: tess::MODE_HS, param_sgpr: 8 + hs_user, ..base };
        let hs = Tess { appended: hs_user + hs.params() > 16, ..hs };
        // (The ring the hull stage writes its factors to, as the title gave it: with it the patches
        // it discards are left out. `DS_TESS_CULL=0`: drawn all the same.)
        let (tf_ring, offchip_slots) = {
            let t = crate::hle::libs::agcdriver::TESSELLATION.lock();
            // (VGT_HS_OFFCHIP_PARAM: the off-chip buffers, less one.)
            (t.tf_ring, (t.hs_offchip[1] as u32).saturating_add(1))
        };
        let ring = tf_ring.0;
        let cull = tess::ds_ring(ring).is_some() && tess_cull();
        // (The title's own bound on the factors, VGT_HOS_MAX_TESS_LEVEL, a float; NaN as 1.)
        let level = if cull { f32::from_bits(self.reg(Space::Ctx, 0x286)).ceil().max(1.0).min(tess_level() as f32) as u32 } else { 1 };
        let ds = Tess { mode: tess::MODE_DS, param_sgpr: 8 + ds_user, cull, level, ..base };
        let ds = Tess { appended: ds_user + ds.params() > 32, ..ds };
        {
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 4 {
                crate::info!("gpu[{}]: tessellated draw: {patches} patches ({per_instance} an instance) of {in_cp} control points (out {out_cp}), {ppt} a threadgroup, domain {domain}, topology {topology}, TF_PARAM {tf:#x}, HS user SGPRs {hs_user}, DS {ds_user}, off-chip slots of {} bytes; drawn with at most {} cells a side (VGT_HOS_MAX_TESS_LEVEL {}, `DS_TESS_LEVEL`; triangle patches as they are; without DS_TESS=1 the draws are skipped); USER_DATA_ADDR HS {:#x}:{:#x} GS {:#x}:{:#x}", self.name, 1u32 << slot_log2, ds.side(), f32::from_bits(self.reg(Space::Ctx, 0x286)), self.reg(Space::Sh, 0x103), self.reg(Space::Sh, 0x102), self.reg(Space::Sh, 0x83), self.reg(Space::Sh, 0x82));
            }
        }
        TESS_DRAWS.fetch_add(1, Ordering::Relaxed);
        TESS_INSTANCED.fetch_add(instanced as u64, Ordering::Relaxed);
        TESS_UNCULLED.fetch_add(!cull as u64, Ordering::Relaxed);
        TESS_APPENDED.fetch_add((hs.appended || ds.appended) as u64, Ordering::Relaxed);
        // (`DS_TESS_TRACE=1`, diagnosis: the hull stage's user data in its registers and at
        // USER_DATA_ADDR_HS, which a fused back half reloads its user SGPRs from.)
        if std::env::var_os("DS_TESS_TRACE").is_some() {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 6 {
                let a = (self.reg(Space::Sh, 0x102) as u64) | (self.reg(Space::Sh, 0x103) as u64) << 32;
                let regs: Vec<String> = (0..12).map(|i| format!("{:08x}", self.reg(Space::Sh, 0x10C + i))).collect();
                let ls: Vec<String> = (0..12).map(|i| format!("{:08x}", self.reg(Space::Sh, 0x14C + i))).collect();
                let mem: Vec<String> = if a >= 1 << 32 && crate::mem::mapped(a, 48) {
                    (0..12).map(|i| format!("{:08x}", unsafe { std::ptr::read_volatile(::platform::guestspace::host(a + 4 * i) as *const u32) })).collect()
                } else {
                    Vec::new()
                };
                crate::info!("gpu[{}]: tessellated draw: HS user regs {} | LS user regs {} | at USER_DATA_ADDR_HS {a:#x}: {}", self.name, regs.join(" "), ls.join(" "), mem.join(" "));
                // (The ring table that its words 2-3 name.)
                if crate::mem::mapped(a, 16) {
                    let t = unsafe { std::ptr::read_volatile(::platform::guestspace::host(a + 8) as *const u64) };
                    if t >= 1 << 32 && crate::mem::mapped(t, 256) {
                        let w: Vec<String> = (0..64).map(|i| format!("{:08x}", unsafe { std::ptr::read_volatile(::platform::guestspace::host(t + 4 * i) as *const u32) })).collect();
                        crate::info!("gpu[{}]: tessellated draw: table {t:#x}: {}", self.name, w.join(" "));
                    }
                }
            }
        }
        // The HS as a compute stage: its program (the merged one starts at the LS front half),
        // resources, user data and parameters in the compute registers.
        let wave = if (stages >> 21) & 1 != 0 { 32 } else { 64 };
        let threads = hs.threads(wave);
        let cs_regs: Vec<u32> = (0x204..0x250).collect();
        let saved_cs: Vec<u32> = cs_regs.iter().map(|&r| self.reg(Space::Sh, r)).collect();
        let ds_param_reg = 0x8C + ds_user;
        let saved_ds: Vec<u32> = (0..if ds.appended { 0 } else { ds.params() }).map(|k| self.reg(Space::Sh, ds_param_reg + k)).collect();
        let saved_prim = self.reg(Space::Uc, 0x242);
        let (index_lo, index_hi) = args.index.map_or((0, 0), |(a, _)| (a as u32, (a >> 32) as u32));
        let base_vertex = args.base_vertex.unwrap_or_else(|| (self.reg(Space::Uc, 0x24A).wrapping_add(self.reg(Space::Ctx, 0x102))) as i32);
        let tgs_all = patches.div_ceil(ppt);
        let per_pass = tess_tgs();
        let mut tg = 0;
        while tg < tgs_all {
            let tgs = per_pass.min(tgs_all - tg);
            let first = tg * ppt;
            let n = (tgs * ppt).min(patches - first);
            // The rings' slots it takes, from `base`: its threadgroups, and its draw's vertices,
            // are numbered from there and the first patch from as many before.
            let base = self.exec.as_mut().map_or(0, |e| e.hull_base(tgs, ppt * tf_bytes, offchip_slots, tf_ring.1));
            let skipped = base * ppt;
            let hs_first = first.wrapping_sub(skipped);
            let ds_first = if instanced { (first as i64 - skipped as i64).rem_euclid(per_instance as i64) as u32 } else { hs_first };
            for (r, v) in [(0x204, base), (0x205, 0), (0x206, 0)] {
                self.set_reg(Space::Sh, r, v);
            }
            self.hull_index = args.index.map_or((0, 0), |(a, s)| (a, per_instance as u64 * in_cp as u64 * s as u64));
            self.set_reg(Space::Sh, 0x20C, self.reg(Space::Sh, 0x148));
            self.set_reg(Space::Sh, 0x20D, self.reg(Space::Sh, 0x149));
            self.set_reg(Space::Sh, 0x212, self.reg(Space::Sh, 0x10A));
            // RSRC2: scratch as the HS's, no user SGPRs or workgroup ids of the compute layout
            // (the spec places them), LDS of 48 KiB (the translator's most).
            self.set_reg(Space::Sh, 0x213, (hs_rsrc2 & 1) | 96 << 15);
            self.set_reg(Space::Sh, 0x207, threads);
            self.set_reg(Space::Sh, 0x208, 1);
            self.set_reg(Space::Sh, 0x209, 1);
            // (Only 16 compute user registers: one with its parameters appended reads all its user
            // words from the hull stage's registers.)
            for i in 0..hs_user.min(16) {
                self.set_reg(Space::Sh, 0x240 + i, self.reg(Space::Sh, 0x10C + i));
            }
            let hs_params = [hs_first, n + skipped, index_lo, index_hi, base_vertex as u32, per_instance, 0, 0];
            if !hs.appended {
                for (k, &v) in hs_params.iter().take(hs.params() as usize).enumerate() {
                    self.set_reg(Space::Sh, 0x240 + hs_user + k as u32, v);
                }
            }
            let initiator = 1 | if wave == 32 { 1 << 15 } else { 0 };
            let mut hull_refused = false;
            if tess_passes() & 1 != 0 {
                super::shaders::with_tess_pass(hs.pack(), hs_params, || self.dispatch([base + tgs, 1, 1], initiator));
                hull_refused = self.exec.as_ref().is_some_and(|e| e.dispatch_refused);
            }
            for (r, v) in cs_regs.iter().zip(&saved_cs) {
                self.set_reg(Space::Sh, *r, *v);
            }
            // The DS over the pass's patches.
            let ds_params = [tess::ds_first(ds_first, instanced.then_some(per_instance)), tess::ds_ring(ring).unwrap_or(0), 0, 0, 0, 0, 0, 0];
            for (k, &v) in ds_params.iter().take(saved_ds.len()).enumerate() {
                self.set_reg(Space::Sh, ds_param_reg + k as u32, v);
            }
            self.set_reg(Space::Uc, 0x242, (saved_prim & !0x3F) | 4);
            let dargs = super::exec::DrawArgs { count: n * ds.verts_per_patch(), instances: 1, index: None, base_vertex: Some((skipped * ds.verts_per_patch()) as i32), first_instance: 0, base_inst: None, gpu: None };
            // (Not over a ring its hull pass did not fill: it holds another draw's patches, drawn
            // as surfaces of their own.)
            if hull_refused {
                TESS_HULL_REFUSED.fetch_add(1, Ordering::Relaxed);
            } else if tess_passes() & 2 != 0 {
                super::shaders::with_tess_pass(ds.pack(), ds_params, || self.draw_plain(dargs));
            }
            for (k, &v) in saved_ds.iter().enumerate() {
                self.set_reg(Space::Sh, ds_param_reg + k as u32, v);
            }
            self.set_reg(Space::Uc, 0x242, saved_prim);
            tg += tgs;
        }
    }

    /// The indices the hull pass being dispatched reads (address, bytes).
    pub(super) fn hull_index(&self) -> (u64, u64) {
        self.hull_index
    }

    fn draw_plain(&mut self, args: super::exec::DrawArgs) {
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::Draw);
        let _detail = super::timeline::detail("record: draw wrapper");
        if super::frameprobe::on() && self.name == "gpu-gfx" {
            super::frameprobe::command();
        }
        let laps = (!self.compute && super::tune::cp_classes()).then(|| {
            IDRAW_GROUP.with(|g| g.set(if !self.main_gfx { 2 } else if self.past_wait.is_some() { 1 } else { 0 }));
            Instant::now()
        });
        let _every = EveryLap(laps);
        self.note_run_epoch();
        if !super::exec::enabled() || self.exec_failed {
            self.note("draws are decoded but not rendered (set DS_GPU=1 to render them)");
            return;
        }
        self.relay_exec = false;
        if self.exec.is_none() {
            if !self.make_exec() {
                return;
            }
        }
        // Measurement: draws with the last draw's context registers (and
        // programs and primitive type), as a draw that took its targets,
        // dynamic state and pipeline from the last one could.
        let progs = (super::shaders::ngg_addr(self), super::shaders::ps_addr(self), self.reg(Space::Uc, 0x242));
        DRAW_STATE[0].fetch_add(1, Ordering::Relaxed);
        // (The context registers and the primitive type alone: `Exec::draw_same_ctx`.)
        let same_ctx = !self.ctx_dirty && progs.2 == self.last_draw_progs.2;
        if self.ctx_dirty || std::mem::take(&mut self.ps_dirty) || self.ps_epoch == 0 {
            self.ps_epoch = PS_EPOCH.fetch_add(1, Ordering::Relaxed) + 1;
        }
        let same = same_ctx && progs == self.last_draw_progs;
        if !self.ctx_dirty {
            DRAW_STATE[1].fetch_add(1, Ordering::Relaxed);
            if same {
                DRAW_STATE[2].fetch_add(1, Ordering::Relaxed);
            }
        }
        // Runs of such draws (batching candidates), by length.
        if same {
            self.same_run += 1;
        } else {
            note_draw_run(self.same_run);
            self.same_run = 1;
        }
        self.ctx_dirty = false;
        self.last_draw_progs = progs;
        super::xwait::note_command(&self.name);
        let mut e = self.exec.take().unwrap();
        e.draw_same = same;
        e.draw_same_ctx = same_ctx;
        e.ps_epoch = self.ps_epoch;
        float_mode_census(self, "ps", 0x00A);
        float_mode_census(self, "gs", 0x08A);
        float_mode_census(self, "hs", 0x10A);
        self.last_draw = e.draw(self, args);
        self.exec = Some(e);
        self.split_if_due();
    }

    /// Whether a packet leaves the draw state as the last draw had it (a
    /// repeat of that draw stays possible, `tune draw_repeat`): indexed
    /// indirect draws, plain NOPs, and register writes and loads and index
    /// or base settings that only write the values already there.
    fn keeps_repeat(&self, node: &Node, p: &dyn Fn(u64) -> u32) -> bool {
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::StateChange);
        match node.op {
            Op::Draw(Draw::Indirect { indexed: true, .. }) | Op::Nop => true,
            // (The _INDEX forms end a repeat, whatever they write.)
            Op::State(State::Set { bank, first, values }) => {
                matches!(node.opcode(), op::SET_CONTEXT_REG | op::SET_SH_REG | op::SET_UCONFIG_REG) && (0..values.count).all(|i| self.reg(Space::of(bank), first + i) == p(values.word(i)))
            }
            // {offset, value} pairs in memory, as `load_pairs` reads them.
            Op::State(State::Load { bank, address: a, pairs }) => {
                let k = pairs as u64;
                k <= 4096 && valid(a, 8 * k.max(1)) && (0..k).all(|i| unsafe { self.reg(Space::of(bank), rd32(a + 8 * i) & 0xFFFF) == rd32(a + 8 * i + 4) })
            }
            Op::State(State::IndexBase(a)) => self.index_base == a,
            Op::State(State::IndexCount(n)) => self.index_count == n,
            Op::State(State::Instances(n)) => self.num_instances == n,
            Op::State(State::DispatchIndirectBase(a)) => self.dispatch_indirect_base == a,
            Op::State(State::DrawIndirectBase(a)) => self.draw_indirect_base == a,
            _ => false,
        }
    }

    /// Whether an indexed indirect draw whose arguments the CPU reads hands
    /// the start instance over as Vulkan's first instance (`tune
    /// cpu_args_base`): no base-vertex word, a start-instance word among the
    /// vertex stage's user data, draw parameters, a vertex program not known
    /// to need the word on the CPU; not while a frame is captured.
    fn cpu_args_base_ok(&self, vtx_loc: u32, inst_loc: u32) -> bool {
        const GS_USER_DATA: u32 = 0x8C;
        super::tune::cpu_args_base()
            && vtx_loc == 0
            && (GS_USER_DATA..GS_USER_DATA + 32).contains(&inst_loc)
            && !self.exec_failed
            && !super::capture::capturing()
            && super::exec::enabled()
            && (super::hal::ready() && super::hal::caps().draw_parameters)
            && !super::shaders::cpu_args_program(super::shaders::ngg_addr(self))
    }

    /// An indexed indirect draw whose arguments the CPU read (`w`): the
    /// start instance as Vulkan's first instance, the vertex stage taking
    /// its user-data word from gl_BaseInstance (`tune cpu_args_base`); a
    /// repeat of the draw before when it can be (`tune draw_repeat`), else
    /// recorded in full; a vertex stage that needs the word on the CPU gets
    /// it in its register as before. The outcome.
    fn draw_cpu_args_base(&mut self, w: [u32; 5], sz: u32, inst_loc: u32) -> String {
        let _detail = super::timeline::detail("record: indirect draw arguments");
        const GS_USER_DATA: u32 = 0x8C;
        let index = (self.index_base + w[2] as u64 * sz as u64, sz);
        let laps = (!self.compute && super::tune::cp_classes()).then(Instant::now);
        if std::mem::take(&mut self.repeat_ok) && super::tune::draw_repeat() {
            // (The pass census: a repeat's time by its pass, `exec::pass_note` kind 3.)
            let census = super::exec::prog_census().then(|| (super::exec::pass_key(self), Instant::now()));
            if let Some(e) = self.exec.as_mut() {
                if e.draw_repeat_cpu(index, w[0], w[1], w[3] as i32, w[4]) {
                    if let Some(((depth, key), t)) = census {
                        super::exec::pass_note(e.prog_class(), depth, key, 3, t.elapsed().as_nanos() as u64);
                    }
                    // (Stage preparations made ahead for it are not used.)
                    let _ = self.take_ahead();
                    self.repeat_ok = true;
                    self.split_if_due();
                    idraw_part(2, laps);
                    return "drawn (repeating the draw before)".into();
                }
            }
        }
        let _full = FullLap(laps);
        self.draw(super::exec::DrawArgs { count: w[0], instances: w[1], index: Some(index), base_vertex: Some(w[3] as i32), first_instance: w[4], base_inst: Some((inst_loc - GS_USER_DATA) as u16), gpu: None });
        if self.last_draw == super::exec::NEEDS_CPU_ARGS {
            // The start instance in its register, as before.
            self.set_reg(Space::Sh, inst_loc, w[4]);
            self.draw(super::exec::DrawArgs { count: w[0], instances: w[1], index: Some(index), base_vertex: Some(w[3] as i32), first_instance: 0, base_inst: None, gpu: None });
            return std::mem::take(&mut self.last_draw).into_owned();
        }
        self.repeat_ok = super::tune::draw_repeat() && self.exec.as_ref().is_some_and(|e| e.repeat_ready());
        std::mem::take(&mut self.last_draw).into_owned()
    }

    /// Whether this (main) command processor is recording its own chunk of a
    /// parallel run (profile: draw kinds).
    pub(super) fn in_parallel_run(&self) -> bool {
        self.par.is_some()
    }

    /// The graphics CP's part of its stream for `tune ballast_at` bits 5-8
    /// (`exec::ballast_cp`): 5 past a label wait, 6 past a parallel run, 7
    /// its own chunk of a run, 8 the rest (serial); other executors none.
    pub(super) fn ballast_part(&self) -> u8 {
        if !self.main_gfx {
            0
        } else if self.past_wait.is_some() {
            5
        } else if self.past.is_some() {
            6
        } else if self.par.is_some() {
            7
        } else {
            8
        }
    }

    /// Whether this is the graphics queue's main command processor (not a
    /// parallel worker or a compute queue's).
    pub(super) fn is_main_gfx(&self) -> bool {
        self.main_gfx
    }

    /// The packet being executed (its address).
    pub(super) fn packet_addr(&self) -> u64 {
        self.cur_packet
    }

    /// START_INST_LOC for an indirect draw packet that names none (our Agc
    /// builders): the SH register of the bound primitive shader's
    /// instance-offset user SGPR (its shader object declares it, see
    /// `agc::instance_offset_slot`), else 0 (none: the start instance then
    /// stays part of the instance id, as in Vulkan).
    fn instance_offset_loc(&self) -> u32 {
        const GS_USER_DATA: u32 = 0x8C;
        crate::hle::libs::agc::instance_offset_slot(super::shaders::ngg_addr(self)).map_or(0, |s| GS_USER_DATA + s)
    }

    /// An indirect draw's base vertex and first instance as it is drawn with them (`firsts_taken`,
    /// `tune record_firsts`).
    fn record_firsts(&self, named: ir::Locations, base: i32, first: u32) -> (i32, u32) {
        if (base, first) == (0, 0) {
            return (0, 0);
        }
        let taken = firsts_taken(named, crate::hle::libs::agc::draw_slots(super::shaders::ngg_addr(self)));
        let untaken = [!taken[0] && base != 0, !taken[1] && first != 0];
        for (n, _) in FIRSTS_UNTAKEN.iter().zip(untaken).filter(|u| u.1) {
            n.fetch_add(1, Ordering::Relaxed);
        }
        if !super::tune::record_firsts() {
            return (base, first);
        }
        (if untaken[0] { 0 } else { base }, if untaken[1] { 0 } else { first })
    }

    /// The same for a draw whose record the GPU reads: `rdna::kernels::draw_args`' flags. (Its
    /// packet names no registers.)
    pub(super) fn args_flags(&self) -> u32 {
        if !super::tune::record_firsts() {
            return 0;
        }
        let [base, first] = firsts_taken(ir::Locations { base_vertex: 0, start_instance: 0 }, crate::hle::libs::agc::draw_slots(super::shaders::ngg_addr(self)));
        (if base { 0 } else { rdna::kernels::ARGS_NO_BASE }) | (if first { 0 } else { rdna::kernels::ARGS_NO_INSTANCE })
    }

    /// Why an indirect draw's arguments have to be read by the CPU (from 1: `exec::ARGS_REFUSED`),
    /// or 0. `slot`: the register its start instance goes to (`instance_offset_loc`).
    fn args_refused(&self, locations: ir::Locations, slot: u32) -> usize {
        if (locations.base_vertex, locations.start_instance) != (0, 0) {
            1
        } else if super::shaders::culls_primitives(super::shaders::ngg_addr(self)) && super::shaders::draws_fused(self) {
            // (A joined pair's triangles are assembled from arguments the CPU knows.)
            6
        } else if self.base_register() != 0 {
            // (The word goes into a register: the CPU has to know it.)
            1
        } else if self.reg(Space::Uc, 0x242) & 0x3F == 9 {
            // (A tessellated draw's passes are counted here: `draw_tess` leaves out one whose
            // arguments the CPU does not know.)
            2
        } else if slot != 0 && !self.cpu_args_base_ok(0, slot) {
            2
        } else if super::capture::capturing() || super::verify::args_check_on() {
            3
        } else {
            0
        }
    }

    /// The register an indirect draw's base vertex goes to where its packet names none
    /// (`base_in_register`); 0: none, the draw carries it.
    fn base_register(&self) -> u32 {
        let addr = super::shaders::ngg_addr(self);
        crate::hle::libs::agc::base_vertex_slot(addr).filter(|&s| base_in_register(addr, s)).map_or(0, |s| 0x8C + s)
    }

    /// `tune base_word`: puts an indirect draw's base vertex into the register its vertex program
    /// declares, where the packet names none, as the command processor does; whether it did: the
    /// draw's own is 0 then. A program need not add the whole word to its index: one takes the low
    /// 23 bits for its first vertex and the high 8 for an entry of its constants.
    fn put_base_word(&mut self, named: u32, bv: u32) -> bool {
        if named != 0 {
            return false;
        }
        let (r, v) = base_vertex_write(0, bv, &self.regs.sh, &self.regs.ctx);
        // (A word of 0 as well: the packet's draw before may have left its own.)
        if r != 0 && self.reg(Space::Sh, r) != v {
            // (A repeat of the draw before would read the word it had.)
            self.repeat_ok = false;
            self.set_reg(Space::Sh, r, v);
            BASE_WORDS.fetch_add(1, Ordering::Relaxed);
        }
        v != 0
    }

    /// Before an indirect draw whose packet names no base-vertex register (`base_vertex_write`).
    #[inline]
    fn clear_base_vertex(&mut self, named: u32) {
        let (r, v) = base_vertex_write(named, 0, &self.regs.sh, &self.regs.ctx);
        if named == 0 && r != 0 && self.reg(Space::Sh, r) != v {
            self.set_reg(Space::Sh, r, v);
        }
    }

    /// Whether an indexed indirect draw's arguments (`first` index, `count`
    /// indices) run past the bound index buffer (INDEX_BUFFER_SIZE, in
    /// indices; 0: not set, not checked). No draw the title makes does: past
    /// the buffer the hardware fetches index 0 (degenerate triangles at
    /// best).
    fn index_args_past(&self, w: &[u32; 5]) -> bool {
        self.index_count != 0 && w[2] as u64 + w[0] as u64 > self.index_count as u64
    }

    /// An indexed indirect draw's record at `a` as read (`w`), checked: such
    /// a record running past its index buffer (`index_args_past`) is words
    /// read before the title or the GPU wrote them (0.7-3.2 billion indices
    /// with float bit patterns for counts and base vertices, every time
    /// before a device loss of 2026-11-07 to 11-09: FINDINGS.md 2026-11-09;
    /// drawing them runs past the driver's timeout). It is read again for up
    /// to 2 ms (the title's CPU filling it meanwhile: drawn as it then
    /// reads), else the draw is dropped (None). Both counted, the first 16 of
    /// each logged.
    /// At a flip's end, with `DS_DROP_EMPTY_ARGS=check`: the empty records dropped in it read again
    /// once the work writing them completed (`sync_reads`), counting those that now draw
    /// (`ARGS_BEYOND[3]`). Each was read before this frame's culling wrote it, so its draw was lost
    /// (review GH-37, GH-40). Zero over a long drive shows the drop at once is safe.
    fn recheck_dropped(&mut self) {
        if !check_empty_args() {
            return;
        }
        let d: Vec<u64> = std::mem::take(&mut *DROPPED.lock());
        if d.is_empty() {
            return;
        }
        let reads: Vec<(u64, u64)> = d.iter().map(|&a| (a, 20)).collect();
        self.sync_reads(&reads);
        for a in d {
            // (Its memory may have been unmapped since: Codex C42.)
            if !guest_readable(a, 20) {
                DROP_CHECKS[1].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            DROP_CHECKS[0].fetch_add(1, Ordering::Relaxed);
            let n = unsafe { rd32(a) };
            if n != 0 {
                let k = ARGS_BEYOND[3].fetch_add(1, Ordering::Relaxed);
                if k < 16 {
                    crate::warn!("gpu[{}]: an empty indexed indirect record dropped at {a:#x} draws {n} indices at the flip: its draw was lost", self.name);
                }
            }
        }
    }

    fn checked_index_args(&self, a: u64, w: [u32; 5]) -> Option<[u32; 5]> {
        if !self.index_args_past(&w) {
            return Some(w);
        }
        if drop_empty_args() && empty_index_args(&w) {
            ARGS_BEYOND[2].fetch_add(1, Ordering::Relaxed);
            if check_empty_args() {
                let mut d = DROPPED.lock();
                if d.len() < 4096 {
                    d.push(a);
                } else {
                    DROP_CHECKS[2].fetch_add(1, Ordering::Relaxed);
                }
            }
            return None;
        }
        super::exec::watch_note(|| format!("{} (a guarded draw record read: {w:?})", self.name), a, 20);
        super::exec::watch_dump(&format!("the guarded record at {a:#x}"));
        let t0 = Instant::now();
        let mut now = w;
        while t0.elapsed() < std::time::Duration::from_millis(2) {
            std::hint::spin_loop();
            now = unsafe { [rd32(a), rd32(a + 4), rd32(a + 8), rd32(a + 12), rd32(a + 16)] };
            if !self.index_args_past(&now) {
                let n = ARGS_BEYOND[1].fetch_add(1, Ordering::Relaxed);
                if n < 16 {
                    crate::warn!(
                        "gpu[{}]: indexed indirect draw's arguments at {a:#x} (packet {:#x}) ran past its index buffer ({:#x}, {} indices) as {w:?} and read {now:?} after {} us: drawn so (the last wait passed: kind {}, function {}, on a GPU write {})",
                        self.name,
                        self.cur_packet,
                        self.index_base,
                        self.index_count,
                        t0.elapsed().as_micros(),
                        self.last_wait_kind as char,
                        self.last_wait_func,
                        self.last_wait_gpu
                    );
                }
                return Some(now);
            }
        }
        let n = ARGS_BEYOND[0].fetch_add(1, Ordering::Relaxed);
        if n < 16 {
            crate::warn!(
                "gpu[{}]: indexed indirect draw dropped at packet {:#x}: arguments at {a:#x} {w:?} (after 2 ms {now:?}) run past its index buffer ({:#x}, {} indices; the last wait passed: kind {}, function {}, on a GPU write {})",
                self.name,
                self.cur_packet,
                self.index_base,
                self.index_count,
                self.last_wait_kind as char,
                self.last_wait_func,
                self.last_wait_gpu
            );
        }
        None
    }

    /// A direct draw's arguments from its node and the state before it; None for 8-bit indices.
    fn direct_args(&self, draw: &Draw) -> Option<super::exec::DrawArgs> {
        let (count, index) = match *draw {
            Draw::Auto { count } => (count, None),
            Draw::Indexed { count, address } => (count, Some((address, self.index_size()?))),
            Draw::IndexOffset { count, first } => {
                let sz = self.index_size()?;
                (count, Some((self.index_base + first as u64 * sz as u64, sz)))
            }
            _ => return None,
        };
        Some(super::exec::DrawArgs { count, instances: self.num_instances, index, base_vertex: None, first_instance: 0, base_inst: None, gpu: None })
    }

    /// DRAW_INDIRECT_MULTI / DRAW_INDEX_INDIRECT_MULTI: draws described by
    /// consecutive argument records. gfx9+ layout (Mesa radeonsi and the Agc
    /// builders emit it): data offset; BASE_VTX_LOC; START_INST_LOC;
    /// DRAW_INDEX_LOC [15:0] | bit 30 count from memory | bit 31 draw index
    /// enable; count; count address lo/hi; stride; initiator. Each draw gets
    /// its base vertex, start instance and draw index in the user SGPRs the
    /// packet names. Returns the outcome summary.
    #[allow(clippy::too_many_arguments)]
    fn draw_indirect_multi(&mut self, indexed: bool, offset: u32, locations: ir::Locations, draw_index: ir::DrawIndex, max_count: u32, count_address: Option<u64>, stride: u32) -> String {
        let (vtx_loc, inst_loc) = (locations.base_vertex, locations.start_instance);
        let inst_loc = if inst_loc != 0 { inst_loc } else { self.instance_offset_loc() };
        self.clear_base_vertex(vtx_loc);
        let mut count = max_count;
        let mut count_src = format!("max {count}");
        MDI_PACKETS.fetch_add(1, Ordering::Relaxed);
        if let Some(ca) = count_address {
            MDI_COUNT_FROM_MEMORY.fetch_add(1, Ordering::Relaxed);
            // The count may have been written by earlier GPU work.
            self.sync_reads(&[(ca, 4)]);
            let mem = if guest_readable(ca, 4) { Some(unsafe { rd32(ca) }) } else { None };
            count_src = format!("max {count}, memory {ca:#x} = {mem:?}");
            count = mem.map_or(0, |m| count.min(m));
        }
        let capturing = super::capture::capturing();
        let mut subs: Vec<String> = Vec::new();
        let rec = Draw::record_bytes(indexed);
        let stride = if stride != 0 { stride as u64 } else { rec };
        {
            let first = self.draw_indirect_base + offset as u64;
            let ta = super::exec::draw::trace_args_addr();
            if ta != 0 && first & !0xFFF == ta & !0xFFF {
                let w: Vec<u32> = (0..(count.min(4) as u64 * stride / 4).max(5)).map(|k| first + 4 * k).filter(|&x| valid(x, 4)).map(|x| unsafe { rd32(x) }).collect();
                crate::info!("trace args {first:#x} [{}] for flip {}: multi ({count_src}, stride {stride}) {w:?} vs {:#x}", self.name, crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1, super::shaders::ngg_addr(self));
            }
        }
        if count_address.is_none() {
            let first = self.draw_indirect_base + offset as u64;
            if let Some(done) = self.draw_bundle(indexed, first, locations, inst_loc, draw_index, count, stride) {
                return done;
            }
        }
        // So may the arguments.
        if count > 0 {
            let first = self.draw_indirect_base + offset as u64;
            self.sync_reads(&[(first, (count.min(1 << 16) as u64 - 1) * stride + rec)]);
        }
        let size = if indexed { self.index_size() } else { Some(0) };
        let Some(sz) = size else {
            self.note("draws with 8-bit indices are not rendered yet");
            return "not executed (8-bit indices)".into();
        };
        let (mut drawn, mut outcome) = (0u32, String::new());
        for i in self.multi_draw_at(self.cur_packet)..count.min(1 << 16).min(self.multi_to) {
            let a = self.draw_indirect_base + offset as u64 + i as u64 * stride;
            if !guest_readable(a, rec) {
                break;
            }
            let w = unsafe { [rd32(a), rd32(a + 4), rd32(a + 8), rd32(a + 12), if indexed { rd32(a + 16) } else { 0 }] };
            if capturing && (subs.len() < 8 || super::capture::all_args()) {
                subs.push(format!("{:?}", &w[..rec as usize / 4]));
            }
            let w = if indexed {
                match self.checked_index_args(a, w) {
                    Some(w) => w,
                    None => continue,
                }
            } else {
                w
            };
            self.ir_record(a, w);
            let (args, bv, si) = if indexed {
                (super::exec::DrawArgs { count: w[0], instances: w[1], index: Some((self.index_base + w[2] as u64 * sz as u64, sz)), base_vertex: Some(w[3] as i32), first_instance: w[4], base_inst: None, gpu: None }, w[3], w[4])
            } else {
                (super::exec::DrawArgs { count: w[0], instances: w[1], index: None, base_vertex: Some(w[2] as i32), first_instance: w[3], base_inst: None, gpu: None }, w[2], w[3])
            };
            if vtx_loc != 0 {
                self.set_reg(Space::Sh, vtx_loc, bv);
            }
            let mut args = args;
            let bv = if self.put_base_word(vtx_loc, bv) { 0 } else { bv };
            let (base, first) = self.record_firsts(locations, bv as i32, si);
            (args.base_vertex, args.first_instance) = (Some(base), first);
            if inst_loc != 0 {
                self.set_reg(Space::Sh, inst_loc, si);
                args.first_instance = 0;
            }
            if let Some((loc, v)) = draw_index.register(i) {
                self.set_reg(Space::Sh, loc, v);
            }
            if args.count == 0 || args.instances == 0 {
                continue;
            }
            self.draw(args);
            // Stopped at this draw (a worker, or a stretch recorded past a wait or a run): it and
            // the rest are executed once more, by the main command processor; not those before it.
            if self.exec.as_ref().is_some_and(|e| e.stopped) {
                self.note_multi_stop(drawn);
                self.multi_first = (self.cur_packet, i);
                break;
            }
            drawn += 1;
            MDI_DRAWS.fetch_add(1, Ordering::Relaxed);
            outcome = std::mem::take(&mut self.last_draw).into_owned();
        }
        let detail = if capturing { format!(" [count {count_src}, stride {stride}, args {}]", subs.join(" ")) } else { String::new() };
        format!("{drawn} of {count} draws ({}){detail}", if drawn > 0 { outcome } else { "none".into() })
    }

    /// Recording stopped at a multi-draw packet's draw after `before` of its draws were
    /// recorded: execution goes on at that draw (`multi_first`).
    fn note_multi_stop(&self, before: u32) {
        let c = &MDI_STOPS;
        c[0].fetch_add(1, Ordering::Relaxed);
        if before == 0 {
            return;
        }
        c[1].fetch_add(1, Ordering::Relaxed);
        c[2].fetch_add(before as u64, Ordering::Relaxed);
        // (CB_TARGET_MASK's nibble and CB_BLENDn_CONTROL's enable.)
        let mask = self.reg(Space::Ctx, 0x8E);
        if (0..8).any(|i| mask >> (4 * i) & 0xF != 0 && self.reg(Space::Ctx, 0x1E0 + i) >> 30 & 1 != 0) {
            c[3].fetch_add(1, Ordering::Relaxed);
            c[4].fetch_add(before as u64, Ordering::Relaxed);
        }
    }

    /// Smallest and largest index of `count` indices from `start` of the
    /// bound index buffer, and the first ones (frame captures).
    fn index_range(&self, start: u32, count: u32) -> String {
        let Some(sz) = self.index_size() else { return String::new() };
        let a = self.index_base + start as u64 * sz as u64;
        let n = count.min(1 << 20) as u64;
        if n == 0 || !guest_readable(a, n * sz as u64) {
            return " indices unreadable".into();
        }
        let get = |i: u64| unsafe { if sz == 2 { (rd32((a + 2 * i) & !3) >> (((a + 2 * i) & 2) * 8)) & 0xFFFF } else { rd32(a + 4 * i) } };
        let (mut lo, mut hi) = (u32::MAX, 0);
        for i in 0..n {
            let v = get(i);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let head: Vec<String> = (0..n.min(6)).map(|i| get(i).to_string()).collect();
        format!(" indices {lo}..{hi} [{}]", head.join(" "))
    }

    /// Whether a packet with the predicate bit executes under the current
    /// SET_PREDICATION state, and what the predicate read (None: no
    /// predication). ZPASS / PRIMCOUNT: begin/end counter pairs (16 bytes per
    /// render backend, bit 63 valid); BOOL64 / BOOL32: a value in memory.
    fn pred_value(&self) -> Option<(bool, String)> {
        let pr = self.pred?;
        let (visible, what) = match pr.op {
            // (Not from memory: its counters may still be on their way there, `zpass_dump`.)
            1 => (true, "zpass: every query reads visible".into()),
            2 => {
                if !guest_readable(pr.addr, 16 * 16) {
                    return Some((true, format!("primitive counts {:#x} unreadable", pr.addr)));
                }
                let (mut sum, mut valid) = (0u64, 0);
                for rb in 0..16u64 {
                    let (b, e) = unsafe { (rd64(pr.addr + 16 * rb), rd64(pr.addr + 16 * rb + 8)) };
                    if b >> 63 != 0 && e >> 63 != 0 {
                        valid += 1;
                        sum += (e & !(1 << 63)).wrapping_sub(b & !(1 << 63));
                    }
                }
                (sum > 0, format!("primitive counts {sum} ({valid} valid pairs)"))
            }
            3 => {
                let v = if guest_readable(pr.addr, 8) { unsafe { rd64(pr.addr) } } else { 0 };
                (v != 0, format!("bool64 {v:#x}"))
            }
            4 => {
                let v = if guest_readable(pr.addr, 4) { unsafe { rd32(pr.addr) } } else { 0 };
                (v != 0, format!("bool32 {v:#x}"))
            }
            o => return Some((true, format!("op {o}"))),
        };
        Some((if pr.cond == 1 { visible } else { !visible }, what))
    }

    /// Whether a predicated draw or dispatch is skipped (`pred_value`), counted in `PRED_SEEN`.
    fn pred_counted(&self) -> bool {
        let v = self.pred_value();
        let kind = match self.pred {
            None => 0,
            Some(p) => (p.op as usize).min(5),
        };
        let skip = matches!(v, Some((false, _)));
        PRED_SEEN[kind][skip as usize].fetch_add(1, Ordering::Relaxed);
        skip
    }

    /// Index size in bytes (VGT_INDEX_TYPE), None for 8-bit indices.
    fn index_size(&self) -> Option<u32> {
        match self.reg(Space::Uc, guest_gpu::opcodes::REG_VGT_INDEX_TYPE) & 3 {
            0 => Some(2),
            1 => Some(4),
            _ => None,
        }
    }

    fn note(&mut self, what: &'static str) {
        if self.notes_seen.insert(what) {
            crate::info!("gpu[{}]: {what}", self.name);
        }
    }

    fn set_reg(&mut self, space: Space, index: u32, value: u32) {
        if self.write_reg(space, index, value) {
            note_high(space, index as usize);
        }
    }

    /// Writes a register, with its dirty bits and diagnostics. True when
    /// the index is in the register file (`note_high` can cover a packet).
    pub(super) fn write_reg(&mut self, space: Space, index: u32, value: u32) -> bool {
        if space == Space::Ctx && traced_ctx_reg(index) {
            trace_ctx_write(&self.name, index, value, self.cur_packet);
        }
        if super::frameprobe::on() && self.name == "gpu-gfx" {
            super::frameprobe::reg_written(match space {
                Space::Ctx => 0,
                Space::Sh => 1,
                Space::Uc => 2,
            }, index);
        }
        let (v, n) = match space {
            Space::Ctx => (&mut self.regs.ctx, CTX_DWORDS),
            Space::Sh => (&mut self.regs.sh, SH_DWORDS),
            Space::Uc => (&mut self.regs.uc, UC_DWORDS),
        };
        if (index as usize) < n {
            if space == Space::Ctx && v[index as usize] != value {
                self.ctx_dirty = true;
            }
            if space == Space::Sh && (0x08..0x2C).contains(&index) && v[index as usize] != value {
                self.ps_dirty = true;
            }
            #[cfg(gpu_metal)]
            if let Some(s) = self.stage_cache.as_mut().filter(|_| v[index as usize] != value) {
                let mut stages = s.masks.mask(space, index);
                if s.perdraw && space == Space::Sh {
                    for kind in [super::shaders::StageKind::Vertex, super::shaders::StageKind::Pixel] {
                        let base = super::shaders::draw_user_base(kind);
                        if (base..base + 32).contains(&index) {
                            stages &= !(1 << kind as u8);
                        }
                    }
                }
                s.epochs[0] += u64::from(stages & 1);
                s.epochs[1] += u64::from(stages >> 1);
            }
            v[index as usize] = value;
        }
        if let Some(c) = &mut self.ir_check {
            c.register_written(space, index, value);
        }
        (index as usize) < n
    }

    pub fn num_instances(&self) -> u32 {
        self.num_instances
    }

    pub fn reg(&self, space: Space, index: u32) -> u32 {
        let v = match space {
            Space::Ctx => &self.regs.ctx,
            Space::Sh => &self.regs.sh,
            Space::Uc => &self.regs.uc,
        };
        v.get(index as usize).copied().unwrap_or(0)
    }

    /// Register read by absolute byte address (COPY_DATA/WRITE_DATA register forms).
    fn reg_by_addr(&self, a: u32) -> u32 {
        match a {
            0x28000..=0x2FFFF => self.reg(Space::Ctx, (a - CTX_BASE) / 4),
            0xB000..=0xBFFF => self.reg(Space::Sh, (a - SH_BASE) / 4),
            0x30000..=0x3FFFF => self.reg(Space::Uc, (a - UC_BASE) / 4),
            _ => 0,
        }
    }

    /// Command buffer words or a waited label [a, a+bytes) the command
    /// processor is about to read from guest memory. With homes for reads
    /// (`tune home_reads`) their pages are noted, so that no such home is
    /// made over them (the title's command data shares pools that GPU work
    /// writes: queue 0x50's 4.9 MB particle pools at the 5-3 load, whose
    /// homes held the GPU's writes while the CP ran the guest memory's older
    /// packets and the queues waited on labels in a cycle, 2026-10-24);
    /// GPU-written parts of a home over them are written back first and
    /// waited for.
    fn before_fetch(&mut self, a: u64, bytes: u64) {
        if bytes == 0 {
            return;
        }
        super::homes::note_cp_code(a, bytes);
        if super::homes::any_stale(&[(a, bytes)]) {
            if let Some(e) = self.exec.as_mut() {
                e.flush_if_writes(&[(a, bytes)]);
            }
        }
    }

    /// Executes a command buffer (`size` dwords at `addr`). Small buffers (up
    /// to `FETCH_DWORDS`) are copied when execution starts, as the hardware's
    /// prefetch would have fetched them (a CPU rewrite of a started buffer is
    /// not seen; `DS_CP_FETCH=0` reads them lazily). Larger buffers are read
    /// as they execute: titles patch submitted frame command buffers until
    /// the GPU reaches the patched packets (copying them at submission broke
    /// rendering).
    pub fn run(&mut self, addr: u64, size: u32) {
        let _cpu = super::cpu_profile::scope(super::cpu_profile::Part::PacketLoop);
        if self.depth > 8 {
            crate::error!("gpu[{}]: indirect buffer nesting too deep at {addr:#x}", self.name);
            return;
        }
        if self.list_dumped {
            self.list_dump_after(addr, size);
        }
        self.depth += 1;
        let mut cur = addr;
        let mut end = addr + 4 * size as u64;
        if self.depth == 1 {
            self.region = (addr, end);
        }
        if self.shape() {
            crate::info!("cb shape: enter {addr:#x} ({size} dwords), depth {}, next in submission {}{}", self.depth, self.next_in_submission, self.held_tag());
        }
        self.before_fetch(addr, 4 * size as u64);
        let mut f = Fetched::new(addr, size);
        if cb_census_on() {
            self.cb_note(addr, size);
        }
        // Time by packet class (the graphics queue; `tune cp_classes`).
        let classes = !self.compute && super::tune::cp_classes();
        if classes && !f.words.is_empty() {
            SERIAL_WHY[8].fetch_add(1, Ordering::Relaxed);
        }
        let acb_ops = self.compute && super::tune::cp_classes() && self.name.strip_prefix("gpu-acb").and_then(|h| u64::from_str_radix(h.trim_start_matches("0x"), 16).ok()) == Some(super::tune::cp_classes_acb());
        loop {
            let _cpu = super::cpu_profile::scope(super::cpu_profile::Part::PacketLoop);
            let decode = super::timeline::detail("record: packet decode and scheduling");
            if cur >= end {
                // Past a run, the buffer's end is a stop (what was recorded
                // past it may be recorded again, from the run's end), unless
                // the submission's next buffer goes on with it.
                if (self.past.is_some() || self.past_wait.is_some()) && !self.past_goes_on() {
                    self.held_stop("buffer end", cur);
                    match self.settle_held() {
                        Some(c) if c < end => {
                            cur = c;
                            continue;
                        }
                        _ => {}
                    }
                }
                break;
            }
            // The next chunk of a parallel run: collected here.
            if let Some(pr) = &self.par {
                let here = (cur, self.multi_draw_at(cur));
                if pr.starts[pr.next] == here {
                    let t = class_start(classes);
                    cur = self.par_collect();
                    class_end(8, t);
                    continue;
                }
                if here > pr.starts[pr.next] {
                    // Execution left the run's packets.
                    self.par_cancel();
                }
            }
            if super::shutting_down() {
                // Process shutdown releases label waits: the work behind
                // them would run without its inputs. Nothing more runs.
                break;
            }
            if self.held.is_some() && self.held_halted(cur) {
                if self.past.is_some() || self.past_wait.is_some() {
                    match self.settle_held() {
                        Some(c) => {
                            cur = c;
                            continue;
                        }
                        None => break,
                    }
                }
                break;
            }
            if let Some(w) = self.past_wait.as_deref_mut() {
                w.ticks += 1;
                if w.ticks % 8 == 0 && self.past_wait_passes() {
                    self.held_stop("promised", cur);
                    match self.settle_held() {
                        Some(c) => {
                            cur = c;
                            continue;
                        }
                        None => break,
                    }
                }
            }
            if !valid(cur, 4) {
                crate::error!("gpu[{}]: command pointer {cur:#x} outside guest memory", self.name);
                break;
            }
            let h = f.rd(cur);
            let header = Header::new(h);
            let n = match header.framing() {
                Framing::Packet { payload } => payload,
                Framing::Filler => {
                    cur += 4;
                    continue;
                }
                Framing::Registers { payload } => {
                    // Type-0: base register + (count + 1) values.
                    cur += 4 * (payload + 1);
                    self.note("type-0 packet skipped");
                    continue;
                }
                Framing::Bad => {
                    crate::error!("gpu[{}]: bad packet header {h:#010x} at {cur:#x}{}", self.name, words_around(cur));
                    break;
                }
            };
            let opcode = header.opcode();
            self.packet_end = end;
            let next = cur + 4 * (n + 1);
            if next > end + 4 * 0x4000 || !valid(cur, 4 * (n + 1)) {
                crate::error!("gpu[{}]: packet {opcode:#x} at {cur:#x} overruns its buffer", self.name);
                break;
            }
            // (The rest of a multi-draw packet begins no run.)
            let skip = self.par_skip.0 == end && cur < self.par_skip.1 || self.multi_draw_at(cur) != 0;
            if self.past.is_some() && self.par.is_none() && !skip && self.begins_run(opcode) && h & 1 == 0 && f.words.is_empty() && !f.live && super::par::workers() > 0 && self.plan_ahead(&f, cur, end) {
                // The next parallel run: planned once this one is collected.
                self.held_stop("next run", cur);
                match self.past_settle() {
                    Some(c) => {
                        cur = c;
                        continue;
                    }
                    None => break,
                }
            }
            if self.par.is_none() && !skip && self.begins_run(opcode) && h & 1 == 0 && f.words.is_empty() && !f.live && self.exec.is_some() && (self.held.is_none() || self.held_runs_ok()) && (if self.compute { compute_workers() > 0 } else { super::par::workers() > 0 }) && !super::capture::capturing() {
                let t = class_start(classes);
                self.par_plan(&f, cur, end);
                class_end(7, t);
                if self.par.is_some() && !is_command(opcode) {
                    RUNS_AT_MULTI.fetch_add(1, Ordering::Relaxed);
                }
                // With a whole-run handoff the first packet belongs to worker 0. Return to
                // the collect/look-ahead path before executing it here (never emit twice).
                if self.par.as_ref().is_some_and(|p| p.starts[p.next] == (cur, 0)) {
                    continue;
                }
                // (Held: planning stopped the stretch before this command.)
                if self.held.is_some() && self.par.is_none() && self.held_halted(cur) {
                    match self.settle_held() {
                        Some(c) => {
                            cur = c;
                            continue;
                        }
                        None => break,
                    }
                }
            }
            PACKETS.fetch_add(1, Ordering::Relaxed);
            if self.main_gfx && !self.compute && self.par.is_none() && op_census_on() {
                op_census(opcode, self.depth, self.held_refuses(&f.node(cur, h, n)));
            }
            // (The packets between state: commands, and what orders them with its words.)
            if !is_state(opcode) && opcode != op::NOP && self.shape() {
                let words: Vec<u32> = if is_command(opcode) { Vec::new() } else { (0..n.min(8)).map(|i| f.rd(cur + 4 * (1 + i))).collect() };
                crate::info!("cb shape: packet {} at {cur:#x} {words:x?}{}", op_name(opcode), self.held_tag());
            }
            self.cur_packet = cur;
            if super::exec::replay_census_on() {
                super::exec::CUR_PACKET.with(|c| c.set(cur));
            }
            self.cur_opcode = opcode;
            if self.main_gfx && !self.compute && super::hscensus::on() {
                self.hs_census_packet(&f.node(cur, h, n));
            }
            // The packet as the CP fetches it on reaching it, before it
            // executes: handlers that wait (for GPU work, a label, a display
            // buffer) read their arguments as fetched. Read after the wait,
            // they came from what the title had written into the buffer
            // meanwhile: a FLIP (which waits for the work before it) took its
            // arguments from the rewritten buffer while its first dwords had
            // been read before, the flip failed, and the next frame waited for
            // its display buffer forever (runs 20261012-195508, -191738).
            let mut pk = [0u32; PACKET_FETCH];
            let fetched = if f.words.is_empty() { (n as usize).min(PACKET_FETCH) } else { 0 };
            for (i, w) in pk.iter_mut().enumerate().take(fetched) {
                *w = f.rd(cur + 4 * (1 + i as u64));
            }
            let p = |i: u64| if (i as usize) < fetched { pk[i as usize] } else { f.rd(cur + 4 * (1 + i)) };
            let command = matches!(
                opcode,
                op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT
            );
            if command && !self.ahead.is_empty() {
                // The preparations made ahead for this command (another one
                // first: execution took another path than the scan).
                if self.ahead.front().is_some_and(|c| c.at == cur) {
                    let c = self.ahead.pop_front().unwrap();
                    *self.cur_ahead.borrow_mut() = c.stages;
                } else {
                    self.drop_ahead();
                }
            } else if !command
                && !self.ahead.is_empty()
                && !matches!(
                    opcode,
                    op::NOP
                        | op::SET_CONTEXT_REG
                        | op::SET_CONTEXT_REG_INDEX
                        | op::SET_SH_REG
                        | op::SET_SH_REG_INDEX
                        | op::SET_UCONFIG_REG
                        | op::SET_UCONFIG_REG_INDEX
                        | op::LOAD_UCONFIG_REG
                        | op::LOAD_CONTEXT_REG_INDEX
                        | op::LOAD_SH_REG_INDEX
                        | op::INDEX_TYPE
                        | op::INDEX_BASE
                        | op::INDEX_BUFFER_SIZE
                        | op::NUM_INSTANCES
                        | op::CONTEXT_CONTROL
                        | op::SET_BASE
                )
                // Preparations made past GPU-side synchronization, CP writes
                // and label waits (`scan_through`) are checked when used.
                && !matches!(opcode, op::EVENT_WRITE | op::ACQUIRE_MEM | op::RELEASE_MEM | op::WRITE_DATA | op::WAIT_REG_MEM | op::WAIT_REG_MEM64)
            {
                self.drop_ahead();
            }
            if super::capture::capturing() {
                // Synchronization and memory packets in frame captures.
                let name = match opcode {
                    op::WAIT_REG_MEM => Some("WAIT_REG_MEM"),
                    op::WAIT_REG_MEM64 => Some("WAIT_REG_MEM64"),
                    op::WRITE_DATA => Some("WRITE_DATA"),
                    op::RELEASE_MEM => Some("RELEASE_MEM"),
                    op::EVENT_WRITE => Some("EVENT_WRITE"),
                    op::ACQUIRE_MEM => Some("ACQUIRE_MEM"),
                    op::DMA_DATA => Some("DMA_DATA"),
                    op::COPY_DATA => Some("COPY_DATA"),
                    op::COND_EXEC => Some("COND_EXEC"),
                    op::INDIRECT_BUFFER => Some("INDIRECT_BUFFER"),
                    op::PFP_SYNC_ME => Some("PFP_SYNC_ME"),
                    op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT | op::SET_SH_REG | op::SET_CONTEXT_REG | op::SET_UCONFIG_REG => None,
                    _ if std::env::var("DS_CAPTURE_ALL_PACKETS").ok().as_deref() == Some("1") => Some("PACKET"),
                    _ => None,
                };
                if let Some(name) = name {
                    let args: Vec<String> = (0..n.min(8)).map(|i| format!("{:08x}", p(i))).collect();
                    super::capture::packet(self, &format!("{name} {opcode:#x} @{cur:#x} [{}]", args.join(" ")));
                }
            }
            if acb_ops && command {
                let k = if self.par.is_some() {
                    14
                } else if !f.words.is_empty() {
                    0
                } else if f.live {
                    1
                } else if self.par_skip.0 == end && cur < self.par_skip.1 {
                    match self.par_skip_n {
                        0 | 1 => 2,
                        2..=7 => 3,
                        8..=31 => 4,
                        32..=127 => 5,
                        _ => 6,
                    }
                } else if self.held.is_some() {
                    12
                } else if !super::capture::capturing() && self.exec.is_some() {
                    13
                } else {
                    7
                };
                SERIAL_WHY_ACB[k].fetch_add(1, Ordering::Relaxed);
            }
            // (Multi-draws are commands here too; they stood under the effects, their draws nowhere.)
            let records = if classes && self.run_multi(opcode) {
                match ir::decode(cur, h, n, &p).op {
                    Op::Draw(Draw::IndirectMulti { max_count, .. }) => Some(max_count.min(1 << 16) as u64),
                    _ => None,
                }
            } else {
                None
            };
            if classes && (command || records.is_some()) && self.par.is_none() {
                let k = if !f.words.is_empty() {
                    0
                } else if f.live {
                    1
                } else if self.par_skip.0 == end && cur < self.par_skip_from {
                    15
                } else if self.par_skip.0 == end && cur < self.par_skip.1 {
                    match self.par_skip_n {
                        0 | 1 => 2,
                        2..=7 => 3,
                        8..=31 => 4,
                        32..=127 => 5,
                        _ => 6,
                    }
                } else if !self.begins_run(opcode) {
                    14
                } else if self.past.is_some() {
                    9
                } else if self.past_wait.is_some() {
                    10
                } else if header.predicated() {
                    11
                } else if self.held.is_some() {
                    12
                } else if !super::capture::capturing() && self.exec.is_some() {
                    13
                } else {
                    7
                };
                SERIAL_WHY[k].fetch_add(1, Ordering::Relaxed);
                SERIAL_WHY_DRAWS[k].fetch_add(records.unwrap_or(1), Ordering::Relaxed);
                if let Some(r) = records {
                    SERIAL_MULTI[0].fetch_add(1, Ordering::Relaxed);
                    SERIAL_MULTI[1].fetch_add(r, Ordering::Relaxed);
                }
            }
            let dispatch = matches!(opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT);
            let mut origin: Option<usize> = None;
            if classes && command && !dispatch && self.main_gfx {
                let k = if self.stop_rest.0 == cur {
                    // (The packet its worker stopped at: the command processor resumes there.)
                    4
                } else if self.stop_rest.0 <= cur && cur < self.stop_rest.1 {
                    1
                } else if self.par.is_some() {
                    0
                } else if self.par_skip.0 == end && cur < self.par_skip.1 {
                    2
                } else {
                    3
                };
                DRAW_ORIGIN[k].fetch_add(1, Ordering::Relaxed);
                origin = Some(k);
            }
            let t_origin = class_start(origin.is_some());
            let class = if command || records.is_some() {
                (if self.par.is_some() { 0 } else { 2 }) + dispatch as usize
            } else if is_state(opcode) {
                5
            } else if opcode == op::NOP {
                6
            } else {
                4
            };
            let t = class_start(classes && opcode != op::INDIRECT_BUFFER);
            let ta = class_start(acb_ops && opcode != op::INDIRECT_BUFFER);
            let tw = class_start(classes && self.past_wait.is_some() && opcode != op::INDIRECT_BUFFER);
            // A label wait that blocks prepares the stages after it meanwhile
            // (`tune wait_ahead`).
            if matches!(opcode, op::WAIT_REG_MEM | op::WAIT_REG_MEM64) && !f.live && self.exec.is_some() && self.held.is_none() && super::tune::wait_ahead_for(self.compute) {
                self.wait_ctx = Some((f.clone(), next, end));
            }
            // A dispatch whose pipeline turns out missing scans the commands
            // after it for more first uses (`tune compile_ahead`).
            // (And a draw whose pipeline turns out missing and waits for it: `prefetch_gfx`.)
            if command && !f.live && ((dispatch && super::compile::at_first_uses()) || (matches!(opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI) && super::compile::gfx_ahead())) {
                self.compile_ctx.set(Some((f.base, next, end)));
            }
            let node = ir::decode(cur, h, n, &p);
            if self.held.is_some() {
                if let Some(why) = self.held_refuses(&node) {
                    self.held_stop(why, cur);
                    // Past a run or a wait: the packet runs once what was
                    // recorded past it is settled.
                    if self.past.is_some() || self.past_wait.is_some() {
                        match self.settle_held() {
                            Some(c) => {
                                cur = c;
                                continue;
                            }
                            None => break,
                        }
                    }
                    break;
                }
            }
            drop(decode);
            // (What a scan inside a called buffer goes on with.)
            let call = matches!(node.op, Op::Control(Control::Buffer { chain: false, .. }));
            if call {
                self.callers.push((!f.live).then_some((next, end)));
            }
            // (The run's next chunk begins inside this packet: up to its draw here.)
            let cut = self.par.as_ref().map(|p| p.starts[p.next]).filter(|s| s.0 == cur && s.1 != 0);
            self.multi_to = cut.map_or(u32::MAX, |s| s.1);
            let entered = self.multi_draw_at(cur);
            let flow = self.packet(&node, &p);
            self.multi_to = u32::MAX;
            if call {
                self.callers.pop();
            }
            self.wait_ctx = None;
            self.compile_ctx.set(None);
            class_end(class, t);
            if let (Some(k), Some((t0, w0))) = (origin, t_origin) {
                let waited = super::timeline::waited_ns().saturating_sub(w0);
                DRAW_ORIGIN_NS[k][0].fetch_add((t0.elapsed().as_nanos() as u64).saturating_sub(waited), Ordering::Relaxed);
                DRAW_ORIGIN_NS[k][1].fetch_add(waited, Ordering::Relaxed);
            }
            acb_op_end(opcode, ta);
            stretch_op_end(opcode, tw);
            if self.held.is_some() {
                // Stopped inside it: it and what follows are left to the
                // main command processor; done: what follows.
                let stopped = self.exec.as_ref().is_some_and(|e| e.stopped) || self.held.as_ref().is_some_and(|h| h.stop.is_some());
                if command && !stopped {
                    if let Some(h) = self.held.as_mut() {
                        h.commands += 1;
                    }
                }
                if self.held_halted(cur) {
                    if self.past.is_some() || self.past_wait.is_some() {
                        match self.settle_held() {
                            Some(c) => {
                                cur = c;
                                continue;
                            }
                            None => break,
                        }
                    }
                    break;
                }
            }
            if command {
                // Preparations of this command that it did not take.
                for s in self.take_ahead().iter().flatten() {
                    s.cancel();
                }
            }
            // (Past a label wait, the queue asking waits for what follows the
            // wait in any case: it gets the label when the stretch settles.)
            let small_reg_packet = n <= 16 && matches!(opcode, op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX | op::SET_SH_REG | op::SET_SH_REG_INDEX | op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX);
            if self.past.is_some() && self.exec.as_mut().is_some_and(|e| e.submit_requested(small_reg_packet) || e.held_label_requested()) {
                // Another queue waits for a label written past the run (in
                // the recording batch or one closed and held since).
                self.held_stop("label", next);
                match self.settle_held() {
                    Some(c) => {
                        cur = c;
                        continue;
                    }
                    None => break,
                }
            }
            if self.held.is_none() && self.exec.as_mut().is_some_and(|e| e.submit_requested(small_reg_packet)) {
                let ta = class_start(acb_ops);
                self.submit_gpu("label");
                acb_op_end(1, ta);
            }
            if opcode == op::REWIND {
                // The CPU streams packets behind a REWIND: read them live.
                f = Fetched::new(next, 0);
                f.live = true;
            }
            if let Some(p) = cut {
                self.multi_first = after_cut(p, entered, self.multi_draw_at(cur));
                // (A stop is a stretch's, settled above: none comes here.)
                debug_assert!(self.multi_first == p && !self.exec.as_ref().is_some_and(|e| e.stopped));
                if self.multi_first != p {
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| crate::warn!("gpu: the command processor's own part of a multi-draw packet stopped at a draw with no stretch to settle: it goes on there"));
                }
                continue;
            }
            self.multi_first = (0, 0);
            match flow {
                Flow::Next => cur = next,
                Flow::Skip(d) => cur = next + 4 * d as u64,
                Flow::Chain(a, s) => {
                    cur = a;
                    end = a + 4 * s as u64;
                    if self.depth == 1 {
                        self.region = (a, end);
                    }
                    self.before_fetch(a, 4 * s as u64);
                    f = Fetched::new(a, s);
                    if cb_census_on() {
                        self.cb_note(a, s);
                    }
                }
                Flow::Stop => break,
            }
        }
        // Every stop past a run settles it within its buffer (a stop at the
        // buffer's end included); leaving the buffer with one unsettled
        // would skip the packets after it.
        if (self.past.is_some() || self.past_wait.is_some()) && !self.past_goes_on() && self.rewind.is_none() {
            // (Waits ended by the shutdown leave it as well.)
            if !crate::gpu::shutting_down() {
                crate::error!("gpu[{}]: left a command buffer at {cur:#x} while recording past a parallel run or label wait (settled here)", self.name);
            }
            let _ = self.settle_held();
            self.rewind = None;
        }
        // A parallel run planned in this buffer ends in it (unless execution
        // goes back into it: `take_rewind`, or into an earlier submission:
        // `take_rewind_sub`, a stretch past a run dropped there, the run kept
        // to collect from a chunk's stop; cancelled, the run was planned
        // again at the stop and its chunk stopped there again, endlessly).
        if self.par.is_some() && self.rewind.is_none() && self.rewind_sub.is_none() {
            self.par_cancel();
        }
        if self.shape() {
            crate::info!("cb shape: leave at {cur:#x}, depth {}{}", self.depth, self.held_tag());
        }
        self.depth -= 1;
        if self.depth == 0 {
            if let Some(c) = &mut self.ir_check {
                c.seal(super::ircheck::Seal::BufferEnd);
            }
        }
        if self.depth == 0 {
            // The batch stays open into the next command buffer when that one
            // is already here (`tune cmdbuf_merge`): a batch less to begin.
            let mode = super::tune::cmdbuf_merge();
            let merge = (mode >= 2 || (mode == 1 && !self.compute)) && (self.next_in_submission || self.more_follows.as_ref().is_some_and(|f| f()));
            if merge {
                CMDBUF_MERGED.fetch_add(1, Ordering::Relaxed);
            } else {
                let t = class_start(classes);
                self.submit_gpu("cmdbuf");
                class_end(9, t);
            }
        }
    }

    pub(crate) fn packet_address(&self) -> u64 { self.cur_packet }

    fn packet(&mut self, node: &Node, p: &dyn Fn(u64) -> u32) -> Flow {
        let opcode = node.opcode();
        // (Timeline only: the open batch's time by packet, `packet_clock_top`.)
        // (Not an indirect buffer: its packets count themselves.)
        let clock = (opcode != op::INDIRECT_BUFFER && super::timeline::on()).then(std::time::Instant::now);
        // The packet's words for the replay digest: all of them (the decoder has read some already), before
        // it and once more after it (a change marks the stream partial).
        let span = (node.source.address, 4 * (node.payload() + 1));
        let reads = super::replay_guest::active().then(|| {
            let reads = super::replay_guest::PacketReads::new();
            if guest_readable(span.0, span.1) {
                (0..node.payload()).for_each(|i| reads.note(i, p(i)));
            } else {
                reads.unread();
            }
            reads
        });
        self.note_order(&node.op);
        let flow = if self.ir_check.is_some() { self.packet_checked(node, p) } else { self.packet_counted(node, p) };
        if let Some(reads) = reads {
            let result = match flow {
                Flow::Next => (0, 0, 0),
                Flow::Skip(words) => (1, u64::from(words), 0),
                Flow::Chain(address, words) => (2, address, words),
                Flow::Stop => (3, 0, 0),
            };
            let speculative = self.held.is_some() || self.past.is_some() || self.past_wait.is_some();
            if guest_readable(span.0, span.1) {
                (0..node.payload()).for_each(|i| reads.note(i, p(i)));
            } else {
                reads.unread();
            }
            reads.record(&self.name, node.header, node.source.address, node.payload(), result, speculative);
        }
        if let Some(t) = clock {
            let ns = t.elapsed().as_nanos() as u64;
            PACKET_NS.with(|c| {
                let mut c = c.borrow_mut();
                c[(opcode & 0xff) as usize] += ns;
            });
        }
        flow
    }

    /// `packet_counted` with the node followed by the check (`gpu::ircheck`).
    #[cold]
    #[inline(never)]
    fn packet_checked(&mut self, node: &Node, p: &dyn Fn(u64) -> u32) -> Flow {
        // (One copy of the packet's words for both: a live buffer may change.)
        let words: Vec<u32> = (0..node.payload()).map(p).collect();
        let read = |i: u64| words.get(i as usize).copied().unwrap_or_else(|| p(i));
        let control = self.control_state();
        let c = self.ir_check.as_mut().expect("the IR check is on");
        let outer = c.begin(*node, &read);
        if matches!(node.op, Op::Draw(_) | Op::Dispatch(_)) {
            c.compare_state(&self.name, &self.regs, control);
        }
        let flow = self.packet_counted(node, &read);
        self.ir_check.as_mut().unwrap().end(&read, outer);
        flow
    }

    fn control_state(&self) -> ControlState {
        ControlState {
            index_base: self.index_base,
            index_count: self.index_count,
            num_instances: self.num_instances,
            draw_indirect_base: self.draw_indirect_base,
            dispatch_indirect_base: self.dispatch_indirect_base,
        }
    }

    /// An indirect draw's record as read from memory, for the check of the draw made from it.
    #[inline]
    fn ir_record(&mut self, a: u64, words: [u32; 5]) {
        if self.ir_check.is_some() {
            let loc = self.instance_offset_loc();
            let kept = match self.ir_check.as_ref().unwrap().locations() {
                Some(named) if super::tune::record_firsts() => firsts_taken(named, crate::hle::libs::agc::draw_slots(super::shaders::ngg_addr(self))),
                _ => [true; 2],
            };
            let base = self.base_register();
            self.ir_check.as_mut().unwrap().indirect_record(a, words, loc, kept, base);
        }
    }

    fn packet_counted(&mut self, node: &Node, p: &dyn Fn(u64) -> u32) -> Flow {
        let opcode = node.opcode();
        let dispatch = matches!(opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT);
        let draw = matches!(opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI);
        // (`DS_MARKER_CENSUS`: the command's recording time under its pass's markers.)
        let census = ((draw || dispatch) && super::markers::on()).then(std::time::Instant::now);
        let flow = self.packet_timed(node, p, draw, dispatch);
        if let Some(t) = census {
            super::markers::record(&self.name, &self.markers, dispatch, t.elapsed().as_nanos() as u64);
        }
        flow
    }

    fn packet_timed(&mut self, node: &Node, p: &dyn Fn(u64) -> u32, draw: bool, dispatch: bool) -> Flow {
        let early = (draw || dispatch) && super::nan_probe::early(self, dispatch);
        if (draw || dispatch) && (super::nan_probe::active() || early) {
            // Capture disables parallel recording already. Complete this queue before and
            // after the operation so diagnostics distinguish inherited NaNs from new ones.
            self.sync();
            let sz = self.index_size().unwrap_or(4) as u64;
            let index = match node.op {
                Op::Draw(Draw::Indexed { count, address }) => (address, count as u64 * sz),
                Op::Draw(Draw::IndexOffset { count, first }) => (self.index_base + first as u64 * sz, count as u64 * sz),
                _ => (self.index_base, self.index_count as u64 * sz),
            };
            let probe = super::nan_probe::before(self, dispatch, node.source.address, node.opcode(), index, early);
            let result = self.packet_inner(node, p);
            self.sync();
            super::nan_probe::after(self, probe);
            result
        } else { self.packet_inner(node, p) }
    }

    /// Executes one node of the guest work IR. `p`: its packet's payload words, for what the node
    /// names there (`ir::Body`) and for logs.
    fn packet_inner(&mut self, node: &Node, p: &dyn Fn(u64) -> u32) -> Flow {
        let (opcode, h, at, n) = (node.opcode(), node.header, node.source.address, node.payload());
        if super::shaders::lean_pos_on() {
            PACKET_AT.with(|c| c.set(at));
        }
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::PacketDispatch);
        let _detail = super::timeline::detail(if is_state(opcode) { "record: state tracking" }
            else if matches!(opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT) { "record: draw" }
            else if matches!(opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) { "record: dispatch" }
            else { match opcode {
                op::WRITE_DATA => "record: write data", op::COPY_DATA => "record: copy data",
                op::DMA_DATA => "record: dma data", op::RELEASE_MEM => "record: release memory",
                op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => "record: wait packet",
                op::INDIRECT_BUFFER => "record: indirect buffer", _ => "record: memory and control packet",
            } });
        crate::placement::note(&|| crate::log::thread_name());
        if self.repeat_ok && !self.keeps_repeat(node, p) {
            self.repeat_ok = false;
            REPEAT_ENDS[(opcode & 0xFF) as usize].fetch_add(1, Ordering::Relaxed);
        }
        match node.op {
            Op::Nop => {}
            Op::State(state) => self.state_node(&state, h, at, p),
            Op::Unmodelled => self.note(match opcode {
                op::SET_CONFIG_REG => "SET_CONFIG_REG ignored",
                op::PRIME_UTCL2 => "PRIME_UTCL2 ignored (a translation prefetch)",
                op::ATOMIC_GDS => "ATOMIC_GDS ignored (no global data share)",
                _ => "SET_SH_REG_OFFSET ignored",
            }),
            Op::Sync(IrSync::PfpSyncMe) => {}
            // Partial flushes, cache actions and acquires order later work
            // after earlier work: GPU work is already ordered by barriers, so
            // only a following CP memory write has to wait (see `fence`).
            Op::Sync(sync) => {
                // (Of the packets since the last CP write, any one.)
                let wb = matches!(sync, IrSync::Acquire { words } if words.count > IrSync::GCR_WORD && p(words.first as u64 + IrSync::GCR_WORD as u64) & IrSync::GCR_GL2_WB != 0);
                self.fence_wb = wb || (self.fence_pending && self.fence_wb);
                self.fence_pending = true;
                self.fence_kind = match sync {
                    IrSync::Event { event, counters } => {
                        if let Some(a) = counters {
                            self.zpass_dump(a);
                        }
                        (event & 0x3F) as u8
                    }
                    _ => 64,
                };
                if let Some(e) = self.exec.as_mut() {
                    e.note_sync();
                }
            }
            Op::Frame(Frame::Flip { handle, buffer, argument, .. }) => self.flip(handle, buffer, argument, at, n, p),
            Op::Frame(Frame::WaitSafe { handle, buffer }) => return self.wait_safe(handle, buffer, at),
            Op::Frame(Frame::Workload) => {}
            Op::Marker(marker) => self.marker(marker, p),
            Op::Memory(Memory::LodStats { buffer, size, flags }) => self.lod_stats(buffer, size as u64, flags),
            Op::Draw(Draw::MultiInstanced) => {
                DRAWS.fetch_add(1, Ordering::Relaxed);
                self.note("multi-instanced draws are not rendered yet");
            }
            Op::Draw(_) | Op::Dispatch(_) if node.predicated() && self.pred_counted() => {
                // Predicated and the predicate says skip (SET_PREDICATION; occlusion results
                // from `zpass_dump` always read visible, so only memory predicates skip).
                PRED_SKIPS.fetch_add(1, Ordering::Relaxed);
                self.note("a predicated draw or dispatch skipped");
            }
            Op::Control(Control::Predication { control: ctl, address: addr, count }) => {
                let pop = (ctl >> 16) & 7;
                self.pred = (pop != 0).then_some(Pred { op: pop, cond: (ctl >> 8) & 1, addr, count });
                if super::capture::capturing() {
                    let what = self.pred_value().map(|(d, w)| format!("{w} -> {}", if d { "draw" } else { "skip" })).unwrap_or_else(|| "clear".into());
                    super::capture::packet(self, &format!("SET_PREDICATION op {pop} cond {} wait {} addr {addr:#x} count {}: {what}", (ctl >> 8) & 1, (ctl >> 12) & 1, count));
                }
            }
            Op::Draw(draw) => {
                DRAWS.fetch_add(1, Ordering::Relaxed);
                super::exec::draw::TRACE_DRAW.with(|c| c.set(false));
                let mut multi: Option<String> = None;
                let mut indirect: Option<String> = None;
                let args = match draw {
                    Draw::Auto { .. } | Draw::Indexed { .. } | Draw::IndexOffset { .. } => self.direct_args(&draw),
                    Draw::Indirect { indexed, offset, locations } => 'args: {
                        self.clear_base_vertex(locations.base_vertex);
                        // Arguments may have been written by earlier GPU work.
                        let a = self.draw_indirect_base + offset as u64;
                        let ta = super::exec::draw::trace_args_addr();
                        let traced = ta != 0 && a & !0xFFF == ta & !0xFFF;
                        super::exec::draw::TRACE_DRAW.with(|c| c.set(traced));
                        if traced && valid(a, 20) {
                            let w = unsafe { [rd32(a), rd32(a + 4), rd32(a + 8), rd32(a + 12), rd32(a + 16)] };
                            crate::info!("trace args {a:#x} [{}] for flip {}: {w:?} vs {:#x} ps {:#x} locs {:#x} repeat_ok {}", self.name, crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1, super::shaders::ngg_addr(self), super::shaders::ps_addr(self), locations.start_instance << 16 | locations.base_vertex, self.repeat_ok);
                        }
                        let laps = (!self.compute && super::tune::cp_classes()).then(|| {
                            IDRAW_GROUP.with(|g| g.set(if !self.main_gfx { 2 } else if self.past_wait.is_some() { 1 } else { 0 }));
                            Instant::now()
                        });
                        // Arguments that GPU work is still to write stay on the GPU: no
                        // shader register takes a word of them here.
                        // (Why not, counted when GPU work still writes them: `ARGS_REFUSED`.)
                        // (An instance offset slot takes the start instance from the draw itself,
                        // `DrawArgs::base_inst`, where the stage and the device allow it.)
                        let slot = self.instance_offset_loc();
                        let mut refused = self.args_refused(locations, slot);
                        if refused == 0 {
                            // (Its index size, and how many indices it may take: `exec::index_room`.)
                            let size = if indexed {
                                self.index_size().filter(|_| self.index_count != 0).and_then(|sz| Some((sz, super::exec::index_room(self.index_base, sz, self.index_count)?)))
                            } else {
                                Some((0, 3))
                            };
                            refused = 4;
                            if let Some((sz, count)) = size {
                                refused = 5;
                                if self.exec.as_mut().is_some_and(|e| e.args_pending(a, if indexed { 20 } else { 16 })) {
                                    let index = indexed.then_some((self.index_base, sz));
                                    let base_inst = (slot != 0).then(|| (slot - 0x8C) as u16);
                                    let args = super::exec::DrawArgs { count, instances: 1, index, base_vertex: Some(0), first_instance: 0, base_inst, gpu: Some(a) };
                                    if base_inst.is_none() && !self.exec.as_ref().is_some_and(|e| e.buffer_args_for(a)) {
                                        break 'args Some(args);
                                    }
                                    self.repeat_ok = false;
                                    self.draw(args);
                                    if self.last_draw != super::exec::NEEDS_CPU_ARGS {
                                        multi = Some(std::mem::take(&mut self.last_draw).into_owned());
                                        break 'args None;
                                    }
                                    // (The stage needs the start instance on the CPU: read there.)
                                    refused = 2;
                                }
                            }
                        }
                        let t0 = Instant::now();
                        if self.sync_reads(&[(a, Draw::record_bytes(indexed))]) {
                            {
                                let us = t0.elapsed().as_micros() as u64;
                                let c = &super::exec::ARGS_REFUSED[refused - 1];
                                c[0].fetch_add(1, Ordering::Relaxed);
                                c[1].fetch_add(us, Ordering::Relaxed);
                                if refused == 5 {
                                    let c = &super::exec::ARGS_REFUSED_BY[super::exec::ARGS_WHY.with(|c| c.get())];
                                    c[0].fetch_add(1, Ordering::Relaxed);
                                    c[1].fetch_add(us, Ordering::Relaxed);
                                }
                            }
                        }
                        idraw_part(0, laps);
                        let laps = laps.map(|_| Instant::now());
                        // The CP hands the base vertex and start instance to the
                        // shader through the user SGPRs the packet names
                        // (BASE_VTX_LOC [15:0], START_INST_LOC [31:16]: SH
                        // register offsets; as Mesa radeonsi emits them), and
                        // the instance id VGPR then starts at 0. Our Agc
                        // packets name no locations: the start instance goes
                        // to the bound shader's instance-offset slot.
                        let (vtx_loc, inst_loc) = (locations.base_vertex, locations.start_instance);
                        let inst_loc = if inst_loc != 0 { inst_loc } else { self.instance_offset_loc() };
                        // (Mapped now: a title may have unmapped them. The answer is remembered by
                        // the thread until the mappings change, `mem::readable_span`.)
                        let args = if !indexed && guest_readable(a, 16) {
                            let w = unsafe { [rd32(a), rd32(a + 4), rd32(a + 8), rd32(a + 12)] };
                            self.ir_record(a, [w[0], w[1], w[2], w[3], 0]);
                            if super::capture::capturing() {
                                indirect = Some(format!("args {w:?} locs {vtx_loc:#x}/{inst_loc:#x}"));
                            }
                            Some((super::exec::DrawArgs { count: w[0], instances: w[1], index: None, base_vertex: Some(w[2] as i32), first_instance: w[3], base_inst: None, gpu: None }, w[2], w[3]))
                        } else if let Some(w) = (indexed && guest_readable(a, 20)).then(|| unsafe { [rd32(a), rd32(a + 4), rd32(a + 8), rd32(a + 12), rd32(a + 16)] }).and_then(|w| self.checked_index_args(a, w)) {
                            self.ir_record(a, w);
                            if super::verify::args_check_on() {
                                self.args_checked = Some((a, w));
                            }
                            if super::drawring::on() {
                                super::drawring::note(super::shaders::ngg_addr(self), super::shaders::ps_addr(self), a, w, self.index_base, self.index_count);
                            }
                            if super::capture::capturing() {
                                let ty = self.reg(Space::Uc, guest_gpu::opcodes::REG_VGT_INDEX_TYPE) & 3;
                                indirect = Some(format!("args {w:?} locs {vtx_loc:#x}/{inst_loc:#x} index {:#x} type {ty} size {}{}", self.index_base, self.index_count, self.index_range(w[2], w[0])));
                            }
                            let sz = self.index_size();
                            let ok = sz.is_some() && self.cpu_args_base_ok(vtx_loc, inst_loc);
                            idraw_part(1, laps);
                            match sz {
                                // The start instance as Vulkan's first instance
                                // (`tune cpu_args_base`): drawn here.
                                Some(sz) if ok => {
                                    let bv = if self.put_base_word(vtx_loc, w[3]) { 0 } else { w[3] };
                                    let (base, _) = self.record_firsts(locations, bv as i32, w[4]);
                                    let w = [w[0], w[1], w[2], base as u32, w[4]];
                                    multi = Some(self.draw_cpu_args_base(w, sz, inst_loc));
                                    None
                                }
                                sz => sz.map(|sz| (super::exec::DrawArgs { count: w[0], instances: w[1], index: Some((self.index_base + w[2] as u64 * sz as u64, sz)), base_vertex: Some(w[3] as i32), first_instance: w[4], base_inst: None, gpu: None }, w[3], w[4])),
                            }
                        } else {
                            None
                        };
                        if let Some((_, bv, si)) = args {
                            if vtx_loc != 0 {
                                self.set_reg(Space::Sh, vtx_loc, bv);
                            }
                            if inst_loc != 0 {
                                self.set_reg(Space::Sh, inst_loc, si);
                            }
                        }
                        args.map(|(mut a, bv, si)| {
                            let bv = if self.put_base_word(vtx_loc, bv) { 0 } else { bv };
                            let (base, first) = self.record_firsts(locations, bv as i32, si);
                            (a.base_vertex, a.first_instance) = (Some(base), first);
                            if inst_loc != 0 {
                                a.first_instance = 0;
                            }
                            a
                        })
                    }
                    Draw::IndirectMulti { indexed, offset, locations, draw_index, max_count, count_address, stride } => {
                        multi = Some(self.draw_indirect_multi(indexed, offset, locations, draw_index, max_count, count_address, stride));
                        None
                    }
                    _ => {
                        self.note("multi-draw packets are not rendered yet");
                        None
                    }
                };
                // (`DS_DRAW_RING`: direct draws too; the opcode stands in the arguments' column.)
                if super::drawring::on() && matches!(draw, Draw::Auto { .. } | Draw::Indexed { .. } | Draw::IndexOffset { .. }) {
                    if let Some(a) = args.as_ref() {
                        super::drawring::note(super::shaders::ngg_addr(self), super::shaders::ps_addr(self), opcode as u64, [a.count, a.instances, 0, 0, 0], a.index.map_or(0, |i| i.0), self.index_count);
                    }
                }
                // (Drawn already: multi-draws and draws given their start instance.)
                let drawn_here = multi.is_some();
                self.last_draw = multi.take().map_or(std::borrow::Cow::Borrowed("not executed"), std::borrow::Cow::Owned);
                let args_checked = self.args_checked.take();
                // DS_NATIVE_GFX: census/shadow draws; replace mode hands back a draw to run
                // natively instead (not predicated draws): the translated queue is flushed first.
                #[cfg(target_os = "linux")]
                let (replaced, verify_gfx12) = {
                    let native = if super::native_gfx::on() && h & 1 == 0 { super::native_gfx::draw(self, args.as_ref()) } else { None };
                    if let Some(mut d) = native {
                        if crate::native_vm::gfx_shadow::gfx12_active() {
                            let surface = match d.targets.as_slice() {
                                &[(i, ..)] => super::exec::draw::color_surface(self, i).ok().flatten(),
                                _ => None,
                            };
                            if let (Some(e), Some(s)) = (self.exec.as_mut(), surface) {
                                if e.native_gfx12_ok() && s.meta == 0 {
                                    e.flush();
                                    if !e.native_gfx12_ok() {
                                        (false, false)
                                    } else if crate::native_vm::gfx_shadow::gfx12_program_cert_candidate(&d) || super::images::target(&s).map(|t| e.claim_meta(t.key, s.meta, s.clear)).is_ok() {
                                        if let Err(why) = crate::native_vm::gfx_shadow::gfx12_prepare_colour_target(&mut d, &s) {
                                            static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                                            let n = REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                                            if n <= 4 || n.is_power_of_two() {
                                                crate::info!("native gfx12 exact colour target refused ({n}x): {why}");
                                            }
                                            (false, false)
                                        } else {
                                            let replaced = crate::native_vm::gfx_shadow::replace(d);
                                            (replaced, crate::native_vm::gfx_shadow::verify_pending())
                                        }
                                    } else {
                                        (false, false)
                                    }
                                } else {
                                    (false, false)
                                }
                            } else {
                                (false, false)
                            }
                        } else {
                            if let Some(e) = self.exec.as_mut() {
                                e.flush();
                            }
                            (crate::native_vm::gfx_shadow::replace(d), false)
                        }
                    } else {
                        (false, false)
                    }
                };
                #[cfg(not(target_os = "linux"))]
                let replaced = false;
                match args {
                    Some(_) if replaced => {}
                    Some(a) => {
                        self.draw(a);
                        #[cfg(target_os = "linux")]
                        if verify_gfx12 {
                            if let Some(e) = self.exec.as_mut() {
                                e.flush();
                            }
                            if crate::native_vm::gfx_shadow::verify_after() {
                                // The sentinel comparison restored the original colour image.
                                // Complete the guest's real translated draw before continuing.
                                self.draw(a);
                            }
                        }
                        if super::capture::draw_dumps() || super::capture::watching() || super::capture::listed_draw(self) {
                            // Per-draw target dumps: complete the draw first.
                            if let Some(e) = self.exec.as_mut() {
                                e.flush();
                            }
                        }
                    }
                    None if matches!(draw, Draw::Indexed { .. } | Draw::IndexOffset { .. } | Draw::Indirect { indexed: true, .. }) && self.index_size().is_none() => {
                        self.note("draws with 8-bit indices are not rendered yet")
                    }
                    None => {}
                }
                if drawn_here && (super::capture::draw_dumps() || super::capture::watching() || super::capture::listed_draw(self)) {
                    // Per-draw target dumps after a draw recorded above: complete it first too,
                    // else the read shows the work up to the draw before (completed by this
                    // draw's own wait for its arguments).
                    if let Some(e) = self.exec.as_mut() {
                        e.flush();
                    }
                }
                // (`DS_ARGS_CHECK`: the arguments read, checked when the draw's batch completes.)
                if let Some((aa, w)) = args_checked {
                    let vs = super::shaders::ngg_addr(self);
                    if let Some(e) = self.exec.as_mut() {
                        e.add_args_check(aa, &w, vs);
                    }
                }
                if super::capture::capturing() {
                    let what = match draw {
                        Draw::Indexed { count, address } => format!(
                            "DRAW_INDEX_2 count {count} index {address:#x} type {} instances {}",
                            self.reg(Space::Uc, guest_gpu::opcodes::REG_VGT_INDEX_TYPE) & 3,
                            self.num_instances
                        ),
                        Draw::Auto { count } => format!("DRAW_INDEX_AUTO count {count} instances {}", self.num_instances),
                        Draw::IndexOffset { count, first } => format!("DRAW_INDEX_OFFSET_2 count {count} offset {first} base {:#x}", self.index_base),
                        Draw::MultiAuto if self.list_mode => format!("multi-auto draw opcode {opcode:#x}"),
                        _ => format!("indirect draw opcode {opcode:#x} offset {:#x} base {:#x} indices {:#x} of {}{}", p(0), self.draw_indirect_base, self.index_base, self.index_count, indirect.take().map(|s| format!(" {s}")).unwrap_or_default()),
                    };
                    let what = match (h & 1 != 0).then(|| self.pred_value()) {
                        Some(Some((d, w))) => format!("{what} predicated ({w}: {})", if d { "draw" } else { "skip" }),
                        Some(None) => format!("{what} predicated (no predication set)"),
                        None => what,
                    };
                    super::capture::draw(self, &what);
                    // DS_CAPTURE_INDICES=1: an indexed draw's indices go to buffers/<addr>.bin.
                    if let Draw::IndexOffset { count, first } = draw {
                        if let Some(sz) = self.index_size() {
                            super::capture::save_indices(self.index_base + first as u64 * sz as u64, count as u64 * sz as u64);
                        }
                    }
                }
            }
            Op::Dispatch(dispatch) => {
                DISPATCHES.fetch_add(1, Ordering::Relaxed);
                let mut indirect_groups = None;
                let mut indirect_extra: Option<[u32; 2]> = None;
                let mut gpu_read = false;
                match dispatch {
                Dispatch::Direct { groups, initiator } => {
                    // DS_DELAY_CS=<shader>:<ms>: wait before that shader's
                    // dispatches (diagnosis of CPU/GPU data races).
                    static DELAY: std::sync::OnceLock<Option<(Vec<u64>, u64)>> = std::sync::OnceLock::new();
                    if let Some((list, ms)) = DELAY.get_or_init(|| {
                        let v = std::env::var("DS_DELAY_CS").ok()?;
                        let (a, ms) = v.split_once(':')?;
                        Some((a.split(',').filter_map(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok()).collect(), ms.parse().ok()?))
                    }) {
                        let cs = ((self.reg(Space::Sh, 0x20C) as u64) | ((self.reg(Space::Sh, 0x20D) as u64 & 0xFF) << 32)) << 8;
                        if list.contains(&cs) {
                            std::thread::sleep(std::time::Duration::from_millis(*ms));
                        }
                    }
                    super::emucheck::race_check(self, initiator);
                    super::emucheck::res_hash(self, initiator);
                    super::emucheck::table_words(self);
                    // `DS_SYNC_BEFORE=<shader>[,...]` (diagnosis): this queue's earlier GPU work and
                    // deferred effects complete before each dispatch of those shaders.
                    if super::emucheck::sync_before(self) {
                        // (`DS_SYNC_MODE=submit`: the work so far is submitted, not waited for.)
                        if std::env::var("DS_SYNC_MODE").ok().as_deref() == Some("submit") {
                            if let Some(e) = self.exec.as_mut() {
                                e.submit_for("sync-before (diagnosis)");
                            }
                        } else {
                            self.sync();
                        }
                        if std::env::var("DS_SYNC_AFTER_WAIT").ok().as_deref() == Some("2") {
                            super::images::with(|im| im.one_shot_empty());
                        }
                    }
                    super::emucheck::race_watch(self, initiator);
                    // DS_EMU_CHECK: interpret a sample of the groups first.
                    let check = if super::exec::enabled() && super::emucheck::wanted(self) {
                        self.sync();
                        super::emucheck::prepare(self, groups, initiator)
                    } else {
                        None
                    };
                    let after = super::emucheck::sync_after(self);
                    self.dispatch(groups, initiator);
                    if after {
                        self.sync();
                        // (`DS_SYNC_AFTER_WAIT=1`: and waits for that work to complete.)
                        match std::env::var("DS_SYNC_AFTER_WAIT").ok().as_deref() {
                            Some("1") => {
                                if let Some(e) = self.exec.as_ref() {
                                    e.wait_own();
                                }
                            }
                            // (2: an empty one-shot on the main queue, waited for under the cache's lock.)
                            Some("2") => super::images::with(|im| im.one_shot_empty()),
                            _ => {}
                        }
                    }
                    if let Some(c) = check {
                        self.sync();
                        super::emucheck::compare(c);
                    }
                }
                Dispatch::Indirect { arguments, initiator } => {
                    // (Graphics ring: an offset from the SET_BASE base; compute queues: an
                    // address, the form sceAgcAcbDispatchIndirect emits.)
                    let a = arguments.resolve(self.dispatch_indirect_base);
                    // Arguments that GPU work still writes: the GPU reads them
                    // (captures and interpreter checks need the group counts).
                    let gpu = valid(a, 12) && !super::capture::capturing() && !super::nan_probe::early_on() && !(super::exec::enabled() && super::emucheck::wanted(self)) && self.dispatch_gpu_indirect(a, initiator);
                    gpu_read = gpu;
                    if !gpu {
                        // Arguments may have been written by earlier GPU work.
                        self.sync_reads(&[(a, 12)]);
                        // (Mapped now, not only in the guest's range: a title unmapped them while a
                        // capture held this queue back, and the read ended the program.)
                        let there = guest_readable(a, 12);
                        if !there {
                            crate::warn!("gpu[{}]: DISPATCH_INDIRECT arguments at {a:#x} not mapped (dispatch skipped)", self.name);
                        }
                        if there {
                            let g = unsafe { [rd32(a), rd32(a + 4), rd32(a + 8)] };
                            // Group counts no dispatch has (over 2^32 groups in all): words
                            // GPU work had not written when guest memory was read (a writer
                            // the tracking missed, or its values only in the GPU's copy).
                            // The GPU reads them instead; launched as read, the ~10^25
                            // groups held the GPU until the device was lost (STAR WARS
                            // Galactic Racer, 0x10000003 0x11000003 0x12000003).
                            // (Also past what `exec::clamp_indirect` keeps, 2^24 groups, or y or z
                            // past 65,535: 1027 4430 644, read stale on the CPU, ran 2.9 billion groups
                            // and lost the device at that title's track load, 2026-12-14.)
                            // (Sizes in threads, USE_THREAD_DIMENSIONS: judged as the workgroups they make.)
                            let wg = if initiator & (1 << 5) != 0 { [0x207, 0x208, 0x209].map(|r| (self.reg(Space::Sh, r) & 0xFFFF).max(1)) } else { [1; 3] };
                            let ge: [u32; 3] = std::array::from_fn(|k| g[k].div_ceil(wg[k]));
                            let absurd = ge[1] > 0xFFFF || ge[2] > 0xFFFF || ge.iter().map(|&x| x as u128).product::<u128>() > super::exec::CLAMP_MAX_GROUPS as u128;
                            // (A capture needs group counts the CPU knows: such a dispatch is left
                            // out of the captured frame, logged, instead of launched as read.)
                            let capture_drop = absurd && super::capture::capturing();
                            if capture_drop {
                                crate::warn!("gpu[{}]: capture: DISPATCH_INDIRECT at {a:#x} with group counts {} {} {} left out", self.name, g[0], g[1], g[2]);
                            }
                            let absurd = absurd && !capture_drop;
                            if absurd {
                                static LOGGED: AtomicU64 = AtomicU64::new(0);
                                if LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                                    // (Diagnosis: the words once this queue's work so far completed.)
                                    if std::env::var("DS_ABSURD_RESYNC").is_ok() {
                                        self.sync();
                                        std::thread::sleep(std::time::Duration::from_millis(20));
                                        let g2 = unsafe { [rd32(a), rd32(a + 4), rd32(a + 8)] };
                                        crate::warn!("gpu[{}]: DISPATCH_INDIRECT arguments at {a:#x} after this queue's work: {:#x} {:#x} {:#x} (initiator {initiator:#x}, start {:#x} {:#x} {:#x})", self.name, g2[0], g2[1], g2[2], self.reg(Space::Sh, 0x204), self.reg(Space::Sh, 0x205), self.reg(Space::Sh, 0x206));
                                    }
                                    let near = super::replay::recent_writes_near(a & !0xFFF, 0x1000);
                                    crate::warn!("gpu[{}]: DISPATCH_INDIRECT arguments at {a:#x} read {} {} {} on the CPU: left to the GPU to read; recent CP writes in its 4 KiB: [{}]", self.name, g[0], g[1], g[2], near.join("; "));
                                }
                            }
                            if capture_drop {
                                indirect_groups = Some([0, 0, 0]);
                            } else if absurd && self.dispatch_gpu_indirect_forced(a, initiator) {
                                gpu_read = true;
                            } else if absurd && self.exec.as_ref().is_some_and(|e| e.is_deferred()) {
                                // A parallel worker, where the GPU does not read them: the words
                                // an earlier chunk's dispatches write, not submitted yet (Ratchet &
                                // Clank: Rift Apart's culling, 1073740602 groups). The chunk stops
                                // here; the command processor runs the dispatch after them.
                                if let Some(e) = self.exec.as_mut() {
                                    e.stop_chunk("indirect arguments earlier chunks write");
                                }
                            } else if absurd {
                                // (Still absurd after this queue's writers completed: no dispatch,
                                // as `exec::clamp_indirect` makes of such sizes the GPU reads.)
                                ABSURD_SKIPPED.fetch_add(1, Ordering::Relaxed);
                                indirect_groups = Some([0, 0, 0]);
                            } else {
                                super::exec::note_cpu_args(self, g);
                                indirect_groups = Some(g);
                                // Captures: the two dwords after the group counts
                                // (titles keep item counts there).
                                if super::capture::capturing() && guest_readable(a + 12, 8) {
                                    indirect_extra = Some(unsafe { [rd32(a + 12), rd32(a + 16)] });
                                }
                                // DS_EMU_CHECK: interpret a sample of the groups first
                                // (after the earlier work has completed).
                                let check = if super::exec::enabled() && super::emucheck::wanted(self) {
                                    self.sync();
                                    super::emucheck::prepare(self, g, initiator)
                                } else {
                                    None
                                };
                                super::exec::set_cpu_indirect(true);
                                self.dispatch(g, initiator);
                                super::exec::set_cpu_indirect(false);
                                if let Some(c) = check {
                                    self.sync();
                                    super::emucheck::compare(c);
                                }
                            }
                        }
                    }
                }
                }
                // DS_TRACE_CS=<shader>[,<shader>..]: the first 8 dispatches of
                // each of those compute shaders log their resources and what
                // the image cache holds for each image (diagnostics).
                if !trace_cs_list().is_empty() {
                    let cs = ((self.reg(Space::Sh, 0x20C) as u64) | ((self.reg(Space::Sh, 0x20D) as u64 & 0xFF) << 32)) << 8;
                    if trace_cs_list().contains(&cs) {
                        static SEEN: parking_lot::Mutex<Vec<(u64, u32)>> = parking_lot::Mutex::new(Vec::new());
                        let n = {
                            let mut g = SEEN.lock();
                            match g.iter_mut().find(|e| e.0 == cs) {
                                Some(e) => {
                                    e.1 += 1;
                                    e.1
                                }
                                None => {
                                    g.push((cs, 1));
                                    1
                                }
                            }
                        };
                        if n == 1 {
                            // (Its code too: `<run folder>/shaders/<address>.bin`.)
                            super::capture::save_program(cs);
                        }
                        if n <= 8 {
                            let mut lines = Vec::new();
                            if let Ok(p) = super::shaders::prepare_compute(self, true) {
                                lines.extend(super::shaders::describe_resources(&p));
                                for r in &p.resources {
                                    if let super::shaders::Resolved::Image(t) = r {
                                        lines.push(format!("image {:#x}: {}", t.base, super::images::with(|im| im.describe(t))));
                                    }
                                }
                            }
                            crate::info!(
                                "gpu[{}]: trace cs {cs:#x} dispatch #{n} {}x{}x{} at flip {}:\n    {}",
                                self.name,
                                p(0),
                                p(1),
                                p(2),
                                super::FRAMES.load(Ordering::Relaxed),
                                lines.join("\n    ")
                            );
                        }
                    }
                }
                if super::capture::dispatch_dumps() || super::capture::watching() || super::capture::wants_inputs(super::emucheck::cs_addr(self)) {
                    // Per-dispatch image dumps and pixel watches: complete
                    // the dispatch first.
                    if let Some(e) = self.exec.as_mut() {
                        e.flush();
                    }
                }
                if super::capture::capturing() {
                    let what = if opcode == op::DISPATCH_DIRECT {
                        format!("DISPATCH_DIRECT {}x{}x{} initiator {:#x}", p(0), p(1), p(2), p(3))
                    } else {
                        let g = indirect_groups.map(|g| format!(" groups {}x{}x{}", g[0], g[1], g[2])).unwrap_or_else(|| if gpu_read { " (groups read by the GPU)".into() } else { " (skipped)".into() });
                        let g = match indirect_extra {
                            Some(x) => format!("{g} (then {:#x} {:#x})", x[0], x[1]),
                            None => g,
                        };
                        if n >= 3 {
                            format!("DISPATCH_INDIRECT args {:#x}{g}", addr64(p(0), p(1)))
                        } else {
                            format!("DISPATCH_INDIRECT {:#x} base {:#x}{g}", p(0), self.dispatch_indirect_base)
                        }
                    };
                    super::capture::dispatch(self, &what);
                    // DS_REPEAT_CS=<shader>: run that captured direct dispatch
                    // again on the same inputs (determinism checks with
                    // DS_CAPTURE_DISPATCHES).
                    let cs = ((self.reg(Space::Sh, 0x20C) as u64) | ((self.reg(Space::Sh, 0x20D) as u64 & 0xFF) << 32)) << 8;
                    if opcode == op::DISPATCH_DIRECT && std::env::var("DS_REPEAT_CS").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()) == Some(cs) {
                        self.dispatch([p(0), p(1), p(2)], p(3));
                        if let Some(e) = self.exec.as_mut() {
                            e.flush();
                        }
                        super::capture::dispatch(self, &format!("{what} (repeated)"));
                    }
                }
            }
            // CP memory writes wait for shaders only after a partial flush or
            // acquire (titles synchronize with those or RELEASE_MEM first).
            Op::Memory(Memory::Write { destination, fixed_address, address, data }) => self.write_data(destination, fixed_address, address, data, p),
            Op::Memory(Memory::Copy { source, destination, wide, from, to }) => self.copy_data(source, destination, wide, from, to),
            Op::Memory(Memory::Dma(dma)) => self.dma_data(dma),
            Op::Release(release) => self.release_mem(&release),
            Op::Wait(ir::Wait { at: wait, test }) => {
                if !super::tune::lazy_wait_submit() && self.held.is_none() {
                    self.submit_gpu("wait");
                }
                let flow = self.wait(wait.control, wait.address, wait.wide, test.reference, test.mask, at);
                self.end_copy_scope_after_wait(wait.address, wait.wide);
                return flow;
            }
            Op::Control(Control::Conditional { address: a, words: skip }) => {
                super::rewinds::note_read(super::rewinds::Read::Conditional, self.compute);
                // `tune cond_narrow`: the console's command processor reads the word when it
                // reaches the packet and waits for no shader; what must be in memory here is
                // what the stream wrote there before: this queue's CP writes, performed by the
                // GPU in a batch or by the CPU after one, and any work of its own that binds
                // the word for writing. All of them are in the executor's write logs by range,
                // and `flush_if_writes` waits for those over the word (and for another queue's
                // batch writing it), so the word read is the one the wait for all work found.
                // The work that does not write it goes on. (GTA VI's system library sets such a
                // word with DMA_DATA after a clear kernel and tests it ~500 commands later, once
                // a flip: 4.8 ms waiting under the profiler, the card drained, 2026-12-19.)
                // A CP write after this is still ordered after the work before (`fence_pending`
                // stays). Not past a label wait: there `sync_reads` stops the stretch.
                let busy = self.exec.as_ref().is_some_and(|e| e.busy());
                if busy && super::tune::cond_narrow() && self.held.is_none() && self.past_wait.is_none() {
                    let waited = self.exec.as_mut().is_some_and(|e| e.flush_if_writes(&[(a, 4)]));
                    if waited {
                        SYNC_BY_OPCODE[(self.cur_opcode as usize).min(255)].fetch_add(1, Ordering::Relaxed);
                    }
                    COND_NARROW[waited as usize].fetch_add(1, Ordering::Relaxed);
                } else {
                    self.sync();
                    // Another queue's unfinished batch may write it (queues run
                    // ahead on promises).
                    self.sync_reads(&[(a, 4)]);
                }
                // DS_TRACE_COND=1 (diagnosis): each COND_EXEC, its word and outcome.
                static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *TRACE.get_or_init(|| std::env::var("DS_TRACE_COND").is_ok_and(|v| v == "1")) {
                    let v = if valid(a, 4) { unsafe { rd32(a) } } else { 0xdead_beef };
                    crate::info!("trace cond [{}] for flip {}: COND_EXEC at {at:#x} word {a:#x} = {v:#x}, {} dwords {}", self.name, crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1, skip, if v == 0 { "skipped" } else { "run" });
                }
                let skipped = valid(a, 4) && unsafe { rd32(a) } == 0;
                self.end_scope_after_read();
                if skipped {
                    return Flow::Skip(skip);
                }
            }
            Op::Control(Control::Branch { arguments }) => {
                super::rewinds::note_read(super::rewinds::Read::Branch, self.compute);
                let flow = self.branch(at, ir::Branch::decode(arguments, &p));
                self.end_scope_after_read();
                return flow;
            }
            Op::Control(Control::Buffer { address: a, words: size, chain }) => {
                if chain {
                    return Flow::Chain(a, size);
                }
                self.run(a, size);
            }
            Op::Control(Control::Rewind { valid }) => {
                let marked = || valid || unsafe { rd32(at + 4) } & (1 << 31) != 0;
                // (Marked before the epoch now began: its checks see what the CPU wrote before. So for
                // compute queues too: a label of theirs hands the title's writes on to the graphics
                // queue, whose wait for it ends no epoch.)
                let by_marks = super::tune::rewind_marks();
                super::rewinds::note_read(super::rewinds::Read::Rewind, self.compute);
                if by_marks && marked() {
                    if !self.marks.pass(at) {
                        self.end_scope_at_rewind(at);
                    }
                    return Flow::Next;
                }
                if !self.compute && !by_marks {
                    self.marks.clear();
                    super::precache::end_scope(2);
                    self.fe2_sync(None);
                }
                // The parser stalls until the CPU marks the packet valid. The work before it goes
                // to the GPU first, as at a wait: the CPU may mark it only after that work's
                // labels (GTA 6 waits for a fence the work before the REWIND writes, then appends
                // behind it; with the batch held open both sides waited for ever).
                if !valid && unsafe { rd32(at + 4) } & (1 << 31) == 0 {
                    if self.held.is_none() {
                        self.submit_gpu("rewind");
                    }
                    let flow = self.poll_until(at, &format!("REWIND at {at:#x} (waiting for the valid bit)"), || unsafe { rd32(at + 4) } & (1 << 31) != 0);
                    // (Behind the wait: the CPU writes until it marks it, and another thread may check
                    // a page for an epoch begun before.)
                    if by_marks {
                        self.marks.pass(at);
                        self.end_scope_at_rewind(at);
                    }
                    return flow;
                }
            }
            Op::Unknown { private: Some(other) } => crate::warn!("gpu[{}]: unknown private packet op {other} at {at:#x}", self.name),
            Op::Unknown { private: None } => {
                if self.unknown_seen.insert(opcode) {
                    if self.list_mode {
                        crate::warn!("gpu[{}]: unhandled PM4 opcode {opcode:#04x} (header {h:#010x}, {n} dwords) at {at:#x}", self.name);
                    } else {
                        let words: Vec<String> = (0..n.min(8)).map(|i| format!("{:08x}", p(i))).collect();
                        crate::warn!("gpu[{}]: unhandled PM4 opcode {opcode:#04x} (header {h:#010x}, {n} dwords: {}) at {at:#x}", self.name, words.join(" "));
                    }
                }
            }
        }
        Flow::Next
    }

    /// A conditional branch (COND_INDIRECT_BUFFER, opcode 0x3F with 13 payload dwords, as
    /// `sceAgcCbBranch` writes it; also our earlier private form): `a(i)` the payload words:
    /// control (mode | function << 8), compare address, mask, reference (64-bit pairs), then
    /// target, size | cache policy << 28, else target, size.
    ///
    /// A taken branch replaces the rest of the buffer it is in, as a chained INDIRECT_BUFFER: the
    /// CP jumps (PAL ends its command chunks with this packet as a conditional chain, and AGC's
    /// branch is a jump). STAR WARS Galactic Racer jumps from a frame segment into a 1,170-dword
    /// buffer whose first packet jumps back to the segment: run as a call, the buffer's older
    /// packets ran after the jump back (an earlier frame's draws, their constants freed: half the
    /// screen black, the other half streaks). `DS_BRANCH_CALL=1`: run as a call.
    fn branch(&mut self, at: u64, b: ir::Branch) -> Flow {
            // (Only the work that writes what it compares, and below what it jumps to, is waited
            // for: every earlier command, as before 2026-12-16, left the GPU idle twice a frame.)
            let (cmp, mask, reference) = (b.compare, b.mask, b.reference);
            self.sync_reads(&[(cmp, 8)]);
            let pass = valid(cmp, 8) && compare(b.function, unsafe { rd64(cmp) } & mask, reference & mask);
            {
                static LOGGED: AtomicU64 = AtomicU64::new(0);
                static BAD: AtomicU64 = AtomicU64::new(0);
                if LOGGED.fetch_add(1, Ordering::Relaxed) < 24 || (!valid(cmp, 8) && BAD.fetch_add(1, Ordering::Relaxed) < 6) {
                    let v = if valid(cmp, 8) { unsafe { rd64(cmp) } } else { 0 };
                    crate::info!(
                        "gpu[{}]: BRANCH at {at:#x}: func {} [{cmp:#x}] = {v:#x} & {mask:#x} vs {reference:#x}: {}; then {:#x}/{} else {:#x}/{}{}",
                        self.name,
                        b.function,
                        if pass { "then" } else { "else" },
                        b.then.0,
                        b.then.1,
                        b.otherwise.0,
                        b.otherwise.1,
                        if valid(cmp, 8) { String::new() } else { words_around(at + 64) }
                    );
                }
            }
            let (target, size) = if pass { b.then } else { b.otherwise };
            if target != 0 && size != 0 {
                self.sync_reads(&[(target, size as u64 * 4)]);
            }
            self.list_dump_before(at, target, size);
            // `DS_BRANCH_DUMP=1` (diagnosis): the words a taken branch runs (GPU-built lists).
            if std::env::var("DS_BRANCH_DUMP").is_ok() && target != 0 && super::cp::guest_readable(target, size as u64 * 4) {
                let w = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(target as u64) as *const u32, (size as usize).min(400)) };
                crate::info!("BRANCH target {target:#x} size {size}: {}", w.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" "));
            }
            static CALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *CALL.get_or_init(|| std::env::var("DS_BRANCH_CALL").is_ok_and(|v| v == "1")) {
                if target != 0 && size != 0 {
                    self.run(target, size);
                }
                return Flow::Next;
            }
            if target != 0 && size != 0 {
                Flow::Chain(target, size)
            } else {
                Flow::Next
            }
    }

    /// `DS_LIST_DUMP=<folder>` (diagnosis): the first lists of over 16 KiB that branches of the
    /// graphics queue take from flip `DS_LIST_DUMP_FROM` on (default 2800), with the registers
    /// before them (`list_dump_after`: and after them, and the buffer that follows).
    fn list_dump_before(&mut self, at: u64, target: u64, size: u32) {
        let Some((dir, from)) = list_dump() else { return };
        let frame = super::FRAMES.load(Ordering::Relaxed);
        if !self.main_gfx || frame < from || size < 4096 || self.list_dumps >= 12 || !guest_readable(target, 4 * size as u64) {
            return;
        }
        self.list_dumps += 1;
        let n = self.list_dumps;
        let words = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(target as u64) as *const u8, 4 * size as usize) };
        let _ = std::fs::write(format!("{dir}/list{n:02}.bin"), words);
        let _ = std::fs::write(format!("{dir}/list{n:02}.before"), self.list_dump_regs());
        crate::info!("list dump {n}: flip {frame}, branch at {at:#x}, depth {}, list {target:#x} of {size} dwords", self.depth);
        self.list_dumped = true;
    }

    fn list_dump_regs(&self) -> Vec<u8> {
        self.regs.ctx.iter().chain(self.regs.sh.iter()).chain(self.regs.uc.iter()).flat_map(|w| w.to_le_bytes()).collect()
    }

    fn list_dump_after(&mut self, addr: u64, size: u32) {
        if !std::mem::take(&mut self.list_dumped) {
            return;
        }
        let (Some((dir, _)), n) = (list_dump(), self.list_dumps) else { return };
        let _ = std::fs::write(format!("{dir}/list{n:02}.after"), self.list_dump_regs());
        if guest_readable(addr, 4 * size as u64) {
            let _ = std::fs::write(format!("{dir}/list{n:02}.next"), unsafe { std::slice::from_raw_parts(::platform::guestspace::host(addr as u64) as *const u8, 4 * size as usize) });
        }
        crate::info!("list dump {n}: then {addr:#x} of {size} dwords at depth {}; registers {} context, {} shader, {} other", self.depth, self.regs.ctx.len(), self.regs.sh.len(), self.regs.uc.len());
    }

    fn set_range(&mut self, space: Space, first: u32, values: ir::Body, p: &dyn Fn(u64) -> u32) {
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::Registers);
        let mut last = None;
        for i in 0..values.count {
            let index = first + i;
            if self.write_reg(space, index, p(values.word(i))) {
                last = Some(index);
            }
        }
        // This CP takes no snapshots inside the packet; the prefix is
        // needed once all its register writes are in place.
        if let Some(i) = last {
            note_high(space, i as usize);
        }
    }

    /// Our indirect register packets: memory holds `n` {offset, value} pairs.
    fn load_pairs(&mut self, space: Space, a: u64, n: u32) {
        let _cpu = crate::gpu::cpu_profile::scope(crate::gpu::cpu_profile::Part::Registers);
        if let Some(c) = &mut self.ir_check {
            c.load(space, a, n);
        }
        if n == 0 {
            return;
        }
        // (Mapped, not only within the guest range: a list the GPU built wrongly gave a count of
        // billions, whose reads ran into unmapped memory.)
        if !guest_readable(a, 8 * n as u64) {
            crate::error!("gpu[{}]: register pairs at {a:#x} ({n}) outside guest memory", self.name);
            return;
        }
        // (GPU work recorded before still writing the pairs completes first, as for every
        // other read of guest memory the command processor makes: the console's CP reads them
        // when it reaches the packet, after the work before it.)
        self.sync_reads(&[(a, 8 * n as u64)]);
        if let (Some(e), true) = (self.exec.as_mut(), self.held.is_some()) {
            e.note_held_reads(&[(a, 8 * n as u64)], 5);
        }
        for i in 0..n as u64 {
            let (o, v) = unsafe { (rd32(a + 8 * i), rd32(a + 8 * i + 4)) };
            self.set_reg(space, o & 0xFFFF, v);
        }
        // `DS_TRACE_LOAD_LATER=1` (diagnosis): pairs loaded into compute user data, re-read
        // later: whether a writer the read did not wait for wrote them after it.
        if space == Space::Sh && trace_load_later() {
            let was: Vec<u32> = (0..2 * n as u64).map(|k| unsafe { rd32(a + 4 * k) }).collect();
            if was.chunks(2).any(|w| (0x240..0x250).contains(&(w[0] & 0xFFFF))) {
                static N: AtomicU64 = AtomicU64::new(0);
                let k = N.fetch_add(1, Ordering::Relaxed);
                if k < 2000 {
                    let (q, pkt) = (self.name.clone(), self.cur_packet);
                    let _ = std::thread::Builder::new().name("load-later".into()).spawn(move || {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        let now: Vec<u32> = (0..was.len() as u64).map(|k| unsafe { rd32(a + 4 * k) }).collect();
                        static CHANGED: AtomicU64 = AtomicU64::new(0);
                        static SAME: AtomicU64 = AtomicU64::new(0);
                        if now != was {
                            if CHANGED.fetch_add(1, Ordering::Relaxed) < 24 {
                                crate::info!("gpu[{q}]: LOAD_SH_REG pairs at {a:#x} (packet {pkt:#x}) changed after the CP read them: read {was:08x?}, 20 ms later {now:08x?}");
                            }
                        } else {
                            SAME.fetch_add(1, Ordering::Relaxed);
                        }
                        if k % 200 == 199 {
                            crate::info!("gpu[{q}]: LOAD_SH_REG pairs re-read: {} changed, {} unchanged", CHANGED.load(Ordering::Relaxed), SAME.load(Ordering::Relaxed));
                        }
                    });
                }
            }
        }
    }

    fn write_data(&mut self, dst: u32, no_incr: bool, a: u64, data: ir::Body, p: &dyn Fn(u64) -> u32) {
        let count = data.count as u64;
        let p = |i: u64| p(data.first as u64 + i);
        if dst == 3 {
            // To GDS: DST_ADDR is a byte offset in it.
            for i in 0..count {
                gds_write(if no_incr { a } else { a + 4 * i }, p(i));
            }
            gds_note(&self.name, self.cur_packet, || format!("WRITE_DATA {count} dwords -> GDS {a:#x}"));
            return;
        }
        match dst {
            1 | 2 | 5 => {
                if !valid(a, 4 * count.max(1)) {
                    crate::error!("gpu[{}]: WRITE_DATA to {a:#x} outside guest memory", self.name);
                    return;
                }
                if count == 0 {
                    return;
                }
                let vals: Vec<u32> = (0..count).map(|i| p(i)).collect();
                let (name, at) = (self.name.clone(), self.cur_packet);
                let len = if no_incr { 4 } else { 4 * count };
                let label = match (count, no_incr) {
                    (1, _) => Some((vals[0] as u64, 4u8)),
                    (2, false) => Some((vals[0] as u64 | (vals[1] as u64) << 32, 8u8)),
                    _ => None,
                };
                // Without address increment only the last value stays.
                let gpu_vals = if no_incr { vec![*vals.last().unwrap()] } else { vals.clone() };
                // (A label behind a flush that wrote the L2 back: `Exec::label_for_cpu`.)
                let behind = label.is_some() && self.fence_pending && self.fence_wb;
                if let Some(e) = self.exec.as_mut() {
                    e.label_for_cpu = behind as u8;
                }
                let done = self.gpu_cp_write(a, &gpu_vals, label, false);
                if let Some(e) = self.exec.as_mut() {
                    e.label_for_cpu = 0;
                }
                if done {
                    if let Some(e) = self.exec.as_mut().filter(|_| self.held.is_none()) {
                        e.forward_cp_write(a, gpu_vals);
                    }
                    return;
                }
                let write = move || {
                    for (i, v) in vals.iter().enumerate() {
                        let d = if no_incr { a } else { a + 4 * i as u64 };
                        unsafe { wr32(d, *v) };
                    }
                    if vals.len() <= 4 {
                        note_write(&name, a, vals[0] as u64 | (vals.get(1).copied().unwrap_or(0) as u64) << 32, at);
                    }
                };
                let seq = self.effect(
                    false,
                    Some((a, len)),
                    match label {
                        // (A label: held until its waiter reaches its wait, `labelhold`.)
                        Some((v, _)) if super::labelhold::hold_mode() != 0 => {
                            let q = self.name.clone();
                            Box::new(move || super::labelhold::write_or_hold(&q, a, v, None, Box::new(write)))
                        }
                        _ => Box::new(write),
                    },
                );
                if let (Some(s), Some((v, bytes))) = (seq, label) {
                    promise(s, a, v, bytes, true, self.fe2_promise_view());
                }
            }
            0 => {
                for i in 0..count {
                    let r = (a as u32).wrapping_add(if no_incr { 0 } else { 4 * i as u32 });
                    self.write_reg_addr(r, p(i));
                }
            }
            _ => {
                if self.unknown_seen.insert(0x1_0000 | dst) {
                    let words: Vec<String> = (0..count.min(3)).map(|i| format!("{:08x}", p(i))).collect();
                    crate::warn!("gpu[{}]: WRITE_DATA with dst_sel {dst} ignored (addr {a:#x}; data {})", self.name, words.join(" "));
                }
            }
        }
    }

    fn write_reg_addr(&mut self, r: u32, v: u32) {
        match r {
            0x28000..=0x2FFFF => self.set_reg(Space::Ctx, (r - CTX_BASE) / 4, v),
            0xB000..=0xBFFF => self.set_reg(Space::Sh, (r - SH_BASE) / 4, v),
            0x30000..=0x3FFFF => self.set_reg(Space::Uc, (r - UC_BASE) / 4, v),
            // Dword-index form (MMIO offsets).
            _ if r < 0x10000 => self.write_reg_addr(r * 4, v),
            _ => {}
        }
    }

    fn copy_data(&mut self, src: u32, dst: u32, wide: bool, src_v: u64, dst_a: u64) {
        COPY_KINDS[(src * 16 + dst) as usize].fetch_add(1, Ordering::Relaxed);
        if matches!(src, 1 | 2) && !valid(src_v, 8) {
            crate::error!("gpu[{}]: COPY_DATA from {src_v:#x} outside guest memory", self.name);
            return;
        }
        if !matches!(src, 0 | 1 | 2 | 3 | 4 | 5 | 9) {
            self.note("COPY_DATA from atomic returns reads 0");
        }
        if !matches!(src, 1 | 2 | 5 | 9) || !matches!(dst, 1 | 2 | 5) {
            gds_note(&self.name, self.cur_packet, || format!("COPY_DATA src {src} {src_v:#x} -> dst {dst} {dst_a:#x} (wide {wide})"));
        }
        let reg = if src == 0 { self.reg_by_addr(src_v as u32) as u64 } else { 0 };
        let read = move || -> u64 {
            match src {
                0 => reg,
                3 => gds_read(src_v) as u64 | if wide { (gds_read(src_v + 4) as u64) << 32 } else { 0 },
                1 | 2 => {
                    if wide { unsafe { rd64(src_v) } } else { (unsafe { rd32(src_v) }) as u64 }
                }
                5 => src_v,
                9 => gpu_clock(),
                // A performance counter: free-running on the console, read here as the GPU clock
                // (a value that moves). Read as 0, STAR WARS Galactic Racer's RHI interrupt
                // thread waited for good on a block header copied from counter 0 (cs
                // eboot+0x7eb4b: the header's value equal to the one it last saw).
                4 => gpu_clock(),
                _ => 0,
            }
        };
        match dst {
            1 | 2 | 5 => {
                if !valid(dst_a, 8) {
                    crate::error!("gpu[{}]: COPY_DATA to {dst_a:#x} outside guest memory", self.name);
                    return;
                }
                // A copy of the GPU clock or a performance counter is a timestamp: written now,
                // by the command processor that meets it, as RELEASE_MEM timestamps are
                // (`cpu_timestamp`). As a CPU effect after the work before it, every one ended
                // its batch, and the next found that batch's effects pending and became one
                // too: STAR WARS Galactic Racer's per-pass timestamps (draw, label, wait on
                // the label, clock copy) made one batch per pass, ~370 a frame, 75 ms frames
                // at the logos where the GPU was busy 27 ms. `DS_TS_COPY_NOW=0` reverts.
                if matches!(src, 4 | 9) && ts_copy_now() {
                    let n = if wide { 8 } else { 4 };
                    super::fe2::c4_cp_target(dst_a, n);
                    let value = read();
                    if wide { unsafe { wr64(dst_a, value) } } else { unsafe { wr32(dst_a, value as u32) } }
                    if super::resident::mirror_mode() {
                        super::resident::cp_wrote(dst_a, n);
                    } else if super::fe2::on() {
                        super::fe2::invalidate(dst_a, n);
                        super::resident::slots_written(dst_a, n);
                    }
                    super::replay::note_cp_write(dst_a, n);
                    super::forward::written(dst_a, n);
                    if super::smalltrack::on() {
                        super::smalltrack::cp_write(dst_a, n, false);
                    }
                    TS_CPU.fetch_add(1, Ordering::Relaxed);
                    if let Some(e) = self.exec.as_ref() {
                        e.title_stamp(dst_a, value, wide);
                    }
                    return;
                }
                if src == 3 && self.gds_to_memory(dst_a, src_v, if wide { 8 } else { 4 }, false) {
                    return;
                }
                let (name, at) = (self.name.clone(), self.cur_packet);
                let seq = self.effect(
                    src == 3,
                    Some((dst_a, if wide { 8 } else { 4 })),
                    Box::new(move || {
                        let value = read();
                        if wide { unsafe { wr64(dst_a, value) } } else { unsafe { wr32(dst_a, value as u32) } }
                        note_write(&name, dst_a, value, at);
                    }),
                );
                if let (Some(s), true) = (seq, matches!(src, 1 | 2)) {
                    super::exec::note_cp_source(s, (src_v, if wide { 8 } else { 4 }));
                }
            }
            0 => {
                // A register needs the value now: memory sources must be current.
                if matches!(src, 1 | 2 | 3) && self.exec.as_ref().is_some_and(|e| e.busy()) {
                    self.sync();
                }
                let v = read();
                self.write_reg_addr(dst_a as u32, v as u32);
            }
            3 => {
                // Into GDS: now, after this queue's earlier GPU work.
                if self.exec.as_ref().is_some_and(|e| e.busy()) {
                    self.sync();
                }
                let v = read();
                gds_write(dst_a, v as u32);
                if wide {
                    gds_write(dst_a + 4, (v >> 32) as u32);
                }
            }
            _ => self.note("COPY_DATA to perf counters/other ignored"),
        }
    }

    /// GDS [off, off + bytes) to guest memory at `a`, by the GPU in order with the work around
    /// it. Left to the CPU once that work is done, the next list's clear could reach GDS first,
    /// and an indirect dispatch recorded next took the count of the frame before (Marvel's
    /// Wolverine: tiles at the end of a longer list left black). False: the caller copies on the
    /// CPU, the work before it done (`repeated`: an address that does not advance).
    fn gds_to_memory(&mut self, a: u64, off: u64, bytes: u64, repeated: bool) -> bool {
        if !self.exec.as_ref().is_some_and(|e| e.busy()) {
            return false;
        }
        if (!repeated || bytes == 4) && self.exec.as_mut().is_some_and(|e| e.gds_to_memory(a, off, bytes)) {
            super::replay::note_cp_write(a, bytes);
            super::forward::written(a, bytes);
            self.fence_pending = false;
            return true;
        }
        // (Held work: the effect ends the stretch, and the packet runs again after it.)
        if self.held.is_none() {
            self.sync_for("GDS to memory");
        }
        false
    }

    fn dma_data(&mut self, d: ir::Dma) {
        let (src_sel, dst_sel, bytes) = (d.source(), d.destination(), d.bytes());
        let (sas, das, saic, daic) = (d.from_register(), d.to_register(), d.from_fixed(), d.to_fixed());
        let (src, dst) = (d.from, d.to);
        if bytes == 0 {
            return;
        }
        if dst_sel == 1 || das || src_sel == 1 || sas {
            gds_note(&self.name, self.cur_packet, || format!("DMA_DATA src_sel {src_sel}{} {src:#x} -> dst_sel {dst_sel}{} {dst:#x}, {bytes:#x} bytes (sa inc {}, da inc {})",
                if sas { " (register)" } else { "" }, if das { " (register)" } else { "" }, !saic, !daic));
        }
        if dst_sel == 1 && !das {
            // Into GDS: now, after this queue's earlier GPU work (the shaders after it read it).
            let n = if daic { 1 } else { (bytes / 4).max(1) };
            // From memory, both addresses counting up: copied by the GPU in order, no wait.
            // (`DS_GDS_LOAD=1`: measurement; Madden's counter loads, near its device loss.)
            if gds_load_on() && matches!(src_sel, 0 | 3) && !sas && !saic && !daic && valid(src, 4 * n) && self.held.is_none() && self.past_wait.is_none() {
                if self.exec.as_mut().is_some_and(|e| e.gds_load(dst, src, 4 * n)) {
                    return;
                }
            }
            // (From GDS: what the shaders before leave there.)
            if src_sel == 1 && !sas && self.exec.as_ref().is_some_and(|e| e.busy()) {
                self.sync_for("GDS to GDS");
            }
            let words: Vec<u32> = match src_sel {
                2 => vec![src as u32; n as usize],
                1 if !sas => (0..n).map(|i| gds_read(src + if saic { 0 } else { 4 * i })).collect(),
                0 | 3 if !sas => {
                    if !valid(src, if saic { 4 } else { 4 * n }) {
                        crate::error!("gpu[{}]: DMA_DATA from {src:#x}+{bytes:#x} outside guest memory", self.name);
                        return;
                    }
                    self.sync_reads(&[(src, if saic { 4 } else { 4 * n })]);
                    (0..n).map(|i| unsafe { rd32(src + if saic { 0 } else { 4 * i }) }).collect()
                }
                _ => vec![if sas { self.reg_by_addr(src as u32) } else { 0 }; n as usize],
            };
            // (Written in order by the GPU where it can be: the CPU waited for all the work before.)
            let words = if daic { vec![words.last().copied().unwrap_or(0)] } else { words };
            if self.exec.as_mut().is_some_and(|e| e.gds_update(dst, &words)) {
                return;
            }
            if self.exec.as_ref().is_some_and(|e| e.busy()) {
                self.sync_for("into GDS");
            }
            if daic {
                gds_write(dst, *words.last().unwrap_or(&0));
            } else {
                for (i, w) in words.into_iter().enumerate() {
                    gds_write(dst + 4 * i as u64, w);
                }
            }
            return;
        }
        if das {
            self.note("DMA_DATA to registers ignored");
            return;
        }
        if !valid(dst, if daic { 4 } else { bytes }) {
            crate::error!("gpu[{}]: DMA_DATA to {dst:#x}+{bytes:#x} outside guest memory", self.name);
            return;
        }
        let copy = matches!(src_sel, 0 | 3) && !sas;
        if copy && dma_copy(src, dst, bytes, saic || daic, false) == DmaCopy::Nothing {
            return;
        }
        let (name, at) = (self.name.clone(), self.cur_packet);
        let range = Some((dst, if daic { 4 } else { bytes }));
        super::precache::invalidate(dst, if daic { 4 } else { bytes });
        super::exec::trace_writes(|| format!("{} DMA_DATA (src_sel {src_sel}, from {src:#x})", self.name), dst, bytes);
        super::exec::note_big_write(dst, if daic { 4 } else { bytes as u64 }, "DMA", 0);
        if super::exec::write_journal_on() {
            super::exec::journal_write(dst, if daic { 4 } else { bytes as u64 }, &self.name, src, u32::MAX, "CP DMA", false);
        }
        if super::exec::enabled() {
            // (Held: the packet's effect is dropped and it runs again later, `effect`; its value
            // is noted then, a note now would let another queue's use apply it first.)
            let held = self.held.is_some();
            super::images::with(|im| {
                // A fill of memory with an immediate dword of one byte value (a clear code): a
                // fast clear over metadata it covers has that value, no read after the GPU
                // work; other dwords are other data, read at the image's use (2026-11-18 night).
                // (Its own range noted as the fill alone: `note_meta_writes_but_fill`.)
                let fill = !held && src_sel == 2 && dst_sel == 0 && !das && !daic && super::images::uniform_word(&[src as u32]).is_some();
                if fill {
                    im.note_meta_writes_but_fill(&[(dst, bytes as u64)], dst, bytes as u64);
                } else {
                    im.note_meta_writes(&[(dst, if daic { 4 } else { bytes as u64 })]);
                }
                im.note_overwrites(&[(dst, if daic { 4 } else { bytes as u64 })]);
                if fill {
                    im.note_meta_fill(dst, bytes, src as u32);
                }
            });
        }
        match src_sel {
            2 => {
                // Fill with the immediate dword.
                let v = src as u32;
                if self.gpu_cp_fill(dst, v, if daic { 4 } else { bytes }) {
                    return;
                }
                self.effect(
                    false,
                    range,
                    Box::new(move || {
                        if daic {
                            unsafe { wr32(dst, v) };
                            note_write(&name, dst, v as u64, at);
                        } else {
                            for i in 0..bytes / 4 {
                                unsafe { wr32(dst + 4 * i, v) };
                            }
                            note_block(&name, dst, bytes, at);
                        }
                    }),
                );
            }
            0 | 3 if !sas => {
                if !valid(src, if saic { 4 } else { bytes }) {
                    crate::error!("gpu[{}]: DMA_DATA from {src:#x}+{bytes:#x} outside guest memory", self.name);
                    return;
                }
                if dma_copy(src, dst, bytes, saic || daic, super::tune::odd_copies()) == DmaCopy::Gpu && self.gpu_cp_copy(dst, src, bytes) {
                    return;
                }
                let seq = self.effect(
                    false,
                    range,
                    Box::new(move || {
                        if saic || daic {
                            for i in 0..bytes / 4 {
                                let s = if saic { src } else { src + 4 * i };
                                let d = if daic { dst } else { dst + 4 * i };
                                unsafe { wr32(d, rd32(s)) };
                            }
                        } else {
                            unsafe { std::ptr::copy(::platform::guestspace::host(src as u64) as *const u8, ::platform::guestspace::host(dst as u64) as *mut u8, bytes as usize) };
                            // Shared copies checked in this epoch are stale now.
                            super::precache::invalidate(dst, bytes);
                        }
                        note_block(&name, dst, if daic { 4 } else { bytes }, at);
                    }),
                );
                if let Some(s) = seq {
                    super::exec::note_cp_source(s, (src, if saic { 4 } else { bytes }));
                }
                dma_census(&self.name, src, dst, bytes, saic || daic, seq.is_some());
            }
            1 if !sas => {
                // From GDS: after the GPU work before it (the shaders that count there).
                if self.gds_to_memory(dst, src, if daic { 4 } else { bytes }, saic || daic) {
                    return;
                }
                self.effect(
                    true,
                    range,
                    Box::new(move || {
                        for i in 0..(if daic { 1 } else { (bytes / 4).max(1) }) {
                            let v = gds_read(src + if saic { 0 } else { 4 * i });
                            unsafe { wr32(if daic { dst } else { dst + 4 * i }, v) };
                        }
                        note_block(&name, dst, if daic { 4 } else { bytes }, at);
                    }),
                );
            }
            _ => {
                // Register source: register values.
                let v = if sas { self.reg_by_addr(src as u32) } else { 0 };
                self.note("DMA_DATA from registers: register value or 0");
                super::replay::note_cp_write(dst, if daic { 4 } else { bytes });
                super::forward::written(dst, if daic { 4 } else { bytes });
                for i in 0..(bytes / 4).max(1) {
                    unsafe { wr32(if daic { dst } else { dst + 4 * i }, v) };
                }
                // (Front end 2: the mirror no longer holds what it changed, as
                // `effect` says for the other forms.)
                if super::fe2::on() {
                    super::fe2::invalidate(dst, if daic { 4 } else { bytes });
                    super::resident::slots_written(dst, if daic { 4 } else { bytes });
                }
                cpw_note(&self.name, dst, if daic { 4 } else { bytes }, self.cur_packet, self.cur_opcode);
            }
        }
    }

    /// A plain label held back in the batch being recorded (`Exec::late_label`), noted as this
    /// queue's write as `gpu_cp_write` notes it. False: to be written now.
    fn plain_label_late(&mut self, a: u64, v: u64, bytes: u8) -> bool {
        if super::labelhold::would_hold(&self.name, a, v) || !self.exec.as_mut().is_some_and(|e| e.late_label(a, v, bytes)) {
            return false;
        }
        super::replay::note_cp_write(a, bytes as u64);
        if self.held.is_none() {
            let queue = kept_name(self.name.rsplit_once("-par").map_or(self.name.as_str(), |x| x.0));
            LAST_WRITE.lock().get_or_insert_with(Default::default).insert(a & !7, (queue, v, self.cur_packet, a));
        }
        true
    }

    fn release_mem(&mut self, r: &ir::Release) {
        let (int_sel, data_sel) = (r.interrupt(), r.data_kind());
        if let Some((a, v, n)) = plain_label(r) {
            if self.plain_label_late(a, v, n) {
                RELEASE_KINDS[(data_sel * 8 + int_sel) as usize].fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        if let Some(e) = self.exec.as_mut() {
            e.note_sync();
        }
        RELEASE_KINDS[(data_sel * 8 + int_sel) as usize].fetch_add(1, Ordering::Relaxed);
        let (a, data, ctx) = (r.address, r.data, r.context);
        if data_sel == 5 {
            // GDS data to memory: DATA_LO's GDS_INDEX (dword index, bits 0-15) and NUM_DWORDS
            // (bits 16-31), copied now (the GDS writes before it have been done by then on our
            // queues, which run in order).
            let (idx, num) = (data & 0xFFFF, ((data >> 16) & 0xFFFF).max(1));
            if !valid(a, 4 * num) {
                crate::error!("gpu[{}]: RELEASE_MEM GDS data to {a:#x} outside guest memory", self.name);
                return;
            }
            let vals: Vec<u32> = (0..num).map(|i| gds_read(4 * (idx + i))).collect();
            gds_note(&self.name, self.cur_packet, || format!("RELEASE_MEM GDS[{idx}..+{num}] -> {a:#x}: {vals:x?}"));
            for (i, v) in vals.iter().enumerate() {
                unsafe { (::platform::guestspace::host(((a + 4 * i as u64)) as u64) as *mut u32).write_volatile(*v) };
            }
            super::replay::note_cp_write(a, 4 * num);
            return;
        }
        if data_sel > 5 {
            self.note("RELEASE_MEM with an unknown data selection ignored");
        }
        let write = matches!(data_sel, 1..=4);
        if write && !valid(a, 8) {
            crate::error!("gpu[{}]: RELEASE_MEM to {a:#x} outside guest memory", self.name);
            return;
        }
        let (name, at) = (kept_name(&self.name), self.cur_packet);
        if matches!(data_sel, 1 | 2) && (int_sel == 0 || int_sel == 3) {
            let vals = [data as u32, (data >> 32) as u32];
            let (vals, label) = if data_sel == 1 { (&vals[..1], (data & 0xFFFF_FFFF, 4u8)) } else { (&vals[..], (data, 8u8)) };
            if let Some(e) = self.exec.as_mut() {
                e.label_for_cpu = if r.writes_l2_back() { 2 } else { 0 };
            }
            let done = self.gpu_cp_write(a, vals, Some(label), true);
            if let Some(e) = self.exec.as_mut() {
                e.label_for_cpu = 0;
            }
            if done {
                return;
            }
        }
        // Neither a write nor an interrupt: nothing the CPU would do after the
        // GPU work (deferring it ended the batch for an empty action).
        if !write && (int_sel == 0 || int_sel == 3) {
            return;
        }
        // The title's GPU timestamps (the GPU clock without an interrupt):
        // written now, in the clock `gpu_clock` gives, by the command
        // processor that meets them (FINDINGS.md 2026-11-10 late morning: the
        // swamp x1.037, the vista x1.026 against bottom-of-pipe queries stored
        // by a kernel; the title does not react to the values, 2026-11-04).
        if matches!(data_sel, 3 | 4) && (int_sel == 0 || int_sel == 3) {
            if let (Some(t), Some(e)) = (cpu_timestamp(a), self.exec.as_ref()) {
                e.title_stamp(a, t, true);
            }
            self.fence_pending = false;
            return;
        }
        let source = self.eop_source;
        let interrupt = r.raises();
        let raise = interrupt.then(|| {
            if self.list_mode {
                worklists::Completion::List(self.list_completion.take().expect("release interrupt missing its work-list completion item"))
            } else {
                worklists::Completion::Immediate(super::retire::sink().item(gpu_backend::QueueId(source), super::retire::Effect::Interrupt { context: ctx }))
            }
        });
        let seq = self.effect(
            true,
            write.then_some((a, 8)),
            {
                let perform = move || {
                    if write {
                        match data_sel {
                            1 => unsafe { wr32(a, data as u32) },
                            2 => unsafe { wr64(a, data) },
                            _ => unsafe { wr64(a, gpu_clock()) },
                        }
                        note_write(name, a, data, at);
                    }
                    if let Some(item) = raise {
                        item.reached();
                    }
                };
                // A label (and its interrupt): held until its waiter reaches its wait (`labelhold`).
                if matches!(data_sel, 1 | 2) && super::labelhold::hold_mode() != 0 {
                    let (q, v) = (self.name.clone(), if data_sel == 1 { data & 0xFFFF_FFFF } else { data });
                    Box::new(move || super::labelhold::write_or_hold(&q, a, v, interrupt.then_some(source), Box::new(perform))) as Box<dyn FnOnce() + Send>
                } else {
                    Box::new(perform)
                }
            },
        );
        if let Some(s) = seq {
            match data_sel {
                1 => promise(s, a, data & 0xFFFF_FFFF, 4, true, self.fe2_promise_view()),
                2 => promise(s, a, data, 8, true, self.fe2_promise_view()),
                _ => {}
            }
        }
    }

    /// Polls `addr` until the comparison holds (WAIT_REG_MEM).
    fn wait(&mut self, control: u32, a: u64, wide: bool, reference: u64, mask: u64, at: u64) -> Flow {
        super::labelhold::reached(&self.name, at, a);
        if let Some(e) = self.exec.as_mut().filter(|e| e.label_is_late(a)) {
            e.write_late_labels();
        }
        if self.held.is_some() {
            return self.held_wait(control, a, wide, reference, mask);
        }
        let func = control & 7;
        let mem = (control >> 4) & 3 == 1;
        if !mem {
            let v = self.reg_by_addr(a as u32) as u64;
            if !compare(func, v & mask, reference & mask) {
                self.note("WAIT_REG_MEM on a register that does not match: continuing");
            }
            return Flow::Next;
        }
        if !valid(a, 8) {
            crate::error!("gpu[{}]: WAIT_REG_MEM on {a:#x} outside guest memory", self.name);
            return Flow::Next;
        }
        // The label is read from guest memory: as for command buffers
        // (`before_fetch`), no home for reads goes over it, and GPU-written
        // parts of one already there are written back first.
        self.before_fetch(a, 8);
        let read = move || if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
        note_waited(a & !7);
        self.last_wait_gpu = false;
        self.last_wait_kind = b'-';
        self.last_wait_func = func;
        let v0 = read();
        if compare(func, v0 & mask, reference & mask) {
            if self.ir_check.is_some() {
                note_early_pass(a, wide, func, mask, reference);
            }
            self.last_wait_kind = b'I';
            label_event(&self.name, b'I', a, v0, reference, at);
            if let Some(e) = self.exec.as_mut() {
                e.xq_label(a, wide, v0);
            }
            return Flow::Next;
        }
        if let Some(c) = &mut self.ir_check {
            c.seal(super::ircheck::Seal::Wait);
        }
        self.relay_ready();
        if let Some((seq, by_cpu, epoch)) = promised(a, wide, func, mask, reference) {
            if let Some(e) = self.exec.as_mut() {
                RELAYED.fetch_add(self.relay_exec as u64, Ordering::Relaxed);
                e.depend_on(seq, by_cpu);
                PROMISED.fetch_add(1, Ordering::Relaxed);
                self.last_wait_kind = b'P';
                self.last_wait_epoch = epoch;
                label_event(&self.name, b'P', a, v0, reference, at);
                self.last_wait_gpu = true;
                return Flow::Next;
            }
        }
        // A matching write made after this command buffer was submitted:
        // hardware queues reach their waits at once and would have seen it.
        // Ours fall behind at times (pipeline compilation) and then waited
        // for a value already gone, e.g. a frame counter compared for
        // equality (run 20261011-062446: acb0x48 waited for 0x7d8 at 0x7dc,
        // and every queue stopped).
        if self.submitted_at.is_some_and(|since| missed_write(a, wide, func, mask, reference, since)) {
            MISSED.fetch_add(1, Ordering::Relaxed);
            self.last_wait_kind = b'M';
            label_event(&self.name, b'M', a, v0, reference, at);
            if let Some(e) = self.exec.as_mut() {
                e.xq_label(a, wide, v0);
            }
            return Flow::Next;
        }
        // A value this queue's recording batch writes on the GPU: its later
        // work follows that write in the batch (`tune gpu_cp_writes`).
        if let Some((v, bytes)) = self.exec.as_ref().and_then(|e| e.open_promise(a)) {
            let v = if wide { v } else { v & 0xFFFF_FFFF };
            if !(wide && bytes < 8) && compare(func, v & mask, reference & mask) {
                OPEN_PROMISED.fetch_add(1, Ordering::Relaxed);
                // Later work follows that write (end-of-pipe writes do not
                // order it by themselves: light end-of-pipe writes, `Exec::gpu_cp_write`).
                if let Some(e) = self.exec.as_mut() {
                    e.order_after_open_writes();
                }
                self.last_wait_kind = b'P';
                self.last_wait_epoch = 0;
                label_event(&self.name, b'P', a, v0, reference, at);
                self.last_wait_gpu = true;
                return Flow::Next;
            }
        }
        // An equality wait on a counter that has moved past the value (its
        // command buffer came after the write: run 20261011-082829, acb0x48
        // waited for 0x706 at 0x70a while pipelines compiled).
        if counter_passed(a, wide, func, mask, reference, false) {
            if COUNTER_PASSED.fetch_add(1, Ordering::Relaxed) < 20 {
                crate::info!("gpu[{}]: WAIT_REG_MEM at {at:#x} for [{a:#x}] == {reference:#x} passed: the counter is at {v0:#x}", self.name);
            }
            // (b'K': passed because its counter moved on; treated as b'M' and b'E' are, named
            // apart in the wait reports since 2026-11-24.)
            self.last_wait_kind = b'K';
            label_event(&self.name, b'K', a, v0, reference, at);
            if let Some(e) = self.exec.as_mut() {
                e.xq_label(a, wide, v0);
            }
            return Flow::Next;
        }
        // In a replayed frame, a wait the title's CPU released when the frame
        // ran passes (`gpu::replay`).
        if super::replay::pass_wait(at, a) {
            self.last_wait_kind = b'M';
            label_event(&self.name, b'M', a, v0, reference, at);
            return Flow::Next;
        }
        // Measurement only (`tune xwait_skip`, unsafe): the graphics CP does
        // not wait for labels compute queue 0x50 wrote last (an upper bound
        // for recording past them; what follows may read stale data). Before
        // the wait is registered (`ACTIVE_WAITS`): until 2026-10-24 it
        // returned after that, and the never-removed entries made every
        // later lookup slower, so its measurements understated the bound.
        if super::tune::xwait_skip() && self.name == "gpu-gfx" && last_write(a).is_some_and(|(q, _, _)| q == "gpu-acb0x50") {
            self.note("`tune xwait_skip`: label waits for gpu-acb0x50 skipped (measurement; pictures may be wrong)");
            return Flow::Next;
        }
        // Measurement only (`tune xwait_skip 2`, unsafe): queue 0x50 does not
        // wait for labels other queues' GPU work wrote last (an upper bound
        // for its recording past them).
        if super::tune::xwait_skip_acb() && self.name == "gpu-acb0x50" && last_write(a).is_some_and(|(q, _, _)| q.starts_with("gpu-") && q != self.name) {
            self.note("`tune xwait_skip 2`: gpu-acb0x50's waits for other queues' labels skipped (measurement; pictures may be wrong)");
            return Flow::Next;
        }
        // Recording goes on past it, held (`Cp::past_wait_ok`).
        if self.past_wait_ok(a) {
            self.last_wait_kind = b'G';
            return self.past_wait_start(control, a, wide, reference, mask, at);
        }
        if let Some(why) = self.past_wait_not(a) {
            note_why(&PAST_WAIT_NOT, why);
        }
        label_event(&self.name, b'S', a, v0, reference, at);
        super::labelhold::blocked(&self.name, at, a);
        // Let recorded work and deferred effects progress while polling; a
        // queue holding this label in an unsubmitted batch submits it.
        self.submit_gpu("wait");
        super::exec::request_label_submit(a);
        let what = format!("WAIT_REG_MEM at {at:#x}: [{a:#x}] & {mask:#x} func {func} ref {reference:#x}");
        self.waiting_on = a;
        // (A label our command processors poll is never held.)
        super::fe2::c4_cp_target(a, 8);
        // Submitters stop waiting for this queue only when the label is not
        // written by its own outstanding GPU work (it may come from them).
        let own = self.exec.as_mut().is_some_and(|e| e.will_write(a, if wide { 8 } else { 4 }));
        if let (Some(f), false) = (self.wait_flag, own) {
            f.store(true, Ordering::SeqCst);
        }
        let hit = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        ACTIVE_WAITS.lock().push(ActiveWait { addr: a, wide, func, mask, reference, hit: hit.clone(), since: Instant::now(), seen: AtomicU64::new(u64::MAX) });
        ensure_label_sampler();
        ACTIVE_COUNT.fetch_add(1, Ordering::AcqRel);
        let t0 = Instant::now();
        let tw = super::timeline::wait_start();
        let use_promise = self.exec.is_some();
        let promises_seen = std::cell::Cell::new(u64::MAX);
        let promises_moved = || {
            let g = PROMISE_GEN.load(Ordering::Acquire);
            promises_seen.replace(g) != g
        };
        // The stages of the commands after this wait are prepared meanwhile
        // (`tune wait_ahead`; checked when used as any made ahead), those
        // of an earlier wait's scan first.
        let mut pending: Vec<Arc<super::ahead::Slot>> = Vec::new();
        if let Some((f, from, end)) = self.wait_ctx.take() {
            if self.ahead.is_empty() {
                let cmds = self.scan_through(&f, from, end);
                self.ahead.extend(cmds);
            }
            pending = self.ahead.iter().flat_map(|c| c.stages.iter().flatten().cloned()).collect();
        }
        let mut next_slot = 0usize;
        let compile_ahead = super::compile::at_waits();
        let mut work = || {
            while next_slot < pending.len() {
                next_slot += 1;
                let slot = &pending[next_slot - 1];
                if super::ahead::prepare_here(slot) {
                    // A compute stage whose pipeline is missing: its compile
                    // starts now, on a compile worker (`tune compile_ahead`).
                    if compile_ahead {
                        if let Some(p) = super::ahead::prepared_compute(slot) {
                            if !super::exec::compute_pipe_known(&p) {
                                super::compile::submit_prepared(p);
                            }
                        }
                    }
                    return true;
                }
            }
            false
        };
        // A label a GPU queue wrote last: its next value comes with a
        // promise, a latched CP write or a GPU-performed write seen
        // (`wake_label`).
        let gpu_label = last_write(a).is_some_and(|(q, _, _)| q.starts_with("gpu-"));
        let probe = super::xwait::probes(&self.name);
        if probe {
            if let Some((q, _, _)) = last_write(a) {
                super::xwait::wait_start(&self.name, &q);
            }
        }
        // (`DS_CRITPATH`: where the awaited write was as the wait began.)
        let chain = super::xwait::critpath_on().then(|| {
            let by = last_write(a).map(|w| w.0).unwrap_or_else(|| "cpu".into());
            super::xwait::chain_begin(&self.name, &by, super::exec::label_unsubmitted(a))
        });
        // An equality wait whose counter moves past its value while this queue waits passes too
        // (`counter_passed`, checked again whenever the label write history gains a value,
        // `LABEL_WRITES_GEN`; the first poll checks once, for history added since the check
        // above): checked only where the wait began until 2026-11-24, a queue that reached it one
        // step late, or whose preparing ahead here (`work`) kept it from polling while the counter
        // went by, waited forever, and every queue with it (the shader-prep branch's cold new
        // game, 2026-11-23: compute queue 0x48 waited for 0xa20 with the counter at 0xa84).
        let counter_gen = std::cell::Cell::new(u64::MAX);
        let counter_moved = std::cell::Cell::new(false);
        let history_moved = std::cell::Cell::new(false);
        let submitted_at = self.submitted_at;
        // (`DS_TIMELINE_ON_CPWAIT=<n>`: the first n waits of the graphics CP of 10 ms or more on
        // a compute queue's label start a timeline of the next flips, `timeline`.)
        let cpwait_capture = self.name == "gpu-gfx" && gpu_label && cpwait_captures_left();
        let captured = std::cell::Cell::new(false);
        // (Checked again once the wait has stalled, when one step on may pass too.)
        let waited_from = Instant::now();
        let counter_stalled = std::cell::Cell::new(false);
        let r = self.poll_until_wake(
            at,
            &what,
            || {
                if cpwait_capture && !captured.get() && t0.elapsed() >= std::time::Duration::from_millis(10) {
                    captured.set(true);
                    cpwait_capture_start(a);
                }
                hit.load(Ordering::SeqCst)
                    || compare(func, read() & mask, reference & mask)
                    || (use_promise && promises_moved() && promised(a, wide, func, mask, reference).is_some())
                    || {
                        let g = LABEL_WRITES_GEN.load(Ordering::Acquire);
                        let stalled = waited_from.elapsed() >= STALL_ONE_STEP;
                        let new_writes = counter_gen.replace(g) != g;
                        let newly_stalled = counter_stalled.replace(stalled) != stalled;
                        (new_writes || newly_stalled) && {
                            // A write can land between the first missed_write check and
                            // ACTIVE_WAITS registration, then be reset. Recheck history,
                            // not only counters: a 0/1 flag is deliberately no counter.
                            // (Once stalled, a counter one step on may pass too.)
                            let missed = (new_writes && submitted_at.is_some_and(|since| missed_write(a, wide, func, mask, reference, since)))
                                || (newly_stalled && stalled && submitted_at.is_some_and(|since| cold_missed(a, wide, func, mask, reference, since)));
                            history_moved.set(missed);
                            let counter = !missed && counter_passed(a, wide, func, mask, reference, stalled);
                            counter_moved.set(counter);
                            missed || counter
                        }
                    }
            },
            &mut work,
            (gpu_label && a % if wide { 8 } else { 4 } == 0).then_some((a, wide)),
        );
        if probe {
            super::xwait::wait_end();
        }
        {
            let by = last_write(a).map(|w| w.0).unwrap_or_else(|| "cpu".into());
            tw.end(&self.name, || match chain {
                Some(c) => format!("wait: label {a:#x} (written by {by}; {})", super::xwait::class_name(c)),
                None => format!("wait: label {a:#x} (written by {by})"),
            });
            let mut g = WAIT_STATS.lock();
            let e = g.get_or_insert_with(HashMap::new).entry((self.name.clone(), by)).or_default();
            e.0 += 1;
            e.1 += t0.elapsed().as_nanos() as u64;
        }
        ACTIVE_WAITS.lock().retain(|w| !std::sync::Arc::ptr_eq(&w.hit, &hit));
        ACTIVE_COUNT.fetch_sub(1, Ordering::AcqRel);
        if let Some(f) = self.wait_flag {
            f.store(false, Ordering::SeqCst);
        }
        let in_memory = compare(func, read() & mask, reference & mask);
        let latched = hit.load(Ordering::SeqCst) && !in_memory;
        if latched {
            LATCHED.fetch_add(1, Ordering::Relaxed);
        }
        // Passed on a promise (its batch may have completed meanwhile).
        let mut kind = if latched { b'L' } else { b'E' };
        if !in_memory && !latched {
            // (A promise first, as the poll checks them: its dependency orders this queue after
            // the write; then the counter.)
            if let (Some((seq, by_cpu, epoch)), Some(e)) = (promised(a, wide, func, mask, reference), self.exec.as_mut()) {
                RELAYED.fetch_add(self.relay_exec as u64, Ordering::Relaxed);
                e.depend_on(seq, by_cpu);
                PROMISED.fetch_add(1, Ordering::Relaxed);
                kind = b'P';
                self.last_wait_epoch = epoch;
            } else if history_moved.get() {
                MISSED.fetch_add(1, Ordering::Relaxed);
                kind = b'M';
            } else if counter_moved.get() {
                if COUNTER_PASSED.fetch_add(1, Ordering::Relaxed) < 20 {
                    crate::info!("gpu[{}]: WAIT_REG_MEM at {at:#x} for [{a:#x}] == {reference:#x} passed while waiting: the counter is at {:#x}", self.name, read());
                }
                kind = b'K';
            }
        }
        self.last_wait_kind = kind;
        label_event(&self.name, kind, a, read(), reference, at);
        if kind != b'P' {
            if let Some(e) = self.exec.as_mut() {
                e.xq_label(a, wide, read());
            }
        }
        self.last_wait_gpu = kind == b'P' || kind == b'L';
        if chain.is_some() {
            let made = (kind == b'P').then(|| PROMISES.lock().as_ref().and_then(|m| m.get(&a).map(|p| p.4))).flatten();
            super::xwait::chain_end(&self.name, made);
        }
        long_wait(&self.name, a, wide, func, mask, reference, at, t0, kind);
        match r {
            Flow::Stop => Flow::Stop,
            _ => Flow::Next,
        }
    }

    /// Gives this command processor its executor; false: none to be had.
    fn make_exec(&mut self) -> bool {
        self.exec = self.relay_parked.take();
        if self.exec.is_none() {
            match super::backend::VulkanQueue::new(&self.name) {
                Ok(e) => self.exec = Some(Box::new(e)),
                Err(e) => {
                    crate::error!("gpu[{}]: no executor: {e}", self.name);
                    self.exec_failed = true;
                }
            }
        }
        self.exec.is_some()
    }

    /// `tune relay_waits`: a compute queue whose submissions so far held no command, only waits and
    /// label writes, gets its executor at its first wait that has to wait, so that it too passes
    /// on a value a submitted batch will write (`promised`) and orders its own label writes behind
    /// that batch (`Exec::depend_on`), instead of standing until the value is in memory: a queue
    /// waiting for its labels then stands with it (a title's graphics queue waiting for its own
    /// last batch by way of a second queue, once a frame). At 0 such an executor is put aside.
    fn relay_ready(&mut self) {
        if !self.compute || self.ir_check.is_some() || self.held.is_some() {
            return;
        }
        if super::tune::relay_waits() {
            let parked = self.relay_parked.is_some();
            if self.exec.is_none() && !self.exec_failed && super::exec::enabled() && self.make_exec() {
                self.relay_exec = true;
                RELAYS.fetch_add(!parked as u64, Ordering::Relaxed);
            }
        } else if self.relay_exec && self.exec.as_ref().is_some_and(|e| !e.busy()) {
            self.relay_parked = self.exec.take();
            self.relay_exec = false;
        }
    }

    /// Spins (then sleeps) until `cond`; reports long waits once.
    fn poll_until(&mut self, at: u64, what: &str, cond: impl Fn() -> bool) -> Flow {
        self.poll_until_wake(at, what, cond, &mut || false, None)
    }

    /// `poll_until`, calling `work` between the checks while it finds
    /// something to do (it returns whether it did).
    /// `wake` (a label's address and width): after its spins the wait sleeps
    /// on the label's address (`wake_label`; at most 1 ms at a time) instead
    /// of yielding and sleeping 100 us between checks.
    fn poll_until_wake(&mut self, at: u64, what: &str, cond: impl Fn() -> bool, work: &mut dyn FnMut() -> bool, wake: Option<(u64, bool)>) -> Flow {
        let start = Instant::now();
        let mut reported = false;
        set_state(&self.name, what.to_string());
        let mut spins = 0u32;
        let yields = 200 + super::tune::wait_yields().min(100_000) as u32;
        while !cond() {
            if crate::gpu::shutting_down() {
                return Flow::Stop;
            }
            if super::replay::force_wait(at, start, what) {
                break;
            }
            if work() {
                continue;
            }
            spins += 1;
            if spins < 200 {
                std::hint::spin_loop();
            } else if let Some((a, wide)) = wake {
                // The value now: a write after this wakes the sleep too.
                let seen: u64 = unsafe { if wide { rd64(a) } else { rd32(a) as u64 } };
                if cond() {
                    break;
                }
                WAKE_SLEEPS.fetch_add(1, Ordering::Relaxed);
                unsafe { crate::platform::os::Win32::System::Threading::WaitOnAddress(a as *const core::ffi::c_void, &seen as *const u64 as *const core::ffi::c_void, if wide { 8 } else { 4 }, 1) };
            } else if spins < yields {
                std::thread::yield_now();
            } else {
                crate::thread::short_sleep(Duration::from_micros(100));
            }
            if !reported && start.elapsed() > Duration::from_secs(3) {
                reported = true;
                let marker = self.markers.last().cloned().unwrap_or_default();
                let a = self.waiting_on;
                let detail = if a != 0 {
                    let cur = unsafe { rd64(a) };
                    match last_write(a) {
                        Some((q, v, pk)) => format!("; value now {cur:#x}, last GPU write {v:#x} by {q} (packet {pk:#x})"),
                        None => format!("; value now {cur:#x}, never written by the GPU"),
                    }
                } else {
                    String::new()
                };
                let mut history = if a != 0 { format!("; recorded writes {}; label history:{}", label_writes(a), label_history(a, 16)) } else { String::new() };
                // (Every queue's state, and this queue's batch: cycles of
                // label waits, FINDINGS.md 2026-10-30 morning and
                // 2026-11-01.)
                let states: Vec<String> = STATE.lock().iter().map(|(n, s)| format!("{n}: {s}")).collect();
                let own = self.exec.as_ref().map(|e| e.wait_report()).unwrap_or_default();
                if a != 0 && label_audit_on() {
                    history.push_str(&label_audit_report(a, self.submitted_at, start));
                }
                history.push_str(&format!("; completed through {}; this queue: {own}; queues: {}", super::exec::completed_seq(), states.join(" | ")));
                crate::warn!("gpu[{}]: waiting > 3 s: {what}{}{detail}{history}", self.name, if marker.is_empty() { String::new() } else { format!(" (marker '{marker}')") });
                // (The label's page as the GPU's imports hold it: a write that went through an
                // import of other pages than the guest's leaves the label unwritten, the tours'
                // hangs, 2026-11-30. On a thread of its own: its readbacks wait for the GPU.)
                if a != 0 {
                    static LABEL_IMPORTS: AtomicU64 = AtomicU64::new(0);
                    if LABEL_IMPORTS.fetch_add(1, Ordering::Relaxed) < 4 {
                        let _ = std::thread::Builder::new().name("label-imports".into()).spawn(move || {
                            crate::warn!("gpu: the waited label {a:#x}: {}; through its imports: {}; mapping {}", super::exec::import_diag(a), super::exec::import_contents(a), crate::mem::describe_host(a, 8));
                        });
                    }
                }
            }
        }
        set_state(&self.name, "running".into());
        self.waiting_on = 0;
        let _ = at;
        Flow::Next
    }

    fn flip(&mut self, handle: i32, index: i32, arg: i64, at: u64, n: u64, p: &dyn Fn(u64) -> u32) {
        // The front end reserved and counted this flip before submitting the list. The
        // recorder only orders its completion after the preceding GPU writes.
        if self.list_mode {
            if self.is_main_gfx() {
                if let Some(e) = self.exec.as_mut() { e.promote_written(); }
            }
            if let Some(shown) = self.list_completion.take() {
                self.effect(true, None, Box::new(move || shown.reached()));
            }
            return;
        }
        // A replayed frame (`gpu::replay`) is not presented (its work
        // completes here as for a flip).
        if super::replay::replaying() {
            self.sync();
        } else if super::tune::flip_async() {
            if super::itemcensus::on() && self.is_main_gfx() {
                super::itemcensus::flip();
            }
            label_event(&self.name, b'F', 0, self.sub_index, 0, at);
            if self.is_main_gfx() {
                if let Some(e) = self.exec.as_mut() {
                    e.promote_written();
                }
            }
            // Queued now, shown once this queue's GPU work before it
            // completed (as the hardware's CP queues it) instead of the
            // command processor waiting for that work here.
            let len = 4 * (n + 1);
            let mut r = crate::hle::libs::videoout::reserve_flip(handle, index, arg);
            if r == Err(crate::hle::libs::videoout::ERR_FLIP_QUEUE_FULL) {
                // (The open batch submitted first: the flips filling the queue commit once
                // the batches holding them complete, and one may be this one: see below.)
                if let Some(e) = self.exec.as_mut() {
                    e.submit_for("flip slot wait");
                }
                set_state(&self.name, format!("flip of buffer {index}: waiting for a free flip slot"));
                while r == Err(crate::hle::libs::videoout::ERR_FLIP_QUEUE_FULL) && !crate::gpu::shutting_down() {
                    std::thread::sleep(Duration::from_micros(500));
                    r = crate::hle::libs::videoout::reserve_flip(handle, index, arg);
                }
                set_state(&self.name, "running".into());
            }
            match r {
                Ok(ticket) => {
                    let shown = super::retire::sink().item(gpu_backend::QueueId(self.eop_source), super::retire::Effect::Flip { ticket });
                    self.effect_of(true, None, Box::new(move || shown.reached()), true);
                }
                Err(e) => crate::warn!("gpu[{}]: flip of buffer {index} (handle {handle:#x}) failed ({e:#x})", self.name),
            }
            self.recheck_dropped();
            let n = crate::gpu::FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
            if super::capture::needs_boundary_sync(n) { self.sync(); }
            note_flip_clock();
            super::capture::on_flip(n);
            if !self.compute {
                super::note_run_ahead();
                if super::frameprobe::on() && self.name == "gpu-gfx" {
                    super::frameprobe::flip([&self.regs.ctx, &self.regs.sh, &self.regs.uc]);
                    super::frameprobe::flip_walk(self.walk_start(), at, len);
                }
                if self.name == "gpu-gfx" && super::runprobe::on() {
                    super::runprobe::flip();
                }
            }
        } else {
            self.sync();
            label_event(&self.name, b'F', 0, self.sub_index, 0, at);
            // A full flip queue stalls the queue (as on hardware), which
            // paces the title through its label waits.
            let mut r = crate::hle::libs::videoout::submit_flip(handle, index, arg);
            if r == crate::hle::libs::videoout::ERR_FLIP_QUEUE_FULL {
                set_state(&self.name, format!("flip of buffer {index}: waiting for a free flip slot"));
                while r == crate::hle::libs::videoout::ERR_FLIP_QUEUE_FULL && !crate::gpu::shutting_down() {
                    std::thread::sleep(Duration::from_micros(500));
                    r = crate::hle::libs::videoout::submit_flip(handle, index, arg);
                }
                set_state(&self.name, "running".into());
            }
            if r != 0 {
                // The packet as executed and as it is in memory now (a
                // command buffer reused before execution shows here).
                let words: Vec<String> = (2..n.min(11)).map(|k| format!("{:08x}", p(k))).collect();
                let now: Vec<String> = (0..n.min(11) + 1).map(|k| at + 4 * k).filter(|&w| guest_readable(w, 4)).map(|w| format!("{:08x}", unsafe { rd32(w) })).collect();
                crate::warn!("gpu[{}]: flip of buffer {index} (handle {handle:#x}) failed ({r:#x}); packet at {at:#x}: args {} (memory now: {}), submitted {} ms ago", self.name, words.join(" "), now.join(" "), self.submitted_at.map_or(0, |t| t.elapsed().as_millis()));
            }
            self.recheck_dropped();
            let n = crate::gpu::FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
            note_flip_clock();
            super::capture::on_flip(n);
        }
    }

    fn wait_safe(&mut self, handle: i32, index: i32, at: u64) -> Flow {
        if crate::hle::libs::videoout::buffer_busy(handle, index) && !super::replay::replaying() {
            // (The open batch submitted first. An asynchronous flip commits once the batch
            // holding it completes (`effect`), and that batch can be this queue's own, still
            // being recorded: the wait then waited for itself. A self-play part was found
            // hung so on 2026-11-22 small hours: the GPU done through the last submission,
            // this queue recording with the flip that queued the buffer in its batch.)
            if let Some(e) = self.exec.as_mut() {
                e.submit_for("display buffer wait");
            }
            let what = format!("WaitUntilSafeForRendering: display buffer {index} is displayed or queued");
            let flow = self.poll_until(at, &what, || !crate::hle::libs::videoout::buffer_busy(handle, index));
            crate::hle::libs::videoout::latency::mark(0);
            return flow;
        }
        crate::hle::libs::videoout::latency::mark(0);
        Flow::Next
    }

    fn lod_stats(&mut self, buf: u64, size: u64, flags: u32) {
        // Hardware LOD statistics (texture streaming feedback): the
        // title reads, per counter bank (T# word 6), the 8-byte entry
        // at 0x40 + 8 * bank: bits 56..59 the finest mip sampled (15:
        // none), bits 32..55 a count (eboot+0xac90b0).
        let mode = super::tune::lod_stats();
        if buf != 0 {
            static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = SEEN.fetch_add(1, Ordering::Relaxed);
            let writable = size >= super::lodstats::BUFFER_BYTES && guest_readable(buf, super::lodstats::BUFFER_BYTES);
            if matches!(mode, 3 | 4) && writable && self.exec.is_some() {
                // Copied after the work recorded so far, written to the
                // title's buffer once that completed (before the label
                // writes behind it).
                let e = self.exec.as_mut().unwrap();
                let slot = super::lodstats::take_slot();
                let reset = (flags >> 19) & 1 != 0;
                e.lod_stats_copy(slot, reset);
                // (The rotated draws' banks so far: `tune lod_late`.)
                let carry = if self.name == "gpu-gfx" { super::lodstats::end_report(reset) } else { None };
                let name = self.name.clone();
                let log = n < 2 || n.is_power_of_two() || n % 1000 == 0;
                let f: Box<dyn FnOnce() + Send> = Box::new(move || {
                    let words = super::exec::lod_stats_words(slot);
                    let (sampled, by_mip) = unsafe { super::lodstats::write_measured(buf, &words, slot, carry.as_ref()) };
                    if log {
                        let mips: Vec<String> = by_mip.iter().enumerate().filter(|&(_, &c)| c > 0).map(|(m, c)| format!("{m}:{c}")).collect();
                        crate::info!("gpu[{name}]: GetLodStats #{n} (buffer {buf:#x}, flags {flags:#x}): {sampled} of 256 counter banks sampled (finest mip:banks {}; measured on the GPU)", mips.join(" "));
                    }
                });
                e.after_gpu(f, Some((buf, super::lodstats::BUFFER_BYTES)), false);
            } else if mode != 0 && writable {
                // Before the label write behind it (a deferred effect).
                let sampled = unsafe { super::lodstats::report(buf, mode, (flags >> 19) & 1 != 0) };
                if n < 2 || n.is_power_of_two() {
                    crate::info!("gpu[{}]: GetLodStats #{n} (buffer {buf:#x}, flags {flags:#x}): {sampled} of 256 counter banks reported as sampled at mip 0 (mode {mode}; stand-in for the hardware counters)", self.name);
                }
            } else if n < 2 || n.is_power_of_two() {
                crate::warn!("gpu[{}]: GetLodStats #{n} (buffer {buf:#x} size {size:#x}, flags {flags:#x}) not written (mode {mode}): the title streams no high mips", self.name);
            }
        }
    }

    /// State packets: registers, index and base state, saved contexts.
    fn state_node(&mut self, state: &State, h: u32, at: u64, p: &dyn Fn(u64) -> u32) {
        match *state {
            State::Set { bank, first, values } => self.set_range(Space::of(bank), first, values, p),
            State::Load { bank, address, pairs } => self.load_pairs(Space::of(bank), address, pairs),
            State::IndexType(v) => self.set_reg(Space::Uc, guest_gpu::opcodes::REG_VGT_INDEX_TYPE, v),
            State::IndexBase(a) => self.index_base = a,
            State::IndexCount(n) => self.index_count = n,
            State::Instances(n) => self.num_instances = n,
            State::DrawIndirectBase(base) | State::DispatchIndirectBase(base) => {
                let dispatch = matches!(state, State::DispatchIndirectBase(_));
                // (Diagnosis, `DS_TRACE_SET_BASE=1`: the first 64 SET_BASE packets.)
                if trace_set_base() {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Ordering::Relaxed) < 64 {
                        crate::info!("gpu[{}]: SET_BASE header {h:#x} words {:#x} {:#x} {:#x} -> {} base {base:#x} (packet {:#x})", self.name, p(0), p(1), p(2), if dispatch { "dispatch" } else { "draw" }, self.packet_addr());
                    }
                }
                if dispatch {
                    self.dispatch_indirect_base = base
                } else {
                    self.draw_indirect_base = base
                }
            }
            State::ClearContext => {
                if !ctx_trace_list().is_empty() {
                    crate::info!("CLEAR_STATE on {} (packet {:#x})", self.name, self.cur_packet);
                }
                self.clear_context()
            }
            State::Context(ContextStack::Clear) => self.clear_context(),
            State::Context(ContextStack::Push) => self.ctx_stack.push(self.regs.ctx.clone()),
            State::Context(ContextStack::Pop) => match self.ctx_stack.pop() {
                Some(c) => {
                    #[cfg(gpu_metal)]
                    self.invalidate_draw_stages();
                    self.regs.ctx = c;
                    self.ctx_dirty = true;
                }
                None => crate::warn!("gpu[{}]: context state pop without push at {at:#x}", self.name),
            },
            State::Context(ContextStack::PushClear) => {
                self.ctx_stack.push(self.regs.ctx.clone());
                self.clear_context();
            }
            State::Context(ContextStack::Unknown(other)) => crate::warn!("gpu[{}]: unknown context state operation {other}", self.name),
            State::ResetShader => {
                #[cfg(gpu_metal)]
                self.invalidate_draw_stages();
                self.regs.sh.fill(0);
            }
            State::ContextControl => {}
        }
    }

    fn marker(&mut self, marker: Marker, p: &dyn Fn(u64) -> u32) {
        let text = match marker {
            Marker::Push { text } => text,
            Marker::Set { text } => {
                self.markers.pop();
                text
            }
            Marker::Pop => {
                self.markers.pop();
                return;
            }
        };
        let bytes: Vec<u8> = (0..text.count).flat_map(|i| p(text.word(i)).to_le_bytes()).collect();
        self.markers.push(String::from_utf8_lossy(&bytes[..bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())]).into_owned());
        if self.markers.len() > 64 {
            self.markers.remove(0);
        }
    }
}

/// The command words before and after `at` (the first 6 calls): where a walk lost its packet
/// framing.
fn words_around(at: u64) -> String {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) >= 6 {
        return String::new();
    }
    let w: Vec<String> = (0..24u64)
        .map(|i| at.wrapping_sub(64).wrapping_add(4 * i))
        .map(|a| if valid(a, 4) { format!("{}{:08x}", if a == at { ">" } else { "" }, unsafe { rd32(a) }) } else { "?".into() })
        .collect();
    format!("; words from {:#x}: {}", at.wrapping_sub(64), w.join(" "))
}

/// EVENT_WRITE event type ZPASS_DONE: the render backends store their occlusion counters.
const ZPASS_DONE: u32 = 0x15;
/// Occlusion-counter dumps the title asked for (status; which titles query at all).
static ZPASS_DUMPS: AtomicU64 = AtomicU64::new(0);

pub fn zpass_status() -> String {
    match ZPASS_DUMPS.load(Ordering::Relaxed) {
        0 => String::new(),
        n => format!("    occlusion queries: {n} counter dumps\n"),
    }
}

/// PIXEL_PIPE_STAT_DUMP: the same dump of the occlusion counters (the form gfx10 titles use,
/// with PIXEL_PIPE_STAT_CONTROL; Ratchet & Clank: Rift Apart's occlusion queries wait for
/// every counter's valid bit, and waited forever when only ZPASS_DONE dumped).
const PIXEL_PIPE_STAT_DUMP: u32 = 0x39;

fn trace_load_later() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TRACE_LOAD_LATER").ok().as_deref() == Some("1"))
}

fn trace_set_base() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TRACE_SET_BASE").ok().as_deref() == Some("1"))
}

/// Draws and dispatches predication skipped.
static PRED_SKIPS: AtomicU64 = AtomicU64::new(0);

/// Draws and dispatches with the predicate bit, by the SET_PREDICATION operation in force (0 none
/// set, 1 zpass, 2 primitive counts, 3 bool64, 4 bool32, 5 another): [executed, skipped].
static PRED_SEEN: [[AtomicU64; 2]; 6] = [const { [const { AtomicU64::new(0) }; 2] }; 6];

/// Status line of `PRED_SEEN` (empty while no packet had the predicate bit).
pub fn pred_line() -> String {
    let v = PRED_SEEN.each_ref().map(|k| k.each_ref().map(|c| c.load(Ordering::Relaxed)));
    if v.iter().flatten().sum::<u64>() == 0 {
        return String::new();
    }
    let names = ["none set", "zpass", "primitive counts", "bool64", "bool32", "other"];
    let parts: Vec<String> = v.iter().zip(names).filter(|(k, _)| k[0] + k[1] > 0).map(|(k, n)| format!("{n} {} run / {} skipped", k[0], k[1])).collect();
    format!("    predicated draws and dispatches, by predication: {}\n", parts.join(", "))
}

/// The value of the next occlusion-counter dump (bit 63: valid). The samples drawn are not counted;
/// the counter only grows, by a large step per dump, so every begin/end pair reads "visible":
/// queries never hide geometry, and predication on them always draws (`Cp::pred_value`).
fn next_zpass() -> u64 {
    static COUNT: AtomicU64 = AtomicU64::new(1 << 20);
    COUNT.fetch_add(1 << 20, Ordering::Relaxed) | 1 << 63
}

/// Bytes from an occlusion-counter dump's address to the end of its last counter: 16 render
/// backends' 64-bit counters at 16-byte steps (the other half of each step is the other dump's of
/// the pair).
const ZPASS_BYTES: u64 = 16 * 15 + 8;

enum Flow {
    Next,
    Skip(u32),
    Chain(u64, u32),
    Stop,
}

#[cfg(all(test, target_os = "linux", gpu_vulkan))]
mod occlusion_tests {
    /// A query as titles write it: its counters cleared by a CP write that is left to the GPU, then
    /// dumped before and after what it counts. Every pair is valid and counted something, and the
    /// memory behind the counters is as it was.
    #[test]
    #[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
    fn a_query_cleared_by_the_gpu_reads_visible() {
        use crate::mem::{MEM, PAGE, VmaKind};
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on(), "run with DS_SECTIONS=1");
        super::super::vk::init().unwrap();
        let len = 0x1_0000u64.next_multiple_of(PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        let phys = MEM.lock().dmem_allocate(0, crate::mem::DMEM_SIZE, len, PAGE, 3).unwrap();
        let a = crate::mem::MMAP_BASE + 0x9000_0000;
        MEM.lock().map(a, len, VmaKind::Direct, prot, phys, 0, "occlusion query test").unwrap();
        let words = ::platform::guestspace::host(a as u64) as *mut u32;
        (0..68).for_each(|k| unsafe { words.add(k).write_volatile(0xDEAD) });
        let mut cp = super::Cp::new("occlusion-query", true);
        let mut exec = super::super::exec::Exec::new("occlusion-query").unwrap();
        exec.begin();
        cp.exec = Some(Box::new(exec));
        let mut send = |op: u32, body: &[u32]| {
            let p = |i: u64| body[i as usize];
            let h = 3 << 30 | (body.len() as u32 - 1) << 16 | op << 8;
            let node = super::ir::decode(0, h, body.len() as u64, &p);
            cp.packet(&node, &p);
        };
        let at = |a: u64| [a as u32, (a >> 32) as u32];
        // (A partial flush: the write after it follows the GPU work before it.)
        send(super::op::EVENT_WRITE, &[0x407]);
        let clear: Vec<u32> = [1 << 30 | 1 << 20 | 2 << 8].into_iter().chain(at(a)).chain([0; 64]).collect();
        send(super::op::WRITE_DATA, &clear);
        assert_eq!(unsafe { words.read_volatile() }, 0xDEAD, "the clearing was not left to the GPU: nothing tested");
        for d in [a, a + 8] {
            send(super::op::EVENT_WRITE, &[super::PIXEL_PIPE_STAT_DUMP, at(d)[0], at(d)[1]]);
        }
        let e = cp.exec.as_mut().unwrap();
        e.submit_for("occlusion query test");
        e.wait_own();
        for rb in 0..16u64 {
            let c = |x: u64| unsafe { (::platform::guestspace::host(((a + 16 * rb + x)) as u64) as *const u64).read_volatile() };
            assert!(c(0) >> 63 == 1 && c(8) >> 63 == 1 && c(8) > c(0), "render backend {rb}: {:#x} {:#x}", c(0), c(8));
        }
        (64..68).for_each(|k| assert_eq!(unsafe { words.add(k).read_volatile() }, 0xDEAD, "past the counters"));
        drop(cp);
        MEM.lock().unmap_range(a, a + len);
    }
}

/// A relay between queues: graphics work that takes the card a while, a label after it; a compute
/// queue with no command of its own waits for that label and writes a second; the graphics queue waits
/// for the second. With `tune relay_waits` both waits pass while the card still works, nothing is in
/// memory before the card is done, and the first label is there whenever the second is. Without it the
/// compute queue stands until the first is in memory.
#[cfg(all(test, target_os = "linux", gpu_vulkan))]
mod relay_tests {
    use crate::mem::{MEM, PAGE, VmaKind};
    use std::time::{Duration, Instant};

    #[test]
    #[ignore = "requires a RADV GPU with dma-buf imports and DS_SECTIONS=1; run alone under the GPU lock"]
    fn a_queue_with_only_waits_and_labels_passes_them_on_in_order() {
        crate::hle::kernel::time::init();
        crate::mem::reserve_guest_range().unwrap();
        assert!(crate::sections::on(), "run with DS_SECTIONS=1");
        super::super::exec::default_on();
        assert!(super::super::exec::enabled(), "no GPU execution");
        let len = 0x1_0000u64.next_multiple_of(PAGE);
        let prot = crate::mem::PROT_CPU_READ | crate::mem::PROT_CPU_WRITE | crate::mem::PROT_GPU_READ | crate::mem::PROT_GPU_WRITE;
        let phys = MEM.lock().dmem_allocate(0, crate::mem::DMEM_SIZE, len, PAGE, 3).unwrap();
        let base = crate::mem::MMAP_BASE + 0x9100_0000;
        MEM.lock().map(base, len, VmaKind::Direct, prot, phys, 0, "relay test").unwrap();
        let read = |a: u64| unsafe { (::platform::guestspace::host(a) as *const u32).read_volatile() };
        let send = |cp: &mut super::Cp, op: u32, body: &[u32]| {
            let p = |i: u64| body[i as usize];
            let h = 3 << 30 | (body.len() as u32 - 1) << 16 | op << 8;
            let node = super::ir::decode(0, h, body.len() as u64, &p);
            cp.packet(&node, &p);
        };
        let label = |cp: &mut super::Cp, a: u64| {
            send(cp, super::op::WRITE_DATA, &[1 << 20 | 5 << 8, a as u32, (a >> 32) as u32, 1]);
            cp.submit_gpu("relay test");
        };
        // (Equal, in memory.)
        let wait = |cp: &mut super::Cp, a: u64| {
            let t = Instant::now();
            cp.wait(3 | 1 << 4, a, false, 1, u32::MAX as u64, 0);
            (t.elapsed(), cp.last_wait_kind)
        };
        let mut gfx = super::Cp::new("test-relay-gfx", false);
        gfx.exec = Some(Box::new(super::super::exec::Exec::new("test-relay-gfx").unwrap()));
        let mut acb = super::Cp::new("test-relay-acb", true);
        // Live: on, off, on again.
        for (round, on) in [true, false, true, false, true].into_iter().enumerate() {
            assert!(super::super::tune::set("relay_waits", on as u64));
            let (first, second) = (base + 0x1000 * round as u64, base + 0x1000 * round as u64 + 0x100);
            let before = super::relayed();
            let e = gfx.exec.as_mut().unwrap();
            e.card_delay(60);
            // (A partial flush: the label follows the work.)
            send(&mut gfx, super::op::EVENT_WRITE, &[0x407]);
            label(&mut gfx, first);
            assert_eq!(read(first), 0, "round {round}: the card was done at once: nothing tested");
            let (took, kind) = wait(&mut acb, first);
            println!("round {round}, relay_waits {}: the compute queue's wait {:.3} ms, {}", on as u8, took.as_secs_f64() * 1e3, kind as char);
            if !on {
                assert_ne!(kind, b'P', "round {round}");
                assert_eq!((read(first), super::relayed()), (1, before), "round {round}: passed before the value was there");
                label(&mut acb, second);
            } else {
                assert_eq!((kind, super::relayed()), (b'P', before + 1), "round {round}");
                label(&mut acb, second);
                let seen = (read(second), read(first));
                assert_eq!(seen, (0, 0), "round {round}: a label in memory while the card worked");
                let (took, kind) = wait(&mut gfx, second);
                println!("round {round}: the graphics queue's wait {:.3} ms, {}", took.as_secs_f64() * 1e3, kind as char);
                assert_eq!(kind, b'P', "round {round}: the graphics queue stood");
                assert_eq!(read(first), 0, "round {round}: it passed only once the card was done");
            }
            let t = Instant::now();
            while read(second) == 0 {
                assert!(t.elapsed() < Duration::from_secs(5), "round {round}: the second label never came");
                std::hint::spin_loop();
            }
            assert_eq!(read(first), 1, "round {round}: the second label before the first");
            for cp in [&mut gfx, &mut acb] {
                if let Some(e) = cp.exec.as_mut() {
                    e.wait_own();
                }
            }
        }
        // The queue's first command after such waits: the executor it has, not a second one.
        let at = |cp: &super::Cp| cp.exec.as_deref().map(|e| e as *const _ as usize);
        let (had, made) = (at(&acb), super::relays());
        assert!(had.is_some() && acb.relay_exec && made == 1, "{made} executors made");
        acb.dispatch([1, 1, 1], 1);
        assert_eq!((at(&acb), acb.relay_exec, super::relays()), (had, false, 1), "after the first dispatch");
        // One that never gave a command goes as it came, used or not.
        let mut idle = super::Cp::new("test-relay-idle", true);
        assert!(super::super::tune::set("relay_waits", 1));
        idle.relay_ready();
        assert!(idle.exec.is_some());
        drop((gfx, acb, idle));
        MEM.lock().unmap_range(base, base + len);
    }
}

#[cfg(test)]
mod dev_clock_tests {
    use super::DevClock;
    use std::time::{Duration, Instant};

    /// A device at 0.998 of the host's rate, read each second with up to 40 us of error either
    /// way: the old anchor stepped back ~2 ms a second; this clock never steps back, never
    /// stands still, and stays within 0.15 ms of the device (a few times the readings' error).
    #[test]
    fn a_slow_device_clock_read_with_noise_goes_on_without_steps() {
        let t0 = Instant::now();
        let dev_at = |ns: u64| (ns as f64 / 10.0 * 0.998) as u64 + 5_000_000_000;
        let mut c = DevClock::first(dev_at(0), t0);
        let mut last = c.at(t0);
        let mut worst = 0f64;
        let noise = [37_000i64, -40_000, 12_000, -3_000, 40_000, -25_000];
        for s in 1..=30u64 {
            for k in 1..=100u64 {
                let ns = (s - 1) * 1_000_000_000 + k * 10_000_000;
                let v = c.at(t0 + Duration::from_nanos(ns));
                assert!(v > last, "second {s}, step {k}: {v} after {last}");
                last = v;
                if s > 3 {
                    worst = worst.max((v - dev_at(ns) as f64).abs());
                }
            }
            let ns = s * 1_000_000_000;
            let off = noise[s as usize % noise.len()];
            c.calibrated(dev_at((ns as i64 + off) as u64), t0 + Duration::from_nanos(ns));
            assert!(c.at(t0 + Duration::from_nanos(ns)) >= last);
        }
        // (Device units are 10 ns: 0.15 ms = 15,000.)
        assert!(worst < 15_000.0, "worst {worst}");
        assert!((c.measured - 0.998).abs() < 0.0002, "rate {}", c.measured);
    }

    /// A reading 0.25 s or more off, either way (sleep and wake, a counter started anew): a new
    /// anchor at once, and the latest value given starts anew with it; less than that is bent in.
    #[test]
    fn a_reading_far_off_is_a_new_anchor_either_way() {
        use std::sync::atomic::{AtomicU32, AtomicU64};
        let t0 = Instant::now();
        let mut c = DevClock::first(1_000_000_000, t0);
        let (last, seen) = (AtomicU64::new(0), AtomicU32::new(0));
        let at = |s: u64| t0 + Duration::from_secs(s);
        assert_eq!(super::not_back(&last, &seen, c.at(at(1)) as u64, c.anchors), 1_100_000_000);
        // (0.2 s back: bent in, no anchor; the value given does not go back.)
        c.calibrated(1_100_000_000 - 20_000_000, at(1));
        assert_eq!(c.anchors, 0);
        assert_eq!(super::not_back(&last, &seen, c.at(at(1)) as u64, c.anchors), 1_100_000_000);
        // 30 s back (a counter started anew): taken at once.
        c.calibrated(5_000, at(2));
        assert_eq!((c.at(at(2)) as u64, c.anchors), (5_000, 1));
        assert_eq!(super::not_back(&last, &seen, c.at(at(2)) as u64, c.anchors), 5_000);
        assert!(super::not_back(&last, &seen, c.at(at(3)) as u64, c.anchors) > 5_000);
        // An hour ahead (sleep and wake): taken at once too.
        let woke = 5_000 + 3_600 * 100_000_000;
        c.calibrated(woke, at(4));
        assert_eq!((c.at(at(4)) as u64, c.anchors), (woke, 2));
        assert_eq!(super::not_back(&last, &seen, c.at(at(4)) as u64, c.anchors), woke);
    }
}

#[cfg(test)]
mod tests {
    /// A scan's list is used again by its thread, emptied; a very long one is not kept.
    #[test]
    fn a_scans_lists_are_used_again() {
        use super::Kept;
        std::thread::spawn(|| {
            let mut a: Kept<u64> = Kept::new();
            a.extend(0..100);
            let at = a.as_ptr();
            drop(a);
            let (a, b): (Kept<u64>, Kept<u64>) = (Kept::new(), Kept::new());
            assert_eq!((a.as_ptr(), a.len(), b.capacity()), (at, 0, 0));
            drop(Kept(vec![0u32; Kept::<u32>::LONGEST + 1]));
            assert_eq!(Kept::<u32>::new().capacity(), 0);
        })
        .join()
        .unwrap();
    }

    /// Race: the five lists of a run's scan, grown anew as before against kept, for runs of 3 to
    /// 400 commands.
    #[test]
    #[ignore = "a race of two ways, for the numbers; no card, no game"]
    fn race_of_scan_lists() {
        use super::Kept;
        const RUNS: [u64; 8] = [3, 12, 40, 7, 130, 20, 400, 5];
        macro_rules! scan {
            ($list:ident, $n:expr) => {{
                let (mut a, mut b, mut c, mut d, mut e): ($list<u64>, $list<u64>, $list<u32>, $list<u64>, $list<(u64, u64)>) = ($list::new(), $list::new(), $list::new(), $list::new(), $list::new());
                for i in 0..$n {
                    a.push(i);
                    b.push(i * 2);
                    c.push(1);
                    d.push(i ^ 5);
                    if i % 4 == 0 {
                        e.push((i, 20));
                    }
                }
                a.iter().chain(b.iter()).chain(d.iter()).sum::<u64>() + c.iter().map(|&x| x as u64).sum::<u64>() + e.iter().map(|x| x.0 + x.1).sum::<u64>()
            }};
        }
        let mut took = [Vec::new(), Vec::new()];
        for round in 0..24 {
            let mut sums = [0u64; 2];
            for way in if round % 4 == 0 || round % 4 == 3 { [0, 1] } else { [1, 0] } {
                let t = std::time::Instant::now();
                for i in 0..40_000 {
                    let n = std::hint::black_box(RUNS[i % RUNS.len()]);
                    sums[way] += if way == 0 { scan!(Vec, n) } else { scan!(Kept, n) };
                }
                took[way].push(t.elapsed().as_nanos() as f64 / 40_000.0);
            }
            assert_eq!(sums[0], sums[1]);
        }
        let faster = took[0].iter().zip(&took[1]).filter(|(a, b)| b < a).count();
        took.iter_mut().for_each(|t| t.sort_by(f64::total_cmp));
        println!("RACE scan lists, ns a run: grown anew {:.0} ({:.0} to {:.0}) | kept {:.0} ({:.0} to {:.0}) | {faster} of 24", took[0][12], took[0][0], took[0][23], took[1][12], took[1][0], took[1][23]);
    }

    /// A name is kept once, whichever thread asks, and comes back as it was.
    #[test]
    fn a_queues_name_is_kept_once() {
        let own = String::from("test-kept-acb0x40");
        let a = super::kept_name(&own);
        let b = std::thread::spawn(|| super::kept_name("test-kept-acb0x40")).join().unwrap();
        assert_eq!(a, own);
        assert!(std::ptr::eq(a, b) && std::ptr::eq(a, super::kept_name(&own)));
        assert_ne!(super::kept_name("test-kept-acb0x4"), a);
        assert_eq!(super::kept_name(""), "");
    }

    /// Race: a queue's name for a record, copied as before against kept once.
    #[test]
    #[ignore = "a race of two ways, for the numbers; no card, no game"]
    fn race_of_copied_and_kept_names() {
        const N: usize = 4096;
        let names: Vec<String> = ["gpu-gfx", "gpu-acb0x30", "gpu-acb0x40", "gpu-gfx-par3"].map(String::from).to_vec();
        // (A list of the last 4,096 records, as the label log is: each new one frees the oldest.)
        let mut copied: std::collections::VecDeque<String> = (0..N).map(|i| names[i % 4].clone()).collect();
        let mut kept: std::collections::VecDeque<&'static str> = (0..N).map(|i| super::kept_name(&names[i % 4])).collect();
        let mut took = [Vec::new(), Vec::new()];
        for round in 0..24 {
            for way in if round % 4 == 0 || round % 4 == 3 { [0, 1] } else { [1, 0] } {
                let t = std::time::Instant::now();
                for i in 0..200_000 {
                    // (Mostly one queue, as on its thread.)
                    let n = std::hint::black_box(&names[if i % 16 == 0 { i / 16 % 4 } else { 0 }]);
                    if way == 0 {
                        copied.pop_front();
                        copied.push_back(n.to_string());
                    } else {
                        kept.pop_front();
                        kept.push_back(super::kept_name(n));
                    }
                }
                took[way].push(t.elapsed().as_nanos() as f64 / 200_000.0);
            }
        }
        assert!(copied.iter().map(String::as_str).eq(kept.iter().copied()), "the records differ");
        let faster = took[0].iter().zip(&took[1]).filter(|(a, b)| b < a).count();
        for t in &mut took {
            t.sort_by(f64::total_cmp);
        }
        println!("RACE a record's name: copied {:.1} ns ({:.1} to {:.1}), kept {:.1} ns ({:.1} to {:.1}); kept faster in {faster} of 24", took[0][12], took[0][0], took[0][23], took[1][12], took[1][0], took[1][23]);
    }

    /// An emptied indexed indirect record (no index, its first index past the buffer: GTA's
    /// culling) is dropped at once, counted apart; one that draws inside the buffer is drawn.
    #[test]
    fn an_empty_indexed_record_past_its_buffer_is_dropped_at_once() {
        use std::sync::atomic::Ordering;
        if !super::drop_empty_args() {
            assert!(super::empty_index_args(&[0, 1, 0x7fff_ffff, 0, 0]));
            return;
        }
        let mut cp = super::Cp::new("test-gfx", false);
        cp.index_count = 717_312;
        let before = super::ARGS_BEYOND[2].load(Ordering::Relaxed);
        let t = std::time::Instant::now();
        assert_eq!(cp.checked_index_args(0, [0, 1, 0x7fff_ffff, 0, 0]), None);
        assert!(super::ARGS_BEYOND[2].load(Ordering::Relaxed) > before, "counted as empty");
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
        assert_eq!(cp.checked_index_args(0, [36, 1, 600, 0, 0]), Some([36, 1, 600, 0, 0]));
    }

    /// A new queue's context holds the clear-state values: colour writes in normal mode
    /// (CB_COLOR_CONTROL 0x202) before any packet sets them.
    #[test]
    fn a_new_queue_starts_in_the_clear_state() {
        let cp = super::Cp::new("test-gfx", false);
        assert_eq!((cp.regs.ctx[0x202] >> 4) & 7, 1, "CB_COLOR_CONTROL mode");
    }

    /// Two packets of three and two draws: each draw recorded alone has its packet's count in the
    /// register, and so has its row of a batched run over both, whose host index goes on to 4.
    #[test]
    fn a_multi_draws_index_counts_within_its_packet() {
        let word = 1 << 31 | (0x8C + 20);
        let mut sh = vec![0u32; 0x100];
        let mut rows: Vec<Vec<u32>> = Vec::new();
        for n in [3u32, 2] {
            for i in 0..n {
                let (loc, v) = ir::DrawIndex(word).register(i).unwrap();
                sh[loc as usize] = v;
                assert_eq!(sh[0x8C + 20], i, "a draw of its own");
                rows.push(sh[0x8C..0x8C + 21].to_vec());
            }
        }
        let by_host_index: Vec<u32> = rows.iter().map(|r| r[20]).collect();
        assert_eq!(by_host_index, [0, 1, 2, 0, 1], "a batched run's rows");
        assert!(rows.iter().all(|r| r[..20].iter().all(|&x| x == 0)), "no other register");
        // Not enabled, or no register named: none written.
        assert_eq!(ir::DrawIndex(0x8C + 20).register(1), None);
        assert_eq!(ir::DrawIndex(1 << 31).register(1), None);
    }

    use super::*;

    /// DMA_DATA copies the GPU may do: apart and in dwords; a copy onto itself does nothing.
    #[test]
    fn dma_copies() {
        assert_eq!(dma_copy(0x1000, 0x1000, 0xd2c0, false, false), DmaCopy::Nothing);
        assert_eq!(dma_copy(0x1000, 0x2000, 0x1000, false, false), DmaCopy::Gpu);
        assert_eq!(dma_copy(0x2000, 0x1000, 0x1000, false, false), DmaCopy::Gpu);
        assert_eq!(dma_copy(0x1000, 0x1ffc, 0x1000, false, false), DmaCopy::Cpu);
        assert_eq!(dma_copy(0x1ffc, 0x1000, 0x1000, false, false), DmaCopy::Cpu);
        assert_eq!(dma_copy(0x1000, 0x2000, 6, false, false), DmaCopy::Cpu);
        assert_eq!(dma_copy(0x1000, 0x1000, 4, true, false), DmaCopy::Cpu);
        // (`tune odd_copies`: odd lengths between dword addresses.)
        assert_eq!(dma_copy(0x1000, 0x3000, 0x1002, false, false), DmaCopy::Cpu);
        assert_eq!(dma_copy(0x1000, 0x3000, 0x1002, false, true), DmaCopy::Gpu);
        assert_eq!(dma_copy(0x1002, 0x3000, 0x1002, false, true), DmaCopy::Cpu);
        assert_eq!(dma_copy(0x1000, 0x2000, 0x1002, false, true), DmaCopy::Cpu);
    }


    #[test]
    fn early_submit_only_for_a_releasing_value() {
        // A 32-bit counter waited for >= 0x100: earlier counts do not release it.
        assert!(!write_may_release(0x1000, false, 5, u64::MAX, 0x100, 0x1000, 0xff, 4));
        assert!(write_may_release(0x1000, false, 5, u64::MAX, 0x100, 0x1000, 0x100, 4));
        // Equality: only the value itself.
        assert!(!write_may_release(0x1000, false, 3, 0xFFFF_FFFF, 7, 0x1000, 8, 4));
        assert!(write_may_release(0x1000, false, 3, 0xFFFF_FFFF, 7, 0x1000, 7, 4));
        // The other half of the slot, or another slot: never.
        assert!(!write_may_release(0x1004, false, 5, u64::MAX, 0, 0x1000, 1, 4));
        assert!(!write_may_release(0x1008, false, 5, u64::MAX, 0, 0x1000, 1, 4));
        // An 8-byte write covering a 4-byte wait in its upper half.
        assert!(write_may_release(0x1004, false, 3, u64::MAX, 2, 0x1000, 2 << 32 | 9, 8));
        assert!(!write_may_release(0x1004, false, 3, u64::MAX, 9, 0x1000, 2 << 32 | 9, 8));
        // Part of a 64-bit wait: the other half is unknown, so it may release.
        assert!(write_may_release(0x1000, true, 3, u64::MAX, 1 << 40, 0x1000, 0, 4));
    }

    fn history(addr: u64, values: &[u64]) {
        let mut g = LABEL_WRITES.lock();
        let h = g.get_or_insert_with(Default::default).entry(addr).or_default();
        h.clear();
        h.extend(values.iter().map(|&v| (Instant::now(), v)));
    }

    #[test]
    fn late_flag_write_between_check_and_registration_is_observable() {
        let addr = 0x39003900;
        note_waited(addr);
        let since = Instant::now();
        assert!(!missed_write(addr, false, 3, u32::MAX as u64, 1, since));
        // No active waiter yet; the GPU writes and the title resets the word.
        gpu_label_written("test-late-flag", addr, 1, 4);
        assert!(missed_write(addr, false, 3, u32::MAX as u64, 1, since));
        assert!(!counter_passed(addr, false, 3, u32::MAX as u64, 1, false));
        // A second submission must not consume the earlier frame's flag. A repeated
        // write refreshes the time AND generation so its poll sees this frame's write.
        let later = Instant::now();
        assert!(!missed_write(addr, false, 3, u32::MAX as u64, 1, later));
        let before = LABEL_WRITES_GEN.load(Ordering::Acquire);
        gpu_label_written("test-late-flag", addr, 1, 4);
        assert!(LABEL_WRITES_GEN.load(Ordering::Acquire) > before);
        assert!(missed_write(addr, false, 3, u32::MAX as u64, 1, later));
    }

    /// Equality waits on frame counters that moved on pass; waits on flags,
    /// on values not yet reached and on counters that jump do not.
    #[test]
    fn counter_passed_rule() {
        let m = 0xFFFF_FFFF;
        history(0x1000, &[0x7fe, 0x7ff, 0x800, 0x801, 0x802, 0x803, 0x804, 0x805]);
        assert!(counter_passed(0x1000, false, 3, m, 0x801, false));
        assert!(!counter_passed(0x1000, false, 3, m, 0x804, false), "one step behind may still come");
        assert!(!counter_passed(0x1000, false, 3, m, 0x806, false), "not reached yet");
        assert!(!counter_passed(0x1000, false, 2, m, 0x801, false), "only equality waits");
        // Counting by 2 (run 20261011-105452: 0x82c 0x82e 0x830 0x832).
        history(0x1008, &[0x82c, 0x82e, 0x830, 0x832, 0x834]);
        assert!(counter_passed(0x1008, false, 3, m, 0x82e, false));
        assert!(!counter_passed(0x1008, false, 3, m, 0x832, false));
        // The waited value before the recorded window.
        history(0x1010, &[0x802, 0x803, 0x803, 0x804, 0x805]);
        assert!(counter_passed(0x1010, false, 3, m, 0x801, false));
        assert!(!counter_passed(0x1010, false, 3, m, 0x700, false), "too far behind the window");
        // A flag (0 -> 1 -> 0) is not a counter.
        history(0x1018, &[0, 1, 0, 1]);
        assert!(!counter_passed(0x1018, false, 3, m, 0, false));
        // A counter that was reset is not trusted, while the reset is in the window (for the
        // values after it too).
        history(0x1020, &[0x10, 0x11, 0x0, 0x1, 0x2, 0x3]);
        assert!(!counter_passed(0x1020, false, 3, m, 0x11, false));
        assert!(!counter_passed(0x1020, false, 3, m, 0x1, false));
        // A ring (values counted modulo 4) is no counter: a queue waiting at 2 for its next 1 is
        // not passed at 3 (the review of 2026-11-24).
        history(0x1030, &[0, 1, 2, 3, 0, 1, 2, 3]);
        assert!(!counter_passed(0x1030, false, 3, m, 1, false));
        // A counter reset (at a load, say) is trusted again once it has counted 8 steps.
        history(0x1038, &[0x10, 0x11, 0x0, 0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7, 0x8, 0x9]);
        assert!(counter_passed(0x1038, false, 3, m, 0x2, false));
        assert!(!counter_passed(0x1038, false, 3, m, 0x11, false), "before the reset");
        // A queue that reaches its wait one step late is not passed then, but once the counter
        // moves on again, which the wait's polling now checks (2026-11-24: acb0x48 waited for
        // 0xa20 while the counter went on to 0xa84, and every queue stopped).
        history(0x1028, &[0xa1c, 0xa1e, 0xa20, 0xa22]);
        assert!(!counter_passed(0x1028, false, 3, m, 0xa20, false), "one step on: may still be a flag");
        history(0x1028, &[0xa1c, 0xa1e, 0xa20, 0xa22, 0xa24]);
        assert!(counter_passed(0x1028, false, 3, m, 0xa20, false));
        // One step on passes only a stalled wait, when the waited value was written and the whole
        // window is one run of 8 steps or more (2026-11-26 -060518: the wait for 0x140e at 0x1410,
        // counting by 2 over 12 writes).
        history(0x1040, &[0x13fa, 0x13fc, 0x13fe, 0x1400, 0x1402, 0x1404, 0x1406, 0x1408, 0x140a, 0x140c, 0x140e, 0x1410]);
        assert!(!counter_passed(0x1040, false, 3, m, 0x140e, false), "one step on: only once stalled");
        assert!(counter_passed(0x1040, false, 3, m, 0x140e, true));
        assert!(!counter_passed(0x1040, false, 3, m, 0x1410, true), "the value now");
        assert!(!counter_passed(0x1040, false, 3, m, 0x1412, true), "not reached yet");
        // Not after a break in the window, stalled or not (a label reset each cycle: a waiter of
        // the next cycle must not pass at this cycle's next value; the review of 2026-11-26).
        history(0x1048, &[0x10, 0x11, 0x0, 0x2, 0x4, 0x6, 0x8, 0xa, 0xc, 0xe, 0x10, 0x12]);
        assert!(!counter_passed(0x1048, false, 3, m, 0x10, true), "one step on after a reset");
        assert!(counter_passed(0x1048, false, 3, m, 0xe, true), "two steps on, as before");
    }

    #[test]
    fn register_snapshots_hold_the_written_part() {
        // A snapshot's registers, then zeros up to the current high mark
        // (written after the snapshot), the rest untouched (never written).
        let mut dst = vec![7u32; 8];
        copy_prefix(&mut dst, &[1, 2, 3], 6);
        assert_eq!(dst, [1, 2, 3, 0, 0, 0, 7, 7]);
        // Writes to a snapshot grow it and raise the mark; beyond the file
        // they are ignored.
        let mut v = vec![1u32, 2];
        put_reg(&mut v, Space::Sh, 4, 3, 9);
        assert_eq!(v, [1, 2, 0, 9]);
        assert!(high(Space::Sh, SH_DWORDS) >= 4);
        put_reg(&mut v, Space::Sh, 4, 4, 5);
        assert_eq!(v.len(), 4);
    }

    #[test]
    fn register_ranges_copy_like_single_writes() {
        // A SET_*_REG payload at 0x1000 (fetched): registers 3.. get 10, 11,
        // 12; a range past the file's end stops at it.
        let f = Fetched { base: 0x1000, words: vec![10, 11, 12, 13, 14], live: false };
        let mut a = vec![7u32; 2];
        put_regs(&mut a, Space::Ctx, 64, 3, &f, 0x1000, 3);
        let mut b = vec![7u32; 2];
        for j in 0..3 {
            put_reg(&mut b, Space::Ctx, 64, 3 + j, 10 + j as u32);
        }
        assert_eq!(a, b);
        assert_eq!(a, [7, 7, 0, 10, 11, 12]);
        let mut c = Vec::new();
        put_regs(&mut c, Space::Ctx, 5, 3, &f, 0x1004, 4);
        assert_eq!(c, [0, 0, 0, 11, 12]);
        assert_eq!(f.slice(0x1008, 3), Some(&[12u32, 13, 14][..]));
        assert_eq!(f.slice(0x1010, 2), None, "straddles the fetched words");
    }

    #[test]
    fn chunks_split_at_equal_cost() {
        // Commands 0..4 are the main command processor's; 4..16 go to three
        // workers. The last four cost three times the others.
        let mut c = vec![1.0f32; 16];
        for x in c.iter_mut().skip(12) {
            *x = 3.0;
        }
        // Total 8 + 12 = 20 over three chunks: cuts where ~6.7 and ~13.3
        // are reached.
        assert_eq!(cost_firsts(&c, 4, 16, 3, 2), Some(vec![4, 11, 14]));
        // Equal costs: equal counts.
        assert_eq!(cost_firsts(&[1.0; 16], 4, 16, 3, 2), Some(vec![4, 8, 12]));
        // Chunks keep their minimum size.
        let mut d = vec![1.0f32; 16];
        d[4] = 100.0;
        assert_eq!(cost_firsts(&d, 4, 16, 3, 3), Some(vec![4, 7, 10]));
        // Unmeasured commands: no split by cost.
        let mut e = vec![1.0f32; 16];
        e[9] = f32::NAN;
        assert_eq!(cost_firsts(&e, 4, 16, 3, 2), None);
        // Main's part may stay unmeasured.
        let mut g = vec![f32::NAN; 16];
        for x in g.iter_mut().skip(4) {
            *x = 1.0;
        }
        assert_eq!(cost_firsts(&g, 4, 16, 3, 2), Some(vec![4, 8, 12]));
    }
}

#[cfg(test)]
mod multi_run_tests {
    use super::*;
    use crate::mem::{self, MEM, PAGE, VmaKind};

    /// A run may begin at a multi-draw where the switch says so, and only on the graphics queue;
    /// the scan holds it wherever it stands, with its arguments and count to wait for and its
    /// draws. (In a child process: it maps guest memory and sets a switch.)
    #[test]
    fn a_run_begins_at_a_multi_draw() {
        const CHILD: &str = "PRISM5_MULTI_RUN_TEST";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "gpu::cp::multi_run_tests::a_run_begins_at_a_multi_draw", "--nocapture"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && text.contains("1 passed"), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        mem::reserve_guest_range().unwrap();
        let base = {
            let mut m = MEM.lock();
            let va = m.find_free(mem::MMAP_BASE, PAGE, PAGE, mem::TITLE_END).unwrap();
            m.map(va, PAGE, VmaKind::Flexible, mem::PROT_CPU_READ | 2, 0, 0, "multi run test").unwrap();
            va
        };
        let packet = |opc: u32, body: &[u32]| -> Vec<u32> {
            let mut p = vec![0xC000_0000 | (body.len() as u32 - 1) << 16 | opc << 8];
            p.extend_from_slice(body);
            p
        };
        let records = base + 0x800;
        let count = base + 0xF00;
        // Offset, base vertex and start instance registers, draw index (bit 30: count from
        // memory), count, its address, stride, initiator.
        let multi = |offset: u32, n: u32| packet(op::DRAW_INDEX_INDIRECT_MULTI, &[offset, 0, 0, 0, n, 0, 0, 20, 0]);
        let counted = |offset: u32, n: u32| packet(op::DRAW_INDEX_INDIRECT_MULTI, &[offset, 0, 0, 1 << 30, n, count as u32, (count >> 32) as u32, 20, 0]);
        let plain = || packet(op::DRAW_INDEX_AUTO, &[3, 2]);
        let write = |packets: &[Vec<u32>]| {
            let mut a = base;
            for &w in packets.iter().flatten() {
                unsafe { (::platform::guestspace::host(a as u64) as *mut u32).write(w) };
                a += 4;
            }
            a
        };
        let mut gfx = Cp::new("gpu-gfx", false);
        gfx.draw_indirect_base = records;
        let compute = Cp::new("test-multi-acb", true);
        // What may begin a run.
        assert!(super::super::tune::set("run_multi_start", 0));
        assert!(gfx.begins_run(op::DRAW_INDEX_AUTO) && !gfx.begins_run(op::DRAW_INDEX_INDIRECT_MULTI));
        assert!(super::super::tune::set("run_multi_start", 1));
        assert!(gfx.begins_run(op::DRAW_INDEX_AUTO) && gfx.begins_run(op::DRAW_INDEX_INDIRECT_MULTI) && gfx.begins_run(op::DRAW_INDIRECT_MULTI));
        assert!(!compute.begins_run(op::DRAW_INDEX_INDIRECT_MULTI) && !gfx.begins_run(op::SET_SH_REG));
        let mut scan = |end: u64| gfx.plan_scan(&Fetched { base, words: Vec::new(), live: false }, base, end, PAR_MAX);
        // With bundles a packet is one command and its records stay on the GPU; one with its draw's
        // number or first vertex in a register is drawn one by one, and counts and waits like it.
        assert!(super::super::tune::set("bundle_draws", 3));
        let s = scan(write(&[multi(0, 4), plain(), multi(100, 3)]));
        assert_eq!((s.draws.to_vec(), s.bundled, s.cpu_args), (vec![1, 1, 1], true, false));
        for body in [[0, 0, 0, 1 << 31 | 0x8C, 4, 0, 0, 20, 0], [0, 0x8C, 0, 0, 4, 0, 0, 20, 0]] {
            let s = scan(write(&[packet(op::DRAW_INDEX_INDIRECT_MULTI, &body), plain()]));
            assert_eq!((s.draws.to_vec(), s.bundled, s.cpu_args), (vec![4, 1], false, true), "{body:x?}");
        }
        assert!(super::super::tune::set("bundle_draws", 0));
        // Two multi-draws around a plain draw.
        let end = write(&[multi(0, 4), plain(), multi(100, 3)]);
        let s = scan(end);
        assert_eq!((s.ends.len(), s.run_end, s.draws.to_vec()), (3, end, vec![4, 1, 3]));
        assert_eq!(*s.args, vec![(records, 80), (records + 100, 60)]);
        assert!(s.cpu_args);
        // A count from memory: waited for with the records it may have; its draws are not known.
        let end = write(&[counted(0, 8), plain()]);
        let s = scan(end);
        assert_eq!((s.ends.len(), s.draws.to_vec()), (2, vec![1, 1]));
        assert_eq!(*s.args, vec![(count, 4), (records, 160)]);
    }

    /// Plain commands split as ever; a multi-draw's records count where asked, and no chunk is empty.
    #[test]
    fn a_run_is_as_long_as_its_draws() {
        let plain = [1u32; 100];
        for by_draws in [false, true] {
            assert_eq!(run_chunks(&plain, by_draws, 0, 64, 21, 9), Some((4, 21)));
            assert_eq!(run_chunks(&plain[..63], by_draws, 0, 64, 21, 9), None);
        }
        // Twenty packets of five draws.
        let multi = [5u32; 20];
        assert_eq!(run_chunks(&multi, false, 0, 64, 21, 9), None);
        assert_eq!(run_chunks(&multi, true, 0, 64, 21, 9), Some((4, 5)));
        // One packet can't be split; two can.
        assert_eq!(run_chunks(&[500], true, 0, 64, 21, 9), None);
        assert_eq!(run_chunks(&[500, 1], true, 0, 64, 21, 9), Some((2, 1)));
        // Forty packets of fifty draws ahead of 160 plain ones: two packets are a chunk's least, and
        // the main command processor's part is no longer 21 of the large ones.
        let mixed: Vec<u32> = [50; 40].into_iter().chain([1; 160]).collect();
        assert_eq!(run_chunks(&mixed, true, 0, 64, 21, 9), Some((9, 2)));
        assert_eq!(commands_for_share(&mixed, 0.5 / 8.5, 2, 200 - 8 * 2), 2);
        assert_eq!(run_chunks(&mixed, false, 0, 64, 21, 9), Some((9, 21)));
        // The main command processor's share is of the draws, within what leaves each chunk its least.
        assert_eq!(commands_for_share(&multi, 0.25, 5, 5), 5);
        assert_eq!(commands_for_share(&[10, 1, 1, 1, 1, 1, 1, 1, 1, 2], 0.5, 1, 9), 1);
        assert_eq!(commands_for_share(&plain, 0.25, 21, 37), 25);
        assert_eq!(commands_for_share(&[500, 1], 0.5, 1, 1), 1);
        // With packets shared, one large enough for two parts is cut inside: as many chunks as its
        // draws give. Smaller packets and plain commands split as before.
        assert_eq!(run_chunks(&[500], true, 8, 64, 21, 9), Some((9, 1)));
        assert_eq!(run_chunks(&[500, 1], true, 8, 64, 21, 9), Some((9, 1)));
        assert_eq!(run_chunks(&[500], false, 8, 64, 21, 9), None);
        assert_eq!(run_chunks(&multi, true, 8, 64, 21, 9), run_chunks(&multi, true, 0, 64, 21, 9));
        assert_eq!(run_chunks(&plain, true, 8, 64, 21, 9), run_chunks(&plain, true, 0, 64, 21, 9));
    }
}

#[cfg(test)]
mod whole_run_tests {
    use super::*;
    #[test]
    fn whole_split_covers_commands_once_in_order() {
        for n in 128..1024 {
            for chunks in 2..=8 {
                for whole in [false, true] {
                    let (main, m) = recording_split(n, chunks, 16, 1.0, whole);
                    let per = (n - main) / m;
                    let starts: Vec<_> = (0..m).map(|i| main + i * per).collect();
                    assert_eq!(starts[0], main);
                    assert_eq!(main == 0, whole);
                    let mut covered = main;
                    for (i, &start) in starts.iter().enumerate() {
                        let end = starts.get(i + 1).copied().unwrap_or(n);
                        assert_eq!(covered, start);
                        assert!(end - start >= 16);
                        covered = end;
                    }
                    assert_eq!(covered, n);
                }
            }
        }
    }
    #[test]
    fn whole_run_excludes_each_ordering_hazard() {
        let mut s = PlanScan { ends: Kept(vec![4, 8]), ats: Kept(vec![0, 4]), draws: Kept(vec![1, 1]), progs: Kept(vec![0, 0]), args: Kept(vec![]), cpu_args: false, bundled: false, passed: vec![], stamps: vec![], own_waits: vec![], cp_writes: vec![], sync: false, sig: 1, why: 0, run_end: 8 };
        assert!(s.pure_direct());
        s.args.push((1, 4)); assert!(!s.pure_direct()); s.args.clear();
        s.passed.push((1, 2, false)); assert!(!s.pure_direct()); s.passed.clear();
        s.own_waits.push(1); assert!(!s.pure_direct()); s.own_waits.clear();
        s.cp_writes.push((1, 2, 4)); assert!(!s.pure_direct()); s.cp_writes.clear();
        s.sync = true; assert!(!s.pure_direct());
    }
}

/// The first 32 CP copies with a register or GDS end are logged with their
/// operands (a title's queues that pass values through GDS or registers:
/// which labels and counters they touch).
/// `DS_GDS_LOAD=1`: DMA_DATA from memory into GDS copied by the GPU in order (`Exec::gds_load`)
/// rather than after a drain. Off by default until checked against Madden 27's device loss (its
/// GDS counter loads from a save slot; a stale count once lost the device).
fn gds_load_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_GDS_LOAD").ok().as_deref() == Some("1"))
}

fn gds_note(queue: &str, packet: u64, what: impl FnOnce() -> String) {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 32 {
        crate::info!("gpu[{queue}]: {} (packet {packet:#x})", what());
    }
}

/// A GDS dword (byte offset, wrapped to its size).
fn gds_read(off: u64) -> u32 {
    let o = (off & (rdna::translate::GDS_BYTES as u64 - 1)) & !3;
    unsafe { (super::exec::gds_ptr().add(o as usize) as *const u32).read_volatile() }
}

fn gds_write(off: u64, v: u32) {
    let o = (off & (rdna::translate::GDS_BYTES as u64 - 1)) & !3;
    unsafe { (super::exec::gds_ptr().add(o as usize) as *mut u32).write_volatile(v) }
}

/// The end-of-pipe event id of the queue a command processor named `name`
/// runs (or works for): 0 for graphics ("gpu-gfx"), the queue id for a
/// compute queue ("gpu-acb0x48": 0x48), as titles add them with
/// `sceAgcDriverAddEqEvent`.
pub(super) fn eop_source(name: &str) -> u32 {
    name.strip_prefix("gpu-acb0x")
        .map(|r| r.split(|c: char| !c.is_ascii_hexdigit()).next().unwrap_or(""))
        .and_then(|h| u32::from_str_radix(h, 16).ok())
        .unwrap_or(0)
}

#[cfg(test)]
mod eop_tests {
    #[test]
    fn eop_source_by_queue() {
        assert_eq!(super::eop_source("gpu-gfx"), 0);
        assert_eq!(super::eop_source("gpu-acb0x48"), 0x48);
        assert_eq!(super::eop_source("gpu-acb0x40-par2"), 0x40);
        assert_eq!(super::eop_source("gpu-gfx-par0"), 0);
    }
}

/// `DS_FLOAT_MODE_CENSUS=1`: each distinct float mode a program stage runs with
/// (PGM_RSRC1's FLOAT_MODE, DX10_CLAMP and IEEE_MODE), logged once.
fn float_mode_census(cp: &Cp, stage: &'static str, rsrc1: u32) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("DS_FLOAT_MODE_CENSUS").ok().as_deref() == Some("1")) {
        return;
    }
    let r = cp.reg(Space::Sh, rsrc1);
    if r == 0 {
        // (A stage the draw does not use.)
        return;
    }
    let key = (stage, (r >> 12) & 0xFF, (r >> 21) & 1, (r >> 23) & 1);
    static SEEN: parking_lot::Mutex<Option<std::collections::HashSet<(&'static str, u32, u32, u32)>>> = parking_lot::Mutex::new(None);
    if SEEN.lock().get_or_insert_with(Default::default).insert(key) {
        crate::info!("float mode census: {stage} FLOAT_MODE {:#04x} DX10_CLAMP {} IEEE_MODE {} (RSRC1 {r:#010x})", key.1, key.2, key.3);
    }
}

/// A REWIND already marked valid passes in a stretch past a run or a wait (`Cp::held_refuses`;
/// `DS_HELD_REWIND=0`: it stops the stretch, as before 2026-12-20).
fn held_rewind() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HELD_REWIND").ok().as_deref() != Some("0"))
}

/// A chained indirect buffer is followed in a stretch past a label wait (`Cp::held_refuses`;
/// `DS_HELD_CHAIN=0`: it stops the stretch, as before 2026-12-20).
fn held_chain() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_HELD_CHAIN").ok().as_deref() != Some("0"))
}

/// The buffers a scan for missing pipelines goes on through, in the command processor's order: a
/// called or chained buffer, then the callers' rest, then the submission's next buffers, then those
/// of the submissions queued behind it. (Scans
/// ended with the buffer they began in: 38 of 40 logged in a Wolverine first start, whose longest
/// frame, 32 s, made 41 graphics pipelines one after another, none asked for ahead, 2026-12-23.)
struct ScanPath<'a> {
    callers: Vec<Option<(u64, u64)>>,
    bufs: std::vec::IntoIter<(u64, u32)>,
    /// Buffers gone into so far, at most SCAN_BUFFERS_MAX: a jump back would go round for ever.
    entered: u32,
    /// Whether GPU work still writes a range: its packets aren't known yet.
    written: &'a dyn Fn(u64, u64) -> bool,
    /// Why there is nothing to go on with, once there is not.
    stop: usize,
}

pub(crate) const SCAN_BUFFERS_MAX: u32 = 1024;

impl<'a> ScanPath<'a> {
    fn new(callers: &[Option<(u64, u64)>], bufs: Vec<(u64, u32)>, written: &'a dyn Fn(u64, u64) -> bool) -> Self {
        ScanPath { callers: callers.to_vec(), bufs: bufs.into_iter(), entered: 0, written, stop: super::ahead::END_BUFFER }
    }

    /// The buffer at `address`, if it can be read now; `back`: where its caller goes on (None: chained).
    fn enter(&mut self, address: u64, words: u32, back: Option<(u64, u64)>) -> Option<(u64, u64)> {
        let bytes = 4 * words as u64;
        if self.entered >= SCAN_BUFFERS_MAX || address & 3 != 0 || (bytes > 0 && !guest_readable(address, bytes)) {
            self.stop = super::ahead::END_JUMP;
            return None;
        }
        if bytes > 0 && (self.written)(address, bytes) {
            self.stop = super::ahead::END_WRITTEN;
            return None;
        }
        self.entered += 1;
        if back.is_some() {
            self.callers.push(back);
        }
        Some((address, address + bytes))
    }

    /// Where reading goes on after a buffer's end.
    fn leave(&mut self) -> Option<(u64, u64)> {
        match self.callers.pop() {
            // (None: the caller's packets are streamed; nothing after them is known yet.)
            Some(back) => back,
            None => {
                let (address, words) = self.bufs.next()?;
                self.enter(address, words, None)
            }
        }
    }
}

#[cfg(test)]
mod scan_path_tests {
    use super::*;
    use crate::mem::{self, MEM, PAGE, VmaKind};

    fn packet(opcode: u32, words: &[u32]) -> Vec<u32> {
        let mut v = vec![3 << 30 | (words.len() as u32 - 1) << 16 | opcode << 8];
        v.extend_from_slice(words);
        v
    }

    fn dispatch() -> Vec<u32> {
        packet(op::DISPATCH_DIRECT, &[100, 100, 1, 0x8001])
    }

    fn jump(to: u64, words: u32, chain: bool) -> Vec<u32> {
        packet(op::INDIRECT_BUFFER, &[to as u32, (to >> 32) as u32, words | (chain as u32) << 20])
    }

    /// A scan for missing pipelines reads what the command processor reads next: a called and a
    /// chained buffer, the callers' rest, the submission's next buffers; a jump back ends it, and
    /// so does a buffer that isn't mapped or that GPU work still writes.
    /// (In a child process: it maps guest memory.)
    #[test]
    fn a_scan_goes_on_where_the_command_processor_does() {
        const CHILD: &str = "PRISM5_SCAN_PATH_TEST";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "gpu::cp::scan_path_tests::a_scan_goes_on_where_the_command_processor_does", "--nocapture"])
                // (Batching asks for the card's abilities, and there is no card here.)
                .env(CHILD, "1")
                .env("DS_BATCH_CS", "0")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && text.contains("1 passed"), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        mem::reserve_guest_range().unwrap();
        let base = {
            let mut m = MEM.lock();
            let va = m.find_free(mem::MMAP_BASE, PAGE, PAGE, mem::TITLE_END).unwrap();
            m.map(va, PAGE, VmaKind::Flexible, mem::PROT_CPU_READ | 2, 0, 0, "scan test").unwrap();
            va
        };
        let at = |k: u64| base + 0x100 * k;
        // Writes a buffer; returns its size in dwords and its dispatches' addresses.
        let put = |k: u64, packets: &[Vec<u32>]| {
            let (mut a, mut found) = (at(k), Vec::new());
            for p in packets {
                if p[0] == dispatch()[0] {
                    found.push(a);
                }
                for &w in p {
                    unsafe { (::platform::guestspace::host(a as u64) as *mut u32).write(w) };
                    a += 4;
                }
            }
            (((a - at(k)) / 4) as u32, found)
        };
        let (c, cd) = put(2, &[dispatch()]);
        let (b, bd) = put(1, &[dispatch(), jump(at(2), c, true), dispatch()]);
        let (a, ad) = put(0, &[dispatch(), jump(at(1), b, false), dispatch()]);
        let (d, dd) = put(3, &[packet(op::PFP_SYNC_ME, &[0]), packet(op::DMA_DATA, &[0, 0, 0, 0, 0, 0]), dispatch()]);
        let (round, rd) = put(4, &[dispatch(), jump(at(4), 0, true)]);

        let mut cp = Cp::new("test-scan", true);
        let written = std::cell::Cell::new(0);
        let scan = |cp: &Cp, from: u64, end: u64, whole: bool| {
            let f = Fetched { base: from, words: Vec::new(), live: false };
            let unstored = |a: u64, _: u64| a == written.get();
            let (cmds, why, _) = cp.scan_commands(&f, from, end, if whole { Some(&unstored) } else { None }, false);
            (cmds.iter().map(|c| c.at).collect::<Vec<_>>(), why)
        };
        let end = |k: u64, words: u32| at(k) + 4 * words as u64;
        // From the first dispatch of a submission's first buffer: the call, the chain in it (what
        // follows a chain is not read), back after the call, the next buffer.
        cp.sub_bufs = vec![(at(0), a), (at(3), d)];
        let after = ad[0] + 4 * dispatch().len() as u64;
        assert_eq!(scan(&cp, after, end(0, a), true), (vec![bd[0], cd[0], ad[1], dd[0]], super::super::ahead::END_BUFFER));
        // One that GPU work still writes isn't read, called or next.
        written.set(at(1));
        assert_eq!(scan(&cp, after, end(0, a), true), (vec![], super::super::ahead::END_WRITTEN));
        written.set(at(3));
        assert_eq!(scan(&cp, after, end(0, a), true), (vec![bd[0], cd[0], ad[1]], super::super::ahead::END_WRITTEN));
        written.set(0);
        // At a label wait the scan keeps to its buffer.
        assert!(scan(&cp, after, end(0, a), false).0.is_empty());
        // From inside the chained buffer: the caller's rest, then the next buffer.
        cp.callers = vec![Some((ad[1], end(0, a)))];
        assert_eq!(scan(&cp, end(2, c), end(2, c), true).0, vec![ad[1], dd[0]]);
        // A caller whose packets are streamed: nothing after it is known.
        cp.callers = vec![None];
        assert_eq!(scan(&cp, at(2), end(2, c), true).0, vec![cd[0]]);
        cp.callers.clear();
        // The last buffer of the submission; then the submissions queued behind it, at a first use.
        cp.cur_buf = 1;
        assert_eq!(scan(&cp, at(3), end(3, d), true).0, vec![dd[0]]);
        let queued = vec![(at(1), b), (at(3), d)];
        cp.queued_bufs = Some(Box::new(move || queued.clone()));
        assert_eq!(scan(&cp, at(3), end(3, d), true).0, vec![dd[0], bd[0], cd[0], dd[0]]);
        assert_eq!(scan(&cp, end(3, d), end(3, d), true).0, vec![bd[0], cd[0], dd[0]]);
        assert!(scan(&cp, end(3, d), end(3, d), false).0.is_empty());
        cp.queued_bufs = None;
        // A buffer that jumps to itself ends at a limit; one that isn't mapped isn't read.
        unsafe { (::platform::guestspace::host(((end(4, round) - 4)) as u64) as *mut u32).write(round | 1 << 20) };
        let (found, why) = scan(&cp, at(4), end(4, round), true);
        assert!(found.len() <= 1025 && found.iter().all(|&x| x == rd[0]) && why != super::super::ahead::END_BUFFER);
        put(5, &[jump(base + (1 << 30), 64, false)]);
        assert_eq!(scan(&cp, at(5), at(5) + 16, true), (vec![], super::super::ahead::END_JUMP));

        // A multi-draw packet of three records is one command with the first's base vertex, start
        // instance and number; the draw after it finds the last's. One of no records is none.
        let records = at(8);
        for i in 0..3u32 {
            for (k, v) in [30, 1, 0, 100 + i, 200 + i].into_iter().enumerate() {
                unsafe { (::platform::guestspace::host(((records + 20 * i as u64 + 4 * k as u64)) as u64) as *mut u32).write(v) };
            }
        }
        let multi = |count| packet(op::DRAW_INDEX_INDIRECT_MULTI, &[0, 0x8C, 0x8D, 1 << 31 | 0x8E, count, 0, 0, 20, 0]);
        let set_base = packet(op::SET_BASE, &[1, records as u32, (records >> 32) as u32]);
        let (one, two, none) = (multi(3), packet(op::DRAW_INDEX_AUTO, &[3, 2]), multi(0));
        let first = at(6) + 4 * (set_base.len() + none.len()) as u64;
        let (g, _) = put(6, &[set_base, none, one.clone(), two]);
        let gfx = Cp::new("test-scan-gfx", false);
        let f = Fetched { base: at(6), words: Vec::new(), live: false };
        let (cmds, _, _) = gfx.scan_commands(&f, at(6), end(6, g), Some(&|_, _| false), true);
        let seen: Vec<_> = cmds
            .iter()
            .map(|c| {
                let r = c.stages[0].as_ref().unwrap().regs();
                (c.at, c.gfx.is_some(), [0x8C, 0x8D, 0x8E].map(|i| super::super::shaders::RegRead::sh(r, i)))
            })
            .collect();
        assert_eq!(seen, [(first, true, [100, 200, 0]), (first + 4 * one.len() as u64, true, [102, 202, 2])]);

        // The primitive type loaded as a pair from memory counts as one set in the buffer does.
        let pairs = at(9);
        for (k, v) in [0x243, 7, REG_PRIMITIVE_TYPE, 1].into_iter().enumerate() {
            unsafe { (::platform::guestspace::host(((pairs + 4 * k as u64)) as u64) as *mut u32).write(v) };
        }
        let draw = || packet(op::DRAW_INDEX_AUTO, &[3, 2]);
        let load = packet(op::LOAD_UCONFIG_REG, &[pairs as u32, (pairs >> 32) as u32, 2]);
        let (g, _) = put(7, &[packet(op::SET_UCONFIG_REG, &[REG_PRIMITIVE_TYPE, 4]), draw(), load, draw()]);
        let f = Fetched { base: at(7), words: Vec::new(), live: false };
        let (cmds, _, _) = gfx.scan_commands(&f, at(7), end(7, g), Some(&|_, _| false), true);
        assert_eq!(cmds.iter().map(|c| c.gfx.as_ref().unwrap().points()).collect::<Vec<_>>(), [false, true]);

        // CLEAR_STATE (at the head of most submissions of some titles) sets known values: the draw
        // after it is found, with the context's defaults.
        // (A register a vertex stage's snapshot keeps.)
        let at_reg = super::super::shaders::reg_lists(super::super::shaders::StageKind::Vertex).1[0];
        let reg = (at_reg - 0x28000) / 4;
        let default = context_defaults().iter().filter(|r| r.0 == reg).last().map_or(0, |r| r.1);
        let (g, _) = put(7, &[packet(op::SET_CONTEXT_REG, &[reg, 0x55]), draw(), packet(op::CLEAR_STATE, &[0]), draw()]);
        let (cmds, _, _) = gfx.scan_commands(&f, at(7), end(7, g), Some(&|_, _| false), true);
        let seen: Vec<_> = cmds.iter().map(|c| super::super::shaders::RegRead::ctx(c.stages[0].as_ref().unwrap().regs(), at_reg)).collect();
        assert_eq!(seen, [0x55, default]);
    }
}

#[cfg(test)]
mod ir_check_tests {
    use super::*;

    fn checked() -> Cp {
        let mut cp = Cp::new("test-ir", false);
        cp.ir_check = Some(Box::new(crate::gpu::ircheck::IrCheck::new(CTX_DWORDS, SH_DWORDS, UC_DWORDS, context_defaults())));
        cp
    }

    fn packet(cp: &mut Cp, opcode: u32, words: &[u32]) {
        let h = 3 << 30 | (words.len() as u32 - 1) << 16 | opcode << 8;
        let p = |i: u64| words.get(i as usize).copied().unwrap_or(0);
        cp.packet(&ir::decode(0x1000, h, words.len() as u64, &p), &p);
    }

    fn some_state(cp: &mut Cp) {
        packet(cp, op::SET_CONTEXT_REG, &[0x10, 1, 2, 3]);
        packet(cp, op::NOP, &[DS_MAGIC, pop::CONTEXT_STATE, 3]);
        packet(cp, op::SET_CONTEXT_REG, &[0x10, 9]);
        packet(cp, op::SET_SH_REG, &[0x8C, 4, 5]);
        packet(cp, op::INDEX_TYPE, &[1]);
        packet(cp, op::INDEX_BASE, &[0x4000, 1]);
        packet(cp, op::NUM_INSTANCES, &[0]);
        packet(cp, op::SET_BASE, &[2, 0x100, 0]);
    }

    #[test]
    fn the_ir_follows_the_command_processor() {
        let mut cp = checked();
        some_state(&mut cp);
        packet(&mut cp, op::DRAW_INDEX_OFFSET_2, &[30, 3, 6, 0]);
        packet(&mut cp, op::DISPATCH_DIRECT, &[1, 2, 3, 0x8001]);
        packet(&mut cp, op::NOP, &[DS_MAGIC, pop::CONTEXT_STATE, 2]);
        packet(&mut cp, op::DRAW_INDEX_AUTO, &[3, 2]);
        let state = cp.chunk_state();
        cp.set_chunk_state(&state);
        packet(&mut cp, op::DRAW_INDEX_2, &[6, 0x5000, 1, 6, 0]);
        assert_eq!(cp.regs.ctx[0x10..0x13], [1, 2, 3]);
    }

    #[test]
    fn lists_end_at_packets_the_walk_goes_on_from() {
        let mut cp = checked();
        let open = |cp: &Cp| cp.ir_check.as_ref().unwrap().open();
        packet(&mut cp, op::DISPATCH_DIRECT, &[1, 2, 3, 0x8001]);
        packet(&mut cp, op::DRAW_INDEX_AUTO, &[3, 2]);
        assert_eq!(open(&cp), 2);
        packet(&mut cp, op::REWIND, &[1 << 31]);
        assert_eq!(open(&cp), 3, "a REWIND met valid stops nothing");
        packet(&mut cp, op::COND_EXEC, &[0, 0, 0, 4]);
        assert_eq!(open(&cp), 0);
        packet(&mut cp, op::DRAW_INDEX_AUTO, &[3, 2]);
        assert_eq!(open(&cp), 1);
    }

    /// An indirect dispatch or draw whose arguments lie in the guest's range where nothing is mapped
    /// (a title unmapped them before this queue came to it) is skipped; read, they end the program.
    /// (In a child process: it reserves guest memory.)
    #[test]
    fn indirect_work_without_mapped_arguments_is_skipped() {
        use crate::mem::{self, VmaKind, MEM, PAGE};
        const CHILD: &str = "PRISM5_UNMAPPED_ARGS_TEST";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "gpu::cp::ir_check_tests::indirect_work_without_mapped_arguments_is_skipped", "--nocapture"])
                .env(CHILD, "1")
                .env("DS_BATCH_CS", "0")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && text.contains("1 passed"), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        mem::reserve_guest_range().unwrap();
        let (mapped, hole) = {
            let mut m = MEM.lock();
            let va = m.find_free(mem::MMAP_BASE, 2 * PAGE, PAGE, mem::TITLE_END).unwrap();
            m.map(va, PAGE, VmaKind::Flexible, mem::PROT_CPU_READ | 2, 0, 0, "arguments test").unwrap();
            (va, va + PAGE)
        };
        assert!(guest_readable(mapped, 12) && valid(hole, 12) && !guest_readable(hole, 12));
        (0..5).for_each(|k| unsafe { (::platform::guestspace::host(((mapped + 4 * k)) as u64) as *mut u32).write(1) });
        let mut cp = Cp::new("test-args", true);
        for a in [mapped, hole, mapped] {
            packet(&mut cp, op::DISPATCH_INDIRECT, &[a as u32, (a >> 32) as u32, 1]);
        }
        let mut gfx = Cp::new("test-args-gfx", false);
        packet(&mut gfx, op::INDEX_TYPE, &[1]);
        packet(&mut gfx, op::SET_BASE, &[1, hole as u32, (hole >> 32) as u32]);
        packet(&mut gfx, op::DRAW_INDIRECT, &[0, 0, 0, 2]);
        packet(&mut gfx, op::DRAW_INDEX_INDIRECT, &[0, 0, 0, 0]);
        packet(&mut gfx, op::DRAW_INDEX_INDIRECT_MULTI, &[0, 0, 0, 0, 2, 0, 0, 20, 0]);
    }

    /// A record's base vertex and first instance are left out of the draw where no register takes
    /// them, each by itself, in plain and indexed draws, single and multi. (In a child process: it
    /// reserves guest memory.)
    #[test]
    fn a_records_untaken_first_vertex_is_left_out() {
        use crate::mem::{self, VmaKind, MEM, PAGE};
        use guest_gpu::shader_metadata::{register_shader, DrawSlots};
        const CHILD: &str = "PRISM5_RECORD_FIRSTS_TEST";
        if let Ok(on) = std::env::var(CHILD) {
            let (on, word) = (on != "0", on == "2");
            mem::reserve_guest_range().unwrap();
            let at = {
                let mut m = MEM.lock();
                let va = m.find_free(mem::MMAP_BASE, PAGE, PAGE, mem::TITLE_END).unwrap();
                m.map(va, PAGE, VmaKind::Flexible, mem::PROT_CPU_READ | 2, 0, 0, "arguments test").unwrap();
                va
            };
            // A dispatch's record drawn as well: [points, 1, 1, 0]; then one with every word set.
            let words = [1138u32, 1, 1, 0, 0, 6, 2, 30, 40, 50];
            words.iter().enumerate().for_each(|(k, &w)| unsafe { (::platform::guestspace::host(at + 4 * k as u64) as *mut u32).write(w) });
            let slots = |base_vertex, start_instance, known| DrawSlots { base_vertex, start_instance, known };
            // The base vertex and the first instance of: the dispatch's record; the plain draw's
            // (30, 40, 50 are its first vertex, its first instance and nothing); the indexed one's
            // (first index, base vertex, first instance). A first instance with a slot is in its register.
            let programs = [
                (0x1000_0000u64, slots(None, None, true), [(0, 0), (0, 0), (0, 0)]),
                (0x1001_0000, slots(Some(3), None, true), [(1, 0), (30, 0), (40, 0)]),
                (0x1002_0000, slots(None, Some(4), true), [(0, 0), (0, 0), (0, 0)]),
                (0x1003_0000, slots(Some(3), Some(4), true), [(1, 0), (30, 0), (40, 0)]),
                (0x1004_0000, slots(None, None, false), [(1, 0), (30, 40), (40, 50)]),
            ];
            let before = [(1, 0), (30, 40), (40, 50)];
            for (program, slots, after) in programs {
                register_shader(program, 2, 256, || slots);
                let mut want: Vec<(i32, u32)> = if on { after.to_vec() } else { before.iter().map(|&(b, f)| (b, if slots.start_instance.is_some() { 0 } else { f })).collect() };
                if word && slots.base_vertex.is_some() {
                    want.iter_mut().for_each(|w| w.0 = 0);
                }
                for multi in [false, true] {
                    let mut cp = checked();
                    packet(&mut cp, op::SET_SH_REG, &[super::super::shaders::ES_PGM_LO, (program >> 8) as u32, 0]);
                    packet(&mut cp, op::INDEX_TYPE, &[1]);
                    packet(&mut cp, op::SET_BASE, &[1, at as u32, (at >> 32) as u32]);
                    DRAWN.with(|d| d.borrow_mut().clear());
                    for (plain, offset) in [(true, 0), (true, 20), (false, 20)] {
                        match (multi, plain) {
                            (false, true) => packet(&mut cp, op::DRAW_INDIRECT, &[offset, 0, 0, 2]),
                            (false, false) => packet(&mut cp, op::DRAW_INDEX_INDIRECT, &[offset, 0, 0, 0]),
                            (true, true) => packet(&mut cp, op::DRAW_INDIRECT_MULTI, &[offset, 0, 0, 0, 1, 0, 0, 16, 2]),
                            (true, false) => packet(&mut cp, op::DRAW_INDEX_INDIRECT_MULTI, &[offset, 0, 0, 0, 1, 0, 0, 20, 0]),
                        }
                    }
                    let got: Vec<(i32, u32)> = DRAWN.with(|d| d.borrow().iter().map(|a| (a.base_vertex.unwrap(), a.first_instance)).collect());
                    assert_eq!(got, want, "{slots:?}, multi {multi}, record_firsts {on}");
                    if slots.base_vertex.is_some() {
                        assert_eq!(cp.reg(Space::Sh, 0x8C + 3), if word { 40 } else { 0 }, "the base vertex in its register");
                    }
                    if slots.start_instance.is_some() {
                        assert_eq!(cp.reg(Space::Sh, 0x8C + 4), 50, "the first instance in its register");
                    }
                }
            }
            return;
        }
        for on in ["1", "0", "2"] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "gpu::cp::ir_check_tests::a_records_untaken_first_vertex_is_left_out", "--nocapture"])
                .env(CHILD, on)
                .env("DS_RECORD_FIRSTS", if on == "0" { "0" } else { "1" })
                .env("DS_BASE_WORD", if on == "2" { "2" } else { "0" })
                .env("DS_GPU", "0")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && text.contains("1 passed"), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
        }
    }

    /// Each draw of a multi-draw has its own record's base vertex in the declared register, 0 after
    /// another's too, and starts at vertex 0. (In a child process: it reserves guest memory.)
    #[test]
    fn a_multi_draws_base_words_go_into_the_declared_register() {
        use crate::mem::{self, VmaKind, MEM, PAGE};
        use guest_gpu::shader_metadata::{register_shader, DrawSlots};
        const CHILD: &str = "PRISM5_BASE_WORDS_TEST";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "gpu::cp::ir_check_tests::a_multi_draws_base_words_go_into_the_declared_register", "--nocapture"])
                .env(CHILD, "1")
                .env("DS_BASE_WORD", "2")
                .env("DS_GPU", "0")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && text.contains("1 passed"), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        mem::reserve_guest_range().unwrap();
        let at = {
            let mut m = MEM.lock();
            let va = m.find_free(mem::MMAP_BASE, PAGE, PAGE, mem::TITLE_END).unwrap();
            m.map(va, PAGE, VmaKind::Flexible, mem::PROT_CPU_READ | 2, 0, 0, "arguments test").unwrap();
            va
        };
        let words = [0x0200_004E, 0, 7u32];
        words.iter().flat_map(|&w| [258u32, 1, 444, w, 0]).enumerate().for_each(|(k, w)| unsafe { (::platform::guestspace::host(at + 4 * k as u64) as *mut u32).write(w) });
        register_shader(0x1000_0000, 2, 256, || DrawSlots { base_vertex: Some(3), start_instance: Some(4), known: true });
        for n in 1..=3 {
            let mut cp = checked();
            packet(&mut cp, op::SET_SH_REG, &[super::super::shaders::ES_PGM_LO, 0x1000_0000 >> 8, 0]);
            packet(&mut cp, op::INDEX_TYPE, &[1]);
            packet(&mut cp, op::SET_BASE, &[1, at as u32, (at >> 32) as u32]);
            DRAWN.with(|d| d.borrow_mut().clear());
            packet(&mut cp, op::DRAW_INDEX_INDIRECT_MULTI, &[0, 0, 0, 0, n, 0, 0, 20, 0]);
            assert_eq!(cp.reg(Space::Sh, 0x8C + 3), words[n as usize - 1], "after {n} draws");
            assert!(DRAWN.with(|d| d.borrow().len() == n as usize && d.borrow().iter().all(|a| a.base_vertex == Some(0))));
        }
    }

    /// A register the packet names takes its word whatever the program declares.
    #[test]
    fn a_named_register_takes_the_first_vertex() {
        use guest_gpu::shader_metadata::DrawSlots;
        let named = |base_vertex, start_instance| ir::Locations { base_vertex, start_instance };
        let none = DrawSlots { base_vertex: None, start_instance: None, known: true };
        assert_eq!(firsts_taken(named(0, 0), none), [false, false]);
        assert_eq!(firsts_taken(named(0x8C, 0), none), [true, false]);
        assert_eq!(firsts_taken(named(0, 0x8D), none), [false, true]);
        assert_eq!(firsts_taken(named(0, 0), DrawSlots::default()), [true, true]);
    }

    /// A run's chunks that begin and end inside a multi-draw packet execute each of its draws once,
    /// with the draw's own registers. (In a child process: it reserves guest memory.)
    #[test]
    fn a_multi_draw_is_executed_in_parts() {
        use crate::mem::{self, VmaKind, MEM, PAGE};
        const CHILD: &str = "PRISM5_MULTI_PARTS_TEST";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "gpu::cp::ir_check_tests::a_multi_draw_is_executed_in_parts", "--nocapture"])
                .env(CHILD, "1")
                .env("DS_GPU", "0")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && text.contains("1 passed"), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        mem::reserve_guest_range().unwrap();
        let at = {
            let mut m = MEM.lock();
            let va = m.find_free(mem::MMAP_BASE, PAGE, PAGE, mem::TITLE_END).unwrap();
            m.map(va, PAGE, VmaKind::Flexible, mem::PROT_CPU_READ | 2, 0, 0, "multi-draw test").unwrap();
            va
        };
        let mut end = at;
        let mut put = |words: &[u32]| {
            let from = end;
            words.iter().for_each(|&w| {
                unsafe { (::platform::guestspace::host(end as u64) as *mut u32).write(w) };
                end += 4;
            });
            from
        };
        // Ten records: indices, instances, first index, base vertex, start instance.
        let records = put(&(0..10u32).flat_map(|i| [3, 1, 0, 100 + i, 200 + i]).collect::<Vec<_>>());
        let head = |op: u32, n: usize| 3 << 30 | (n as u32 - 1) << 16 | op << 8;
        let mut packet = |op: u32, words: &[u32]| {
            let from = put(&[head(op, words.len())]);
            put(words);
            from
        };
        let first = packet(op::INDEX_TYPE, &[1]);
        packet(op::SET_BASE, &[1, records as u32, (records >> 32) as u32]);
        packet(op::INDEX_BUFFER_SIZE, &[1 << 20]);
        let multi = packet(op::DRAW_INDEX_INDIRECT_MULTI, &[0, 0x8C, 0x8D, 1 << 31 | 0x8E, 10, 0, 0, 20, 0]);
        let after = packet(op::INDEX_TYPE, &[0]);
        let last = packet(op::NUM_INSTANCES, &[1]);
        let mut cp = Cp::new("test-parts", false);
        let mut part = |cp: &mut Cp, from: (u64, u32), to: (u64, u32)| {
            let before = MDI_DRAWS.load(Ordering::Relaxed);
            assert_eq!(cp.run_chunk(from, to), None);
            (MDI_DRAWS.load(Ordering::Relaxed) - before, [0x8C, 0x8D, 0x8E].map(|r| cp.reg(Space::Sh, r)))
        };
        assert_eq!(part(&mut cp, (first, 0), (multi, 4)), (4, [103, 203, 3]));
        assert_eq!(part(&mut cp, (multi, 4), (multi, 7)), (3, [106, 206, 6]));
        assert_eq!(part(&mut cp, (multi, 7), (last, 0)), (3, [109, 209, 9]));
        assert_eq!(part(&mut cp, (multi, 0), (after, 0)), (10, [109, 209, 9]));
        // A part past what the packet draws draws nothing.
        assert_eq!(part(&mut cp, (multi, 10), (after, 0)).0, 0);
    }

    #[test]
    fn a_dear_packet_is_shared_at_its_draws() {
        // One packet of 100 draws among cheap commands, four equal parts (this processor's first).
        let draws = [1, 1, 100, 1, 1];
        assert_eq!(share_places(&[1.0, 1.0, 96.0, 1.0, 1.0], &draws, 1.0, 3, 8), [(2, 24), (2, 50), (2, 76)]);
        // A packet alone; more parts than its draws allow: none under eight.
        assert_eq!(share_places(&[1.0], &[32], 1.0, 3, 8), [(0, 8), (0, 16), (0, 24)]);
        assert_eq!(share_places(&[1.0], &[20], 1.0, 7, 8), [(0, 8)]);
        // Small packets are not cut, and no two chunks begin at one place.
        assert_eq!(share_places(&[1.0, 1.0, 1.0], &[4, 4, 4], 1.0, 5, 8), [(1, 0), (2, 0)]);
        // This processor's part ran to the worker's; stopped inside it; entered at a later draw.
        assert_eq!(after_cut((64, 24), 0, 0), (64, 24));
        assert_eq!(after_cut((64, 24), 0, 9), (64, 9));
        assert_eq!(after_cut((64, 24), 9, 9), (64, 24));
        assert_eq!(after_cut((64, 24), 9, 15), (64, 15));
        // Not measured: at the mean cost of a measured draw.
        assert_eq!(share_weights(&[f32::NAN, 20.0], &[4, 10]), [8.0, 20.0]);
        assert_eq!(share_weights(&[f32::NAN, f32::NAN], &[4, 10]), [4.0, 10.0]);
    }

    /// The planner's and the walk's state (`Cp::apply_state`) and the scan ahead's are the command
    /// processor's after every packet of a random stream that only builds state.
    #[test]
    fn a_walked_state_follows_the_command_processor() {
        let mut cp = Cp::new("test-walk", false);
        let (mut st, mut contexts) = (cp.chunk_state(), cp.ctx_stack.clone());
        // (The planner's walks: register ranges in one copy, the rest as `st`.)
        let (mut copied, mut copied_contexts) = (cp.chunk_state(), cp.ctx_stack.clone());
        let mut scan = ScanState { sh: cp.regs.sh.clone(), ctx: cp.regs.ctx.clone(), prim: 0, control: cp.control_state() };
        let mut scan_contexts = cp.ctx_stack.clone();
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut next = |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) as u32 % n
        };
        for k in 0..4000 {
            let mut range = |dwords: usize| {
                let first = if next(8) == 0 { dwords as u32 - 1 } else { next(dwords as u32) };
                let mut w = vec![first];
                (0..1 + next(6)).for_each(|_| w.push(next(u32::MAX)));
                w
            };
            let (opcode, words) = match k % 13 {
                0 | 1 => (op::SET_CONTEXT_REG, range(CTX_DWORDS)),
                2 | 3 => (op::SET_SH_REG, range(SH_DWORDS)),
                4 if k % 2 == 0 => (op::SET_UCONFIG_REG, vec![REG_PRIMITIVE_TYPE - 1, next(9), next(9)]),
                4 => (op::SET_UCONFIG_REG, range(UC_DWORDS.min(0x1_0000))),
                5 => (op::INDEX_TYPE, vec![next(4)]),
                6 => (op::INDEX_BASE, vec![next(u32::MAX) & !1, next(0x100)]),
                7 => (op::INDEX_BUFFER_SIZE, vec![next(u32::MAX)]),
                8 => (op::NUM_INSTANCES, vec![next(5)]),
                9 => (op::SET_BASE, vec![1 + next(2), next(u32::MAX) & !7, next(0x100)]),
                10 if next(6) == 0 => (op::CLEAR_STATE, vec![0]),
                11 if next(6) == 0 => (op::NOP, vec![DS_MAGIC, pop::ACB_RESET, 0]),
                _ => (op::NOP, vec![DS_MAGIC, pop::CONTEXT_STATE, next(6)]),
            };
            packet(&mut cp, opcode, &words);
            let p = |i: u64| words.get(i as usize).copied().unwrap_or(0);
            let h = 3 << 30 | (words.len() as u32 - 1) << 16 | opcode << 8;
            let node = ir::decode(0x1000, h, words.len() as u64, &p);
            Cp::apply_state(&mut st, &mut contexts, &node, &p);
            let f = Fetched { base: 0x1000, words: std::iter::once(h).chain(words.iter().copied()).collect::<Vec<_>>().into(), live: false };
            if !copied.set_in_one_copy(opcode, words.len() as u64, &f, 0x1000) {
                Cp::apply_state(&mut copied, &mut copied_contexts, &node, &p);
            }
            assert!(chunk_states_equal(&copied, &st, &[]), "copied, packet {k}: opcode {opcode:#x} {words:x?}");
            if let Op::State(state) = node.op {
                guest_gpu::state::apply(&mut scan, &mut scan_contexts, context_defaults(), &state, &p);
            }
            assert!(scan.sh == cp.regs.sh && scan.ctx == cp.regs.ctx && scan.control == cp.control_state(), "scan, packet {k}: opcode {opcode:#x} {words:x?}");
            assert_eq!(scan.prim, cp.reg(Space::Uc, REG_PRIMITIVE_TYPE), "scan, packet {k}");
            assert!(chunk_states_equal(&cp.chunk_state(), &st, &[]), "packet {k}: opcode {opcode:#x} {words:x?}");
            assert_eq!(cp.ctx_stack.len(), contexts.len(), "packet {k}");
        }
    }

    #[test]
    #[should_panic(expected = "Shader register 0x8d")]
    fn a_register_the_ir_did_not_see_is_found() {
        let mut cp = checked();
        some_state(&mut cp);
        cp.regs.sh[0x8D] = 77;
        packet(&mut cp, op::DRAW_INDEX_AUTO, &[3, 2]);
    }

    #[test]
    #[should_panic(expected = "IR check")]
    fn a_draw_with_other_arguments_is_found() {
        let mut cp = checked();
        some_state(&mut cp);
        let words = [6, 0x5000, 1, 6, 0];
        let read = |i: u64| words[i as usize];
        cp.ir_check.as_mut().unwrap().begin(ir::decode(0x1000, 3 << 30 | 4 << 16 | op::DRAW_INDEX_2 << 8, 5, &read), &read);
        cp.draw(crate::gpu::exec::DrawArgs { count: 5, instances: 1, index: Some((0x1_0000_5000, 4)), base_vertex: None, first_instance: 0, base_inst: None, gpu: None });
    }
}
/// Tessellated draws drawn (`Cp::draw_tess`) and refused.
pub static TESS_DRAWS: AtomicU64 = AtomicU64::new(0);
pub static TESS_REFUSED: AtomicU64 = AtomicU64::new(0);
/// Of the draws: with several instances; without the hull stage's discarded patches left out.
pub static TESS_INSTANCED: AtomicU64 = AtomicU64::new(0);
pub static TESS_UNCULLED: AtomicU64 = AtomicU64::new(0);
/// Tessellated draws with a pass whose parameters are appended to its data (`Tess::appended`).
pub static TESS_APPENDED: AtomicU64 = AtomicU64::new(0);
/// Tessellated draws whose workgroups hold fewer patches than the title's threadgroups, so the
/// hull program's outputs stay within their off-chip slot (`tess_fit`).
pub static TESS_FEWER: AtomicU64 = AtomicU64::new(0);
/// Tessellated draws' passes whose domain pass was not drawn: their hull pass was refused.
pub static TESS_HULL_REFUSED: AtomicU64 = AtomicU64::new(0);
/// Tessellated draws whose hull program's slot addresses are not followed (the title's count).
pub static TESS_LAYOUT_UNKNOWN: AtomicU64 = AtomicU64::new(0);

/// Patches the hull stage discards are left out (`DS_TESS_CULL=0`: drawn all the same).
fn tess_cull() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_TESS_CULL").ok().as_deref() != Some("0"))
}

/// The most cells a side of a quad patch is split into, whatever its factors ask for
/// (`DS_TESS_LEVEL`, 1 to 63): every patch is drawn with the vertices of the full grid, 486 at 9.
fn tess_level() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_TESS_LEVEL").ok().and_then(|v| v.parse().ok()).unwrap_or(9).clamp(1, 63))
}

/// log2 of the hull stage's off-chip slot (`DS_TESS_SLOT_LOG2`, default 15: 32 KiB, where
/// hull programs write their patch constants from the slot's end).
fn tess_slot_log2() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_TESS_SLOT_LOG2").ok().and_then(|v| v.parse().ok()).filter(|v| (8..=20).contains(v)).unwrap_or(15))
}

/// The most patches a workgroup of the hull pass holds (`DS_TESS_PPT`, diagnosis; default 0:
/// VGT_LS_HS_CONFIG.NUM_PATCHES as it is). A hull program lays its patches out in its off-chip
/// slot by relative patch id; where the title's count would carry them past the slot's end (control
/// points grow from its start, the constants from its end), fewer a workgroup keeps them apart.
fn tess_ppt() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_TESS_PPT").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// The most passes one tessellated draw is recorded as: its patches come from the title's count
/// times its instances, and a wild one would record passes for minutes.
const TESS_MOST_PASSES: u32 = 4096;

/// Whether a draw of so many patches takes more passes than that (it is left out and counted).
fn tess_too_long(patches: u32, ppt: u32, tgs: u32) -> bool {
    patches.div_ceil(ppt.max(1)).div_ceil(tgs.max(1)) > TESS_MOST_PASSES
}

/// Patches a workgroup of the hull pass: the threadgroup's, at most `cap` where it is not 0.
fn group_patches(hw: u32, cap: u32) -> u32 {
    if cap == 0 { hw } else { hw.min(cap) }
}

/// Whether a VGT_LS_HS_CONFIG value, VGT_TF_PARAM and hull program are met together for the first
/// time (logged once each, the first 32).
fn tess_new_config(ls_hs: u32, tf: u32, hull: u64) -> bool {
    static SEEN: std::sync::Mutex<Vec<(u32, u32, u64)>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() >= 32 || seen.contains(&(ls_hs, tf, hull)) {
        return false;
    }
    seen.push((ls_hs, tf, hull));
    true
}

/// The patches (at most `hw`) a workgroup of the hull pass holds with the merged program's
/// outputs within its off-chip slot of `slot` bytes and apart (`rdna::offchip`): the front half
/// at `front`, the back half at `back`. `None` where its slot's addresses are not followed.
/// Kept by the halves' code.
fn tess_fit(front: u64, back: u64, hw: u32, out_cp: u32, slot: u64) -> Option<u32> {
    use std::collections::HashMap;
    static FITS: std::sync::Mutex<Option<HashMap<(u64, u64, u32, u32, u64), Option<u32>>>> = std::sync::Mutex::new(None);
    let (f, fh) = super::shaders::program(front).ok()?;
    let b = if back != 0 && back != front { super::shaders::program(back).ok() } else { None };
    let key = (fh, b.as_ref().map_or(0, |(_, h)| *h), hw, out_cp, slot);
    if let Some(&r) = FITS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).get(&key) {
        return r;
    }
    let l = rdna::offchip::layout_of_halves(&f, b.as_ref().map(|(b, _)| &b[..]), 2);
    if l.unknown != 0 {
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 16 {
            crate::info!("gpu: hull {front:#x}+{back:#x}: {} off-chip slot stores whose address is not followed, the first at {:#x} of its half ({} followed)", l.unknown, l.first_unknown.unwrap_or(0), l.stores.len());
        }
    }
    let r = l.fits(hw, out_cp, slot);
    FITS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(key, r);
    r
}

#[cfg(test)]
mod tess_group_tests {
    use super::{group_patches, tess_too_long};

    /// A wild count is left out; the largest the passes hold is drawn, one patch a threadgroup too.
    #[test]
    fn a_wild_patch_count_is_left_out() {
        assert!(!tess_too_long(0, 63, 128));
        assert!(!tess_too_long(10_000, 63, 128));
        assert!(!tess_too_long(4096 * 128, 1, 128));
        assert!(tess_too_long(4096 * 128 + 1, 1, 128));
        assert!(tess_too_long(u32::MAX, 63, 128));
    }

    #[test]
    fn a_workgroup_holds_the_threadgroups_patches_or_fewer() {
        assert_eq!(group_patches(63, 0), 63);
        assert_eq!(group_patches(63, 16), 16);
        assert_eq!(group_patches(8, 16), 8);
        assert_eq!(group_patches(0, 16), 0);
    }
}

/// Threadgroups per pass of a tessellated draw (`DS_TESS_TGS`, default 128: 4 MiB of off-chip
/// slots at 32 KiB, within the rings titles allocate).
fn tess_tgs() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_TESS_TGS").ok().and_then(|v| v.parse().ok()).filter(|&v| v > 0).unwrap_or(128))
}

/// `DS_TESS_PASSES` (diagnosis): the passes of a tessellated draw run, 1 the hull pass, 2 the
/// domain pass (default 3, both).
fn tess_passes() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DS_TESS_PASSES").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
}
