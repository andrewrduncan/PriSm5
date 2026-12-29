//! One-frame diagnosis, never enabled by default. An integer GPU probe compares
//! the exact PreCopy destination and current import at a reader command boundary.
//! Results are read only by the containing batch's completion action.
use super::hal::{self, AsRaw};
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
#[path = "bytecompare_kernel.rs"]
mod kernel;

const MAX: usize = 65536;
const BYTES: u64 = 128 << 20;
const CPU_MAX: usize = 65536;
static CAPTURING: AtomicBool = AtomicBool::new(false);
static TICKET: AtomicU64 = AtomicU64::new(0);
static PICTURE: AtomicU64 = AtomicU64::new(u64::MAX);
static TARGET: AtomicU64 = AtomicU64::new(u64::MAX);
static ORDER: AtomicU64 = AtomicU64::new(0);
static CPU_ON: AtomicBool = AtomicBool::new(false);
static CPU_COUNT: AtomicU64 = AtomicU64::new(0);
static CPU: [Cpu; CPU_MAX] = [const { Cpu::new() }; CPU_MAX];
static STATE: Mutex<Option<State>> = Mutex::new(None);
struct Cpu {
    page: AtomicU64,
    tick: AtomicU64,
}
impl Cpu {
    const fn new() -> Self {
        Self {
            page: AtomicU64::new(0),
            tick: AtomicU64::new(0),
        }
    }
}
/// Fault observation, not an assertion that the retried CPU store has completed.
/// Signal-safe bounded atomics and the platform performance counter only.
pub fn cpu_fault(page: u64) {
    if !CPU_ON.load(Ordering::Relaxed) {
        return;
    }
    let k = CPU_COUNT.fetch_add(1, Ordering::Relaxed) as usize;
    if let Some(s) = CPU.get(k) {
        s.page.store(page & !4095, Ordering::Relaxed);
        s.tick
            .store(super::timeline::now().max(1) as u64, Ordering::Release);
    }
}
// Index published observations once, and bound report samples across the frame.
#[derive(Default)]
struct CpuIndex {
    consumed: usize,
    pages: BTreeMap<u64, BTreeSet<(i64, usize)>>,
}
impl CpuIndex {
    fn ingest(&mut self) {
        let end = (CPU_COUNT.load(Ordering::Acquire) as usize).min(CPU_MAX);
        while self.consumed < end {
            let k = self.consumed;
            let c = &CPU[k];
            let t = c.tick.load(Ordering::Acquire);
            if t == 0 {
                break;
            } // An earlier signal handler has reserved, but not published.
            self.pages
                .entry(c.page.load(Ordering::Relaxed))
                .or_default()
                .insert((t as i64, k));
            self.consumed += 1;
        }
    }
    fn between(&self, base: u64, size: u64, lo: i64, hi: i64, limit: usize) -> (Vec<Value>, bool) {
        let mut out = Vec::new();
        if size == 0 || lo > hi {
            return (out, false);
        }
        for (&page, events) in self
            .pages
            .range((base & !4095)..=base.saturating_add(size - 1))
        {
            for &(tick, _) in events.range((lo, 0)..=(hi, usize::MAX)) {
                if out.len() == limit {
                    return (out, true);
                }
                out.push(json!({"page":format!("{page:#x}"),"host_tick":tick,"kind":"write-fault observation; actual retried store may occur later"}));
            }
        }
        (out, false)
    }
}
pub fn active() -> bool {
    CAPTURING.load(Ordering::Relaxed)
}
fn overlaps(a: u64, n: u64, b: u64, m: u64) -> bool {
    n != 0 && m != 0 && a < b.saturating_add(m) && b < a.saturating_add(n)
}
fn next() -> u64 {
    ORDER.fetch_add(1, Ordering::Relaxed) + 1
}
#[derive(Clone)]
struct Writer {
    seq: u64,
    cmd: u64,
    batch: u64,
    queue: String,
    program: u64,
    code: u64,
    base: u64,
    size: u64,
}
#[derive(Clone)]
struct Copy {
    source: hal::Buffer,
    source_offset: u64,
    dest: hal::Buffer,
    offset: u64,
    size: u64,
    base: u64,
    seq: u64,
    q: u32,
}
struct Results {
    buffer: hal::Buffer,
    memory: hal::Memory,
    ptr: usize,
    stride: u64,
}
impl Drop for Results {
    fn drop(&mut self) {
        hal::free_buffer(self.buffer, self.memory);
    }
}
#[derive(Clone, Copy)]
struct ProbePipe {
    pipeline: hal::Pipeline,
    layout: hal::PipelineLayout,
    set_layout: hal::BindLayout,
}
fn probe_pipe() -> Result<&'static ProbePipe, String> {
    static PIPE: std::sync::OnceLock<Result<ProbePipe, String>> = std::sync::OnceLock::new();
    PIPE.get_or_init(|| {
        let set_layout = hal::create_bind_layout(&hal::kernel_storage_bindings(3), false)?;
        let layout = hal::create_pipeline_layout(
            Some(set_layout),
            &[hal::PushRange {
                stages: hal::ShaderStages::COMPUTE,
                offset: 0,
                size: 16,
            }],
        )?;
        let spirv = kernel::shader();
        let pipeline = hal::create_compute_pipeline(&hal::ComputeDesc {
            spirv: &spirv,
            layout,
            subgroup32: false,
            dispatch_base: false,
            store: None,
        })?;
        Ok(ProbePipe {
            pipeline,
            layout,
            set_layout,
        })
    })
    .as_ref()
    .map_err(Clone::clone)
}
pub fn set_layout() -> Result<hal::BindLayout, String> {
    Ok(probe_pipe()?.set_layout)
}
#[cfg(test)]
thread_local! {static SERIAL:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};}
fn serial_mode() -> bool {
    #[cfg(test)]
    {
        return SERIAL.with(|s| s.get());
    }
    #[cfg(not(test))]
    {
        false
    }
}
struct State {
    target: u64,
    results: Arc<Results>,
    pool: hal::QueryPool,
    next_q: u32,
    calibration: Option<(u64, i64)>,
    frequency: i64,
    copies: HashMap<(u64, u64), Copy>,
    writers: VecDeque<Writer>,
    barriers: HashMap<u64, u64>,
    cpu_index: CpuIndex,
    example_words_left: usize,
    cpu_samples_left: usize,
    rows: Vec<Value>,
    unknown_origins: u64,
    reserved: u64,
    late_ranges: u64,
    comparisons: u64,
    equal: u64,
    pending: u64,
    bytes: u64,
    skipped: u64,
    writer_drops: u64,
    split_passes: u64,
    discarded: u64,
    errors: Vec<String>,
    closed: bool,
    started: bool,
    flip_ticket: Option<u64>,
    presented_flip: Option<u64>,
}
impl State {
    fn query(&mut self, n: u32) -> Option<u32> {
        if self.next_q + n > MAX as u32 * 4 {
            self.skipped += 1;
            None
        } else {
            let q = self.next_q;
            self.next_q += n;
            Some(q)
        }
    }
}

pub fn command(arg: &str) -> Result<(), String> {
    match arg.trim() {
        "ready" => {
            probe_pipe()?;
            crate::info!("bytecompare ready; integer comparison shader compiled; no capture");
        }
        "arm" => {
            let mut g = STATE.lock();
            if g.is_some() {
                return Err("one byte comparison per process; already armed".into());
            }
            let target = super::FRAMES.load(Ordering::Relaxed) + 1;
            probe_pipe()?;
            let pool = hal::create_query_pool(MAX as u32 * 4)?;
            let stride = (kernel::RESULT_WORDS as u64 * 4)
                .next_multiple_of(hal::caps().min_storage_align.max(64));
            if stride * MAX as u64 > BYTES {
                hal::destroy_query_pool(pool);
                return Err("result budget exceeded".into());
            }
            let (buffer, memory, ptr) =
                match hal::host_buffer(stride * MAX as u64, hal::BufUsage::STORAGE) {
                    Ok(v) => v,
                    Err(e) => {
                        hal::destroy_query_pool(pool);
                        return Err(e);
                    }
                };
            let results = Arc::new(Results {
                buffer,
                memory,
                ptr: ptr as usize,
                stride,
            });
            let mut frequency = 0i64;
            unsafe {
                crate::platform::os::Win32::System::Performance::QueryPerformanceFrequency(
                    &mut frequency,
                );
            }
            *g = Some(State {
                target,
                results,
                pool,
                next_q: 0,
                calibration: hal::calibrate(),
                frequency: frequency.max(1),
                copies: HashMap::new(),
                writers: VecDeque::new(),
                barriers: HashMap::new(),
                cpu_index: CpuIndex::default(),
                example_words_left: 4096,
                cpu_samples_left: 4096,
                rows: Vec::new(),
                unknown_origins: 0,
                reserved: 0,
                late_ranges: 0,
                comparisons: 0,
                equal: 0,
                pending: 0,
                bytes: 0,
                skipped: 0,
                writer_drops: 0,
                split_passes: 0,
                discarded: 0,
                errors: Vec::new(),
                closed: false,
                started: false,
                flip_ticket: None,
                presented_flip: None,
            });
            TARGET.store(target, Ordering::Release);
            CPU_ON.store(true, Ordering::Release);
            // Expire ordinary binding memos so actual bindings are observed in the window.
            super::tune::set("pre_max", super::tune::pre_max());
            crate::info!(
                "bytecompare armed recording flip {target}; limit {} MiB; production shaders unchanged; compact GPU byte comparison",
                BYTES >> 20
            );
        }
        "report" => {
            let g = STATE.lock();
            let s = g.as_ref().ok_or("not armed")?;
            if !s.closed || s.pending != 0 || s.reserved != 0 {
                return Err(format!(
                    "bytecompare pending: closed {}, {} batches/ranges",
                    s.closed, s.pending
                ));
            }
            CPU_ON.store(false, Ordering::Release);
            let result = json!({"recording_flip":s.target,"flip_ticket":s.flip_ticket,"presented_flip":s.presented_flip,"comparisons":s.comparisons,"equal_ranges":s.equal,"differing_ranges":s.rows,"paired_bytes_scanned":s.bytes,"result_capacity_bytes":s.results.stride*MAX as u64,"late_ranges":s.late_ranges,"unrecorded_bindings":s.reserved,"reused_copy_origins_without_timestamp":s.unknown_origins,"skipped_ranges":s.skipped,"gpu_writer_history_drops":s.writer_drops,"discarded_observations":s.discarded,"barrier_scope":"non-diagnostic full barriers in this run; disabling command shortcuts also changes ordering","gpu_writer_scope":"recorded storage-write notes; zero program/code means a generic writer without shader identity; not an execution timeline","cpu_fault_observations":CPU_COUNT.load(Ordering::Acquire),"cpu_fault_overflow":CPU_COUNT.load(Ordering::Acquire).saturating_sub(CPU_MAX as u64),"cpu_write_coverage":"fault observations only; unarmed/repeated writes are not all observed; no-fault does not mean no CPU write","ranges_after_diagnostic_rendering_split":s.split_passes,"report_sample_limits":{"differing_words_per_range":64,"differing_words_per_frame":4096,"cpu_events_per_range":32,"cpu_events_per_frame":4096},"diagnostic_added_barrier":"COMPUTE SHADER_READ to subsequent MEMORY_READ/WRITE; TRANSFER_WRITE to SHADER_READ and HOST_WRITE to SHADER_READ/WRITE; splitting an active rendering instance also uses its normal full barrier; these perturb ordering","errors":s.errors,"complete":s.comparisons>0&&s.presented_flip.is_some()&&s.skipped==0&&s.late_ranges==0&&s.errors.is_empty(),"scope":"actual PreCopy buffer bindings only; read sampled immediately before reader recording path, not an instrumented shader load"});
            let dir = crate::run_dir().ok_or("no run directory")?;
            let path = dir.join("bytecompare.json");
            std::fs::write(
                &path,
                serde_json::to_vec_pretty(&result).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            crate::info!(
                "bytecompare report {}; {} compared, {} differing, {} skipped",
                path.display(),
                s.comparisons,
                s.rows.len(),
                s.skipped
            );
        }
        _ => return Err("usage: bytecompare ready | arm | report".into()),
    }
    Ok(())
}
/// The main graphics CP's boundaries delimit one recorded frame. FRAMES itself
/// is also written by presentation and may move backwards while recording ahead.
pub fn flip(queue: &str, n: u64) {
    if queue != "gpu-gfx" || TARGET.load(Ordering::Relaxed) == u64::MAX {
        return;
    }
    let mut g = STATE.lock();
    if let Some(s) = g.as_mut() {
        if !s.started {
            s.started = true;
            s.target = n;
            CAPTURING.store(true, Ordering::Release);
            super::tune::set("pre_max", super::tune::pre_max());
        } else if !s.closed {
            s.closed = true;
            CAPTURING.store(false, Ordering::Release);
            TARGET.store(u64::MAX, Ordering::Release);
        }
    }
}
/// Called before queuing the flip's completion, while its preceding GPU work
/// is still attached to this CP. Associates the captured frame with its ticket.
pub fn frame_ticket(queue: &str, ticket: u64) {
    if queue == "gpu-gfx" && active() {
        if let Some(s) = STATE.lock().as_mut() {
            s.flip_ticket = Some(ticket);
            TICKET.store(ticket, Ordering::Release);
        }
    }
}
/// Called for the exact ticket displayed, not a read of the run-ahead counter.
pub fn shown(ticket: u64, flip: u64) {
    if ticket != 0 && TICKET.load(Ordering::Acquire) == ticket {
        if let Some(s) = STATE.lock().as_mut() {
            s.presented_flip = Some(flip);
            PICTURE.store(flip, Ordering::Release);
        }
    }
}
pub fn picture(flip: u64) -> Option<String> {
    if PICTURE
        .compare_exchange(flip, u64::MAX, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        Some("bytecompare-frame".into())
    } else {
        None
    }
}
thread_local! {
    static DIAGNOSTIC_SPLIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// Splitting rendering for this observer must not make a later range claim
/// that an original barrier covered its writer. Preserve nesting on this CP.
pub fn diagnostic_split<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            DIAGNOSTIC_SPLIT.with(|v| v.set(self.0));
        }
    }
    let _restore = Restore(DIAGNOSTIC_SPLIT.with(|v| v.replace(true)));
    f()
}
pub fn barrier(cmd: hal::CmdBuffer) {
    if active() && !DIAGNOSTIC_SPLIT.with(|v| v.get()) {
        if let Some(s) = STATE.lock().as_mut() {
            s.barriers.insert(cmd.as_raw(), next());
        }
    }
}
pub fn writer(
    cmd: hal::CmdBuffer,
    batch: u64,
    queue: &str,
    program: u64,
    code: u64,
    writes: &[(u64, u64)],
) {
    if !active() {
        return;
    }
    let mut g = STATE.lock();
    let Some(s) = g.as_mut() else { return };
    for &(base, size) in writes {
        if s.writers.len() == MAX {
            s.writers.pop_front();
            s.writer_drops += 1;
        }
        s.writers.push_back(Writer {
            seq: next(),
            cmd: cmd.as_raw(),
            batch,
            queue: queue.into(),
            program,
            code,
            base,
            size,
        });
    }
}
pub fn new_copy(base: u64, src: hal::Buffer, dst: hal::Buffer, r: hal::BufferCopy) {
    if !active() {
        return;
    }
    let mut g = STATE.lock();
    let Some(s) = g.as_mut() else { return };
    if s.copies.len() >= MAX {
        s.skipped += 1;
        return;
    }
    let Some(q) = s.query(2) else { return };
    s.copies.insert(
        (dst.as_raw(), r.dst_offset),
        Copy {
            source: src,
            source_offset: r.src_offset,
            dest: dst,
            offset: r.dst_offset,
            size: r.size,
            base,
            seq: next(),
            q,
        },
    );
}
/// Timestamp the actual prologue copy, not the CPU call that appended it.
pub fn copy_stamp(cmd: hal::CmdBuffer, dst: hal::Buffer, offset: u64, after: bool) {
    if !CPU_ON.load(Ordering::Relaxed) {
        return;
    }
    let g = STATE.lock();
    let Some(s) = g.as_ref() else { return };
    let Some(c) = s.copies.get(&(dst.as_raw(), offset)) else {
        return;
    };
    if !after {
        hal::Cmd::raw(cmd).reset_queries(s.pool, c.q, 2);
    }
    hal::Cmd::raw(cmd).write_timestamp(s.pool, c.q + after as u32);
}
#[derive(Clone)]
pub struct Range {
    copy: Copy,
    base: u64,
    size: u64,
    bias: u64,
    program: u64,
    code: u64,
    binding: u32,
    descriptor: u32,
    stage: u8,
    record: u64,
    current: Option<(hal::Buffer, u64)>,
}
pub fn binding(
    base: u64,
    size: u64,
    dest: hal::Buffer,
    offset: u64,
    bias: u64,
    program: u64,
    code: u64,
    binding: u32,
    descriptor: u32,
    stage: u8,
) -> Option<Range> {
    if !active() {
        return None;
    }
    let mut g = STATE.lock();
    let s = g.as_mut()?;
    let copy = match s.copies.get(&(dest.as_raw(), offset)).cloned() {
        Some(c) => c,
        None => {
            s.unknown_origins += 1;
            Copy {
                source: hal::Buffer::default(),
                source_offset: 0,
                dest,
                offset,
                size: (bias + size).next_multiple_of(4),
                base: base - bias,
                seq: 0,
                q: u32::MAX,
            }
        }
    };
    if size == 0 || bias + size > copy.size {
        s.skipped += 1;
        return None;
    }
    s.reserved += 1;
    Some(Range {
        copy,
        base,
        size,
        bias,
        program,
        code,
        binding,
        descriptor,
        stage,
        record: next(),
        current: None,
    })
}
/// Verify the original import is still the one currently covering this range;
/// re-resolving it also protects that import through the reader's open batch.
pub fn source_location(r: &Range) -> (u64, u64) {
    (r.base - r.bias, (r.bias + r.size).next_multiple_of(4))
}
pub fn current_source(r: &mut Range, source: hal::Buffer, offset: u64) {
    r.current = Some((source, offset));
}
pub fn skip(n: usize) {
    if let Some(s) = STATE.lock().as_mut() {
        s.skipped += n as u64;
        s.reserved = s.reserved.saturating_sub(n as u64);
    }
}
/// Last non-diagnostic full barrier in this command buffer.
pub fn last_barrier(cmd: hal::CmdBuffer) -> u64 {
    STATE
        .lock()
        .as_ref()
        .and_then(|s| s.barriers.get(&cmd.as_raw()).copied())
        .unwrap_or(0)
}
/// Diagnostic observations carry no guest CP effect. Their owner must hand them
/// to the batch fence, or explicitly invalidate them when discarding the batch.
pub struct Observation {
    action: Option<super::exec::Action>,
}
impl Observation {
    fn new(action: super::exec::Action) -> Self {
        Self {
            action: Some(action),
        }
    }
    pub fn run(mut self) {
        if let Some(action) = self.action.take() {
            action();
        }
    }
    pub fn into_action(self) -> super::exec::Action {
        Box::new(move || self.run())
    }
}
impl Drop for Observation {
    fn drop(&mut self) {
        if self.action.is_some() {
            if let Some(s) = STATE.lock().as_mut() {
                s.pending = s.pending.saturating_sub(1);
                s.skipped += 1;
                s.discarded += 1;
            }
        }
    }
}
/// Compare on the GPU at the consumer boundary, then harvest after its batch fence.
/// No wait or CPU buffer read occurs on the recording thread.
pub fn record(
    cmd: hal::CmdBuffer,
    batch: u64,
    queue: &str,
    r: Range,
    split: bool,
    before_barrier: u64,
    set: hal::DescSet,
) -> Option<Observation> {
    let mut g = STATE.lock();
    let s = g.as_mut()?;
    s.reserved = s.reserved.saturating_sub(1);
    if s.closed {
        s.late_ranges += 1;
    }
    let Some((source, source_offset)) = r.current else {
        s.skipped += 1;
        return None;
    };
    if s.comparisons >= MAX as u64 {
        s.skipped += 1;
        return None;
    }
    let Some(q) = s.query(2) else { return None };
    let pipe = match probe_pipe() {
        Ok(p) => *p,
        Err(e) => {
            s.errors.push(e);
            return None;
        }
    };
    let results = s.results.clone();
    let result_offset = s.comparisons * results.stride;
    let ptr = results.ptr + result_offset as usize;
    unsafe {
        let words = std::slice::from_raw_parts_mut(ptr as *mut u32, kernel::RESULT_WORDS);
        words.fill(0);
        words[1] = u32::MAX;
    }
    let align = hal::caps().min_storage_align.max(4);
    let ca = r.copy.offset + r.bias;
    let sa = source_offset + r.bias;
    let co = ca & !(align - 1);
    let so = sa & !(align - 1);
    let first = [
        (ca - co) as u32,
        (sa - so) as u32,
        r.size as u32,
        if serial_mode() { 0 } else { 1 },
    ];
    if first[0] & 3 != first[1] & 3 || r.size > 8 << 20 {
        s.skipped += 1;
        return None;
    }
    hal::write_set(
        set,
        &[
            (
                0,
                hal::DescKind::StorageBuffer,
                hal::BufferRange {
                    buffer: r.copy.dest,
                    offset: co,
                    range: (ca - co + r.size).next_multiple_of(4),
                },
            ),
            (
                1,
                hal::DescKind::StorageBuffer,
                hal::BufferRange {
                    buffer: source,
                    offset: so,
                    range: (sa - so + r.size).next_multiple_of(4),
                },
            ),
            (
                2,
                hal::DescKind::StorageBuffer,
                hal::BufferRange {
                    buffer: results.buffer,
                    offset: result_offset,
                    range: kernel::RESULT_WORDS as u64 * 4,
                },
            ),
        ],
        &[],
    );
    let writer = s
        .writers
        .iter()
        .rev()
        .find(|w| overlaps(r.base, r.size, w.base, w.size))
        .cloned();
    let covered = writer
        .as_ref()
        .and_then(|w| (w.cmd == cmd.as_raw() && w.batch == batch).then(|| before_barrier > w.seq));
    let reader_order = next();
    let pool = s.pool;
    let cal = s.calibration;
    let freq = s.frequency;
    let queue = queue.to_string();
    s.comparisons += 1;
    s.pending += 1;
    s.bytes += 2 * r.size;
    s.split_passes += split as u64;
    drop(g);
    let c = hal::Cmd::raw(cmd);
    c.reset_queries(pool, q, 2);
    let mb = hal::MemoryBarrier::new(
        hal::Access::TRANSFER_WRITE | hal::Access::HOST_WRITE,
        hal::Access::SHADER_READ | hal::Access::SHADER_WRITE,
    );
    c.barrier(
        hal::Stages::TRANSFER | hal::Stages::HOST,
        hal::Stages::COMPUTE,
        &[mb],
        &[],
    );
    c.write_timestamp(pool, q);
    c.bind_pipeline(hal::BindPoint::Compute, pipe.pipeline);
    c.bind_set(hal::BindPoint::Compute, pipe.layout, set);
    c.push_constants(
        pipe.layout,
        hal::ShaderStages::COMPUTE,
        0,
        &first
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    c.dispatch(
        if first[3] == 0 {
            1
        } else {
            ((r.size + ((first[0] & 3) as u64)).div_ceil(4)).div_ceil(64) as u32
        },
        1,
        1,
    );
    c.write_timestamp(pool, q + 1);
    let war = hal::MemoryBarrier::new(
        hal::Access::SHADER_READ,
        hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE,
    );
    c.barrier(hal::Stages::COMPUTE, hal::Stages::ALL, &[war], &[]);
    let mb = hal::MemoryBarrier::new(hal::Access::SHADER_WRITE, hal::Access::HOST_READ);
    c.barrier(hal::Stages::COMPUTE, hal::Stages::HOST, &[mb], &[]);
    Some(Observation::new(Box::new(move || {
        let _keep = results;
        let words = unsafe { std::slice::from_raw_parts(ptr as *const u32, kernel::RESULT_WORDS) };
        let count = words[0] as u64;
        let first_difference = words[1];
        let differing_words = words[2];
        let mut g = STATE.lock();
        let Some(s) = g.as_mut() else { return };
        let sampled_words = (differing_words.min(64) as usize).min(s.example_words_left);
        s.example_words_left -= sampled_words;
        let mut examples = Vec::new();
        for sample in words[4..].chunks_exact(4).take(sampled_words) {
            for k in 0..4 {
                if sample[3] & (1 << k) != 0 {
                    let at = sample[0] as i64 * 4 + k - ((first[0] & 3) as i64);
                    examples.push(json!({"byte_offset":at,"copied":(sample[1]>>(k*8))&255,"source_at_reader":(sample[2]>>(k*8))&255}));
                }
            }
        }
        examples.sort_by_key(|v| v["byte_offset"].as_i64());
        let mut times = [0; 2];
        let mut ct = [0; 2];
        let timing = hal::query_ticks(pool, q, &mut times, false).unwrap_or(false)
            && r.copy.q != u32::MAX
            && hal::query_ticks(pool, r.copy.q, &mut ct, false).unwrap_or(false);
        let period = hal::timestamp_period() as f64;
        let conv = |t: u64| {
            cal.map(|(gpu, host)| {
                host + (t.wrapping_sub(gpu) as i64 as f64 * period * freq as f64 / 1e9) as i64
            })
        };
        s.cpu_index.ingest();
        let (between, cpu_truncated) = if timing && count != 0 {
            match (conv(ct[0]), conv(times[1])) {
                (Some(lo), Some(hi)) => {
                    s.cpu_index
                        .between(r.base, r.size, lo, hi, s.cpu_samples_left.min(32))
                }
                _ => (Vec::new(), false),
            }
        } else {
            (Vec::new(), false)
        };
        s.cpu_samples_left -= between.len();
        s.pending -= 1;
        if count == 0 {
            s.equal += 1
        } else {
            s.rows.push(json!({"base":format!("{:#x}",r.base),"size":r.size,"reader":{"program":format!("{:#x}",r.program),"code_hash":format!("{:#x}",r.code),"resource_index":r.binding,"descriptor_binding":r.descriptor,"stage":r.stage,"queue":queue,"batch":batch},"differing_bytes":count,"sampled_differing_words":sampled_words,"difference_examples_truncated":(sampled_words as u32)<differing_words,"total_differing_words":differing_words,"first_differing_byte":first_difference,"sampled_differences":examples,"source_buffer":source.as_raw(),"source_offset":source_offset+r.bias,"original_copy_source_buffer":(r.copy.seq!=0).then(||r.copy.source.as_raw()),"source_mapping_changed_since_copy":(r.copy.seq!=0).then(||r.copy.source!=source||r.copy.source_offset!=source_offset),"copied_buffer":r.copy.dest.as_raw(),"copied_offset":r.copy.offset+r.bias,"last_gpu_writer_recorded":writer.map(|w|json!({"program":format!("{:#x}",w.program),"code_hash":format!("{:#x}",w.code),"queue":w.queue,"command_buffer":w.cmd,"batch":w.batch,"base":format!("{:#x}",w.base),"size":w.size,"recorded_order":w.seq,"recorded_after_copy_declaration":(r.copy.seq!=0).then_some(w.seq>r.copy.seq)})),"recorded_order":reader_order,"binding_recorded_order":r.record,"original_full_barrier_after_same_command_writer":covered,"split_rendering_instance":split,"cpu_faults_between_calibrated_copy_start_and_read_end":between,"cpu_fault_samples_truncated":cpu_truncated,"gpu_copy_ticks":timing.then_some(ct),"gpu_read_ticks":timing.then_some(times),"calibration_available":cal.is_some(),"cpu_timing_limit":"calibration deviation is not supplied; faults precede actual stores; absence is unknown"}));
        }
        drop(g);
    })))
}
fn record_pair(
    cmd: hal::CmdBuffer,
    copied: hal::Buffer,
    co: u64,
    source: hal::Buffer,
    so: u64,
    rb: hal::Buffer,
    n: u64,
    pool: hal::QueryPool,
    q: u32,
) {
    let c = hal::Cmd::raw(cmd);
    c.reset_queries(pool, q, 2);
    let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::TRANSFER_READ);
    c.barrier(hal::Stages::TRANSFER, hal::Stages::TRANSFER, &[mb], &[]);
    c.write_timestamp(pool, q);
    c.copy_buffer(
        copied,
        rb,
        &[hal::BufferCopy {
            src_offset: co,
            dst_offset: 0,
            size: n,
        }],
    );
    c.copy_buffer(
        source,
        rb,
        &[hal::BufferCopy {
            src_offset: so,
            dst_offset: n,
            size: n,
        }],
    );
    c.write_timestamp(pool, q + 1);
    let mb = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
    c.barrier(hal::Stages::TRANSFER, hal::Stages::HOST, &[mb], &[]);
}
fn differences(a: &[u8], b: &[u8]) -> (u64, Vec<Value>) {
    assert_eq!(a.len(), b.len());
    let mut n = 0;
    let mut out = Vec::new();
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        if a != b {
            n += 1;
            if out.len() < 64 {
                out.push(json!({"byte_offset":i,"copied":a,"source_at_reader":b}));
            }
        }
    }
    (n, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fault_samples_respect_time_pages_and_the_report_budget() {
        let mut index = CpuIndex::default();
        index
            .pages
            .insert(0x9000, [(10, 0), (20, 1), (30, 2)].into());
        index.pages.insert(0xa000, [(20, 3)].into());
        let (events, truncated) = index.between(0x9fff, 2, 20, 20, 32);
        assert_eq!(events.len(), 2);
        assert!(!truncated);
        let (events, truncated) = index.between(0x9000, 4096, 10, 30, 2);
        assert_eq!(events.len(), 2);
        assert!(truncated);
        assert!(index.between(0xb000, 4096, 0, 100, 32).0.is_empty());
        assert!(index.between(0x9000, 0, 0, 100, 32).0.is_empty());
        assert!(index.between(0x9000, 1, 0, 100, 0).1);
    }
    #[test]
    fn byte_difference_lengths_are_exact() {
        let a = [0u8; 80];
        let b = [1u8; 80];
        let (n, v) = differences(&a, &b);
        assert_eq!((n, v.len()), (80, 64));
        assert_eq!(differences(&a, &a).0, 0);
    }
    #[test]
    #[ignore = "needs the card; run through evo-turn"]
    fn a_late_gpu_writer_is_seen_at_the_reader() {
        crate::hle::kernel::time::init();
        super::super::vk::init().unwrap();
        let (src, sm, sp) = hal::host_buffer(
            64,
            hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_SRC | hal::BufUsage::TRANSFER_DST,
        )
        .unwrap();
        let (copy, cm, _) = hal::host_buffer(
            64,
            hal::BufUsage::TRANSFER_SRC | hal::BufUsage::TRANSFER_DST,
        )
        .unwrap();
        let (rb, rm, rp) = hal::host_buffer(128, hal::BufUsage::TRANSFER_DST).unwrap();
        let pool = hal::create_query_pool(2).unwrap();
        unsafe {
            std::slice::from_raw_parts_mut(sp, 64).fill(0x11);
        }
        super::super::images::with(|im| {
            im.one_shot(|cmd| {
                let c = hal::Cmd::raw(cmd);
                c.copy_buffer(
                    src,
                    copy,
                    &[hal::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: 64,
                    }],
                );
                let mb = hal::MemoryBarrier::new(
                    hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE,
                    hal::Access::TRANSFER_WRITE,
                );
                c.barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
                c.fill_buffer(src, 0, 64, 0x22222222);
                record_pair(cmd, copy, 0, src, 0, rb, 64, pool, 0);
            })
        });
        let a = unsafe { std::slice::from_raw_parts(rp, 64) };
        let b = unsafe { std::slice::from_raw_parts(rp.add(64), 64) };
        assert_eq!(
            differences(a, b).0,
            64,
            "RED: reading source twice instead of actual destination hides the late writer"
        );
        assert!(a.iter().all(|v| *v == 0x11));
        assert!(b.iter().all(|v| *v == 0x22));
        hal::free_buffer(src, sm);
        hal::free_buffer(copy, cm);
        hal::free_buffer(rb, rm);
        hal::destroy_query_pool(pool);
    }
    #[test]
    #[ignore = "needs the card; run through evo-turn"]
    fn the_live_probe_keeps_the_copy_and_the_reader_and_the_flip_together() {
        crate::hle::kernel::time::init();
        super::super::vk::init().unwrap();
        command("arm").unwrap();
        flip("gpu-gfx", 1000);
        assert!(active());
        super::super::FRAMES.store(10, Ordering::Relaxed);
        assert!(active(), "presentation must not close the recording window");
        let (src, sm, sp) = hal::host_buffer(
            512,
            hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_SRC | hal::BufUsage::TRANSFER_DST,
        )
        .unwrap();
        let (copy, cm, _) =
            hal::host_buffer(512, hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_DST).unwrap();
        unsafe {
            std::slice::from_raw_parts_mut(sp, 512).fill(0x11);
        }
        let region = hal::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: 512,
        };
        new_copy(0x900000, src, copy, region);
        let pool = hal::create_desc_pool(80, &[(hal::DescKind::StorageBuffer, 240)]).unwrap();
        let sets: Vec<_> = (0..80)
            .map(|_| hal::allocate_set(pool, set_layout().unwrap()).unwrap())
            .collect();
        let mut actions = Vec::new();
        super::super::images::with(|im| {
            im.one_shot(|cmd| {
                let c = hal::Cmd::raw(cmd);
                copy_stamp(cmd, copy, 0, false);
                c.copy_buffer(src, copy, &[region]);
                copy_stamp(cmd, copy, 0, true);
                let mut r = binding(0x900000, 64, copy, 0, 0, 0x800, 1, 2, 5, 1).unwrap();
                current_source(&mut r, src, 0);
                SERIAL.with(|s| s.set(true));
                actions.push(record(cmd, 7, "test", r, false, 0, sets[0]).unwrap());
                let mb = hal::MemoryBarrier::new(
                    hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE,
                    hal::Access::TRANSFER_WRITE,
                );
                c.barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
                c.fill_buffer(src, 0, 512, 0x22222222);
                writer(cmd, 7, "late-writer", 0x700, 0x77, &[(0x900000, 512)]);
                let mb = hal::MemoryBarrier::new(
                    hal::Access::MEMORY_WRITE,
                    hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE,
                );
                c.barrier(hal::Stages::ALL, hal::Stages::ALL, &[mb], &[]);
                barrier(cmd);
                let original_barrier = last_barrier(cmd);
                diagnostic_split(|| {
                    c.barrier(hal::Stages::ALL, hal::Stages::ALL, &[mb], &[]);
                    barrier(cmd);
                    diagnostic_split(|| barrier(cmd));
                });
                assert_eq!(
                    last_barrier(cmd),
                    original_barrier,
                    "diagnostic splits are not original barriers"
                );
                let mut r = binding(0x900000, 64, copy, 0, 0, 0x800, 1, 2, 5, 1).unwrap();
                current_source(&mut r, src, 0);
                SERIAL.with(|s| s.set(true));
                actions.push(record(cmd, 7, "test", r, false, last_barrier(cmd), sets[1]).unwrap());
                SERIAL.with(|s| s.set(false));
                let mut r = binding(0x900000, 64, copy, 0, 0, 0x800, 1, 2, 5, 1).unwrap();
                current_source(&mut r, src, 0);
                actions.push(record(cmd, 7, "test", r, false, last_barrier(cmd), sets[2]).unwrap());
                let mut slot = 3;
                for bias in 0..4u64 {
                    for len in [1, 2, 3, 4, 5, 17, 18, 63 - bias] {
                        for serial in [true, false] {
                            SERIAL.with(|s| s.set(serial));
                            let mut r =
                                binding(0x900000 + bias, len, copy, 0, bias, 0x800, 1, 2, 5, 1)
                                    .unwrap();
                            current_source(&mut r, src, 0);
                            actions.push(
                                record(cmd, 7, "test", r, false, last_barrier(cmd), sets[slot])
                                    .unwrap(),
                            );
                            slot += 1;
                        }
                    }
                }
                // The compact result overflows its 64-word example area,
                // while both modes must still count the complete range exactly.
                for serial in [true, false] {
                    SERIAL.with(|s| s.set(serial));
                    let mut r = binding(0x900003, 509, copy, 0, 3, 0x800, 1, 2, 5, 1).unwrap();
                    current_source(&mut r, src, 0);
                    actions.push(
                        record(cmd, 7, "test", r, false, last_barrier(cmd), sets[slot]).unwrap(),
                    );
                    slot += 1;
                }
                SERIAL.with(|s| s.set(false));
            })
        });
        for action in actions {
            action.run();
        }
        frame_ticket("gpu-gfx", 900);
        flip("gpu-gfx", 1001);
        shown(900, 42);
        assert_eq!(picture(41), None);
        assert_eq!(picture(42), Some("bytecompare-frame".into()));
        assert_eq!(picture(42), None);
        let mut g = STATE.lock();
        let s = g.as_ref().unwrap();
        assert_eq!(
            (s.comparisons, s.equal, s.pending, s.reserved),
            (69, 1, 0, 0)
        );
        assert_eq!(s.rows.len(), 68);
        for pair in s.rows[..66].chunks_exact(2) {
            assert_eq!(pair[0]["differing_bytes"], pair[1]["differing_bytes"]);
            assert_eq!(
                pair[0]["sampled_differences"],
                pair[1]["sampled_differences"]
            );
            assert_eq!(pair[0]["differing_bytes"], pair[0]["size"]);
            assert_eq!(pair[0]["first_differing_byte"], 0);
        }
        assert_eq!(s.rows[0]["differing_bytes"], s.rows[1]["differing_bytes"]);
        assert_eq!(
            s.rows[0]["sampled_differences"],
            s.rows[1]["sampled_differences"]
        );
        for row in &s.rows[66..] {
            assert_eq!(row["differing_bytes"], 509);
            assert_eq!(row["first_differing_byte"], 0);
            assert_eq!(row["total_differing_words"], 128);
            assert_eq!(row["sampled_differing_words"], 64);
            assert_eq!(row["difference_examples_truncated"], true);
            for sample in row["sampled_differences"].as_array().unwrap() {
                assert!(sample["byte_offset"].as_u64().unwrap() < 509);
                assert_eq!(sample["copied"], 0x11);
                assert_eq!(sample["source_at_reader"], 0x22);
            }
        }
        assert_eq!(s.rows[0]["differing_bytes"], 64);
        assert_eq!(s.rows[0]["last_gpu_writer_recorded"]["program"], "0x700");
        assert_eq!(
            s.rows[0]["original_full_barrier_after_same_command_writer"],
            true
        );
        assert_eq!(s.rows[0]["reader"]["program"], "0x800");
        assert_eq!((s.flip_ticket, s.presented_flip), (Some(900), Some(42)));
        assert!(s.closed);
        let s = g.take().unwrap();
        drop(g);
        CPU_ON.store(false, Ordering::Release);
        hal::destroy_desc_pool(pool);
        hal::destroy_query_pool(s.pool);
        hal::free_buffer(src, sm);
        hal::free_buffer(copy, cm);
    }
    #[test]
    #[ignore = "needs the card; run through evo-turn"]
    fn a_deferred_batch_preserves_its_probe_until_the_fence() {
        crate::hle::kernel::time::init();
        crate::mem::reserve_guest_range().unwrap();
        super::super::vk::init().unwrap();
        command("arm").unwrap();
        flip("gpu-gfx", 1000);
        let (src, sm, sp) = hal::host_buffer(
            64,
            hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_SRC | hal::BufUsage::TRANSFER_DST,
        )
        .unwrap();
        let (copy, cm, _) =
            hal::host_buffer(64, hal::BufUsage::STORAGE | hal::BufUsage::TRANSFER_DST).unwrap();
        unsafe {
            std::slice::from_raw_parts_mut(sp, 64).fill(0x11);
        }
        let region = hal::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: 64,
        };
        new_copy(0x900000, src, copy, region);
        super::super::exec::bytecompare_test_deferred(|cmd, set| {
            let c = hal::Cmd::raw(cmd);
            copy_stamp(cmd, copy, 0, false);
            c.copy_buffer(src, copy, &[region]);
            copy_stamp(cmd, copy, 0, true);
            let mb = hal::MemoryBarrier::new(
                hal::Access::MEMORY_READ | hal::Access::MEMORY_WRITE,
                hal::Access::TRANSFER_WRITE,
            );
            c.barrier(hal::Stages::ALL, hal::Stages::TRANSFER, &[mb], &[]);
            c.fill_buffer(src, 0, 64, 0x22222222);
            writer(cmd, 1, "late-writer", 0x700, 0x77, &[(0x900000, 64)]);
            let mut r = binding(0x900000, 64, copy, 0, 0, 0x800, 1, 2, 5, 1).unwrap();
            current_source(&mut r, src, 0);
            record(cmd, 1, "probe-deferred", r, false, 0, set)
        });
        super::super::exec::bytecompare_test_cancelled(|cmd, set| {
            let mut r = binding(0x900000, 64, copy, 0, 0, 0x800, 1, 2, 5, 1).unwrap();
            current_source(&mut r, src, 0);
            record(cmd, 2, "probe-cancelled", r, false, 0, set)
        });
        let mut g = STATE.lock();
        let s = g.as_ref().unwrap();
        assert_eq!(
            s.pending, 0,
            "RED: deferred batch dropped its diagnostic readback"
        );
        assert_eq!(
            s.discarded, 1,
            "a cancelled batch is unmeasured, not permanently pending"
        );
        assert_eq!(s.skipped, 1);
        assert_eq!(s.rows.len(), 1);
        assert_eq!(s.rows[0]["differing_bytes"], 64);
        assert_eq!(s.rows[0]["reader"]["program"], "0x800");
        assert_eq!(s.rows[0]["last_gpu_writer_recorded"]["program"], "0x700");
        let s = g.take().unwrap();
        drop(g);
        CAPTURING.store(false, Ordering::Release);
        TARGET.store(u64::MAX, Ordering::Release);
        CPU_ON.store(false, Ordering::Release);
        hal::destroy_query_pool(s.pool);
        hal::free_buffer(src, sm);
        hal::free_buffer(copy, cm);
    }
}
