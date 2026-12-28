//! Opt-in, completion-driven samples of a content-selected skinning writer.
//! The interpreter selects addresses only; all reported input/output bytes come from GPU copies.
//! Changed selection inputs invalidate the selection, rather than exonerating the inputs.
use super::*;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{OnceLock, atomic::AtomicBool};
use crate::gpu::hal::AsRaw;

const SLOT_BYTES: u64 = 16384;
const SLOTS: usize = 2048;
const MAX_REPORTS: usize = 40;
static STOP: AtomicBool = AtomicBool::new(false);
static IDS: AtomicU64 = AtomicU64::new(0);

fn selector() -> Option<u64> {
    static HASH: OnceLock<Option<u64>> = OnceLock::new();
    *HASH.get_or_init(|| std::env::var("DS_SKIN_WATCH").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).filter(|&v| v != 0))
}
pub(super) fn missed(error: &str) {
    static MISSES: AtomicU64 = AtomicU64::new(0);
    let n = MISSES.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() { crate::warn!("skin watch: {n} launches not sampled (latest: {error}); no claim of complete coverage"); }
}
pub(super) fn wanted(addr: u64) -> bool {
    !STOP.load(Ordering::Acquire) && selector().is_some_and(|h| super::super::emucheck::starts_with_code(addr, &[h]))
}

/// CPU address selection is bounded to the first wave and never writes guest memory.
#[derive(Default)]
struct Select {
    reads: BTreeMap<u64, u32>,
    writes: BTreeMap<u64, u8>,
    bad: bool,
}
impl rdna::emu::Env for Select {
    fn read(&mut self, a: u64, out: &mut [u8]) -> bool {
        if self.reads.len() >= SLOT_BYTES as usize / 8 || !super::super::cp::guest_readable(a & !3, ((a & 3) + out.len() as u64).next_multiple_of(4)) {
            self.bad = true; out.fill(0); return false;
        }
        for (i, v) in out.iter_mut().enumerate() {
            let at = a + i as u64;
            let word = unsafe { std::ptr::read_volatile(::platform::guestspace::host(at & !3) as *const u32) };
            if self.reads.insert(at & !3, word).is_some_and(|old| old != word) { self.bad = true; }
            *v = self.writes.get(&at).copied().unwrap_or((word >> (8 * (at & 3))) as u8);
        }
        true
    }
    fn write(&mut self, a: u64, bytes: &[u8]) { for (i, &v) in bytes.iter().enumerate() { self.writes.insert(a + i as u64, v); } }
    fn texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32) -> Option<[u32; 4]> { self.bad = true; None }
    fn store_texel(&mut self, _: &[u32; 8], _: u32, _: u32, _: u32, _: u32, _: [u32; 4]) { self.bad = true; }
}

struct Ring { buffer: hal::Buffer, _memory: hal::Memory, ptr: usize, free: Vec<usize> }
static RING: OnceLock<Result<Mutex<Ring>, String>> = OnceLock::new();
fn ring() -> Result<&'static Mutex<Ring>, String> {
    RING.get_or_init(|| hal::host_buffer(SLOT_BYTES * SLOTS as u64, hal::BufUsage::TRANSFER_DST).map(|(buffer, memory, ptr)| {
        Mutex::new(Ring { buffer, _memory: memory, ptr: ptr as usize, free: (0..SLOTS).rev().collect() })
    })).as_ref().map_err(Clone::clone)
}
struct Lease(usize);
impl Drop for Lease { fn drop(&mut self) { if let Ok(r) = ring() { r.lock().free.push(self.0); } } }
#[derive(Clone)]
struct Sample { address: u64, offset: u64, size: u64, role: &'static str, bound: bool }
struct Copy { source: hal::Buffer, at: u64, sample: Sample }

pub(super) struct Probe {
    lease: Option<Lease>, copies: Vec<Copy>, expected: BTreeMap<u64, u32>, bytes: u64,
    id: u64, flip: u64, program: u64, batch: u64, command: u64, queue: String,
    field: u32, count: u32, task: u64, selection_lanes: u32, cpu_sample: Option<Vec<u8>>, user: Vec<u32>, sgpr: Vec<u32>, float_positions: bool,
}

/// Finds the actual bound buffer first. Otherwise samples an already-existing mirror/import:
/// that fallback is labelled, and is not claimed to be the shader's bound storage.
fn source(p: &Prepared, bound: &Bound, a: u64, n: u64) -> Option<(hal::Buffer, u64, bool)> {
    // Includes address-mode resources: bind_stage saves the actual placement before converting
    // it into a device address. No lookup of a different import over the same guest bytes.
    for &(base, bytes, info, bias) in &bound.skin_buffers {
        if info.buffer == hal::Buffer::default() || a < base || a.checked_add(n)? > base.checked_add(bytes)? { continue; }
        let offset = bias.checked_add(a - base)?;
        if offset.checked_add(n)? <= info.range { return Some((info.buffer, info.offset + offset, true)); }
    }
    let res_info = rdna::translate::res_info_offset(&p.tr.plan) as usize;
    for b in &p.tr.out.bindings {
        let BindingKind::Buffer(i) = b.kind else { continue };
        let Some(Resolved::Buffer(v)) = p.resources.get(i) else { continue };
        if a < v.base || a.checked_add(n)? > v.base.checked_add(v.extent())? { continue; }
        let Some(info) = bound.bufs.iter().find(|(k, _)| *k == b.binding).map(|(_, v)| v) else { continue };
        if info.buffer == hal::Buffer::default() { continue; }
        let skip = *p.sgpr_data.get(res_info + RES_INFO_DWORDS as usize * i)? as u64;
        let delta = skip.checked_add(a - v.base)?;
        if delta.checked_add(n)? <= info.range { return Some((info.buffer, info.offset + delta, true)); }
    }
    if super::super::resident::holds_range(a, n) {
        if let Some((b, _)) = super::super::resident::mirror_buffer() { return Some((b, super::super::resident::mirror_at(a), false)); }
    }
    spans_read().iter().find(|s| s.valid && s.start <= a && a.checked_add(n).is_some_and(|e| e <= s.end)).map(|s| (s.buffer, a - s.start, false))
}

fn u32_at(a: u64) -> Option<u32> {
    (a & 3 == 0 && super::super::cp::guest_readable(a, 4)).then(|| unsafe { std::ptr::read_volatile(::platform::guestspace::host(a) as *const u32) })
}
fn ptr_at(a: u64) -> Option<u64> { Some(u32_at(a)? as u64 | (u32_at(a + 4)? as u64) << 32) }

impl Probe {
    fn add(&mut self, p: &Prepared, bound: &Bound, a: u64, n: u64, role: &'static str) -> Result<(), String> {
        if a & 3 != 0 || n & 3 != 0 || n == 0 || self.bytes + n > SLOT_BYTES { return Err("sample alignment/budget".into()); }
        let (source, at, exact) = source(p, bound, a, n).ok_or_else(|| format!("no existing GPU storage for {a:#x}+{n:#x}"))?;
        self.copies.push(Copy { source, at, sample: Sample { address: a, offset: self.bytes, size: n, role, bound: exact } });
        self.bytes += n; Ok(())
    }
}

pub(super) fn prepare(e: &Exec, cp: &Cp, p: &Prepared, bound: &Bound, initiator: u32, sgpr_ring: hal::Buffer, sgpr_at: u64) -> Result<Probe, String> {
    let user = p.user.words().to_vec();
    if user.len() < 6 { return Err("fewer than six roots".into()); }
    let params = user[4] as u64 | (user[5] as u64) << 32;
    let task = ptr_at(params + 0x70).ok_or("unmapped task pointer")?;
    let field = u32_at(task + 0x34).ok_or("unmapped output selector")?;
    let count = u32_at(task + 0x38).ok_or("unmapped vertex count")?;
    if count == 0 { return Err("zero vertices".into()); }
    let (code, _) = shaders::program(p.addr)?;
    // This selected family has independent per-vertex lanes. A prefix keeps the original vertex IDs;
    // no title dispatch is replaced or run with a different size.
    let mut launch = rdna::emu::Launch { wave64: initiator & (1 << 15) == 0, local_size: [4, 1, 1],
        rsrc2: cp.reg(Space::Sh, 0x213), user: user.clone(), group: [0; 3], threads: [0; 3],
        lds_bytes: 0, code_base: p.addr, float_mode: cp.reg(Space::Sh, 0x212) >> 12 & 255, probe: None };
    let mut selected;
    let mut selection_lanes = 4;
    loop {
        selected = Select::default();
        launch.local_size[0] = selection_lanes;
        rdna::emu::Group::new(&code, &mut selected, launch.clone()).run(100_000).map_err(|v| format!("address selection: {v}"))?;
        if selected.bad { return Err("unstable/unmapped address selection".into()); }
        let reads_palette = matches!(p.resources.get(8), Some(Resolved::Buffer(v)) if selected.reads.keys().any(|&a| a >= v.base && a < v.base + v.extent()));
        if reads_palette || selection_lanes == 32 { break; }
        selection_lanes *= 2;
    }
    // Preserve the pointer/selector/count even if an unsupported CPU branch did not consume them.
    for a in [params + 0x70, params + 0x74, task + 0x34, task + 0x38] {
        selected.reads.insert(a, u32_at(a).ok_or("unmapped selection guard")?);
    }
    for offset in (0..0x50).step_by(4) {
        selected.reads.insert(task + offset, u32_at(task + offset).ok_or("unmapped task sample")?);
    }
    let lease = Lease(ring()?.lock().free.pop().ok_or("ring full; no sample overwritten")?);
    let mut probe = Probe { lease: Some(lease), copies: Vec::new(), expected: selected.reads, bytes: 0,
        id: IDS.fetch_add(1, Ordering::Relaxed), flip: super::super::capture::flips(), program: p.addr,
        batch: e.batch_count, command: e.cmd().as_raw(), queue: e.name.clone(), field, count, task, selection_lanes, cpu_sample: None, user, sgpr: p.sgpr_data.clone(), float_positions: field & 0x2000_0000 != 0 };
    // Coalesce adjacent dwords, not gaps: selected reads and explicit task selection guards.
    let addresses: Vec<_> = probe.expected.keys().copied().collect();
    let mut at = 0;
    while at < addresses.len() {
        let begin = addresses[at]; let mut end = begin + 4; at += 1;
        while at < addresses.len() && addresses[at] == end { end += 4; at += 1; }
        let role = if begin >= task && end <= task + 0x50 { "task" }
            else if matches!(p.resources.get(8), Some(Resolved::Buffer(v)) if begin >= v.base && end <= v.base + v.extent()) { "palette" }
            else { "input" };
        probe.add(p, bound, begin, end - begin, role)?;
    }
    let sgpr_bytes = 4 * p.sgpr_data.len() as u64;
    if probe.bytes + sgpr_bytes > SLOT_BYTES { return Err("launch constants exceed ring sample budget".into()); }
    probe.copies.push(Copy { source: sgpr_ring, at: sgpr_at, sample: Sample { address: 0, offset: probe.bytes, size: sgpr_bytes, role: "launch-sgpr", bound: true } });
    probe.bytes += sgpr_bytes;
    let slot = ((field >> 30) & 1) as usize;
    let Some(Resolved::Buffer(output)) = p.resources.get(slot) else { return Err("output slot is not a resolved buffer".into()) };
    let (a, bytes) = output_range(field, count, output.base);
    probe.cpu_sample = (a..a + bytes).map(|at| selected.writes.get(&at).copied()).collect();
    probe.add(p, bound, a, bytes, "output")?;
    // Leading sentinel vertices need no matrices. Also retain the first four non-sentinel
    // vertices discovered in this first wave, while always keeping the literal first four above.
    if probe.float_positions {
        let used: Vec<_> = (4..selection_lanes.min(count)).filter(|&i| {
            let at = a + 12 * i as u64;
            let words: Option<Vec<_>> = (at..at + 12).map(|v| selected.writes.get(&v).copied()).collect();
            words.is_some_and(|b| b.iter().any(|&v| v != 255))
        }).take(4).collect();
        for i in used { probe.add(p, bound, a + i as u64 * 12, 12, "output-used")?; }
    }

    Ok(probe)
}

fn output_range(field: u32, count: u32, base: u64) -> (u64, u64) {
    (base + ((field as u64 * 16) & 0x0fff_fff0) + 32, count.min(4) as u64 * if field & 0x2000_0000 != 0 { 12 } else { 8 })
}

// Vulkan buffer barriers cover the sampled ranges only. No queue submission or CPU wait.
fn copy(cmd: hal::CmdBuffer, probe: &Probe, output: bool) {
    let c = ctx(); let dst = ring().unwrap().lock().buffer;
    let copies: Vec<_> = probe.copies.iter().filter(|v| (v.sample.role.starts_with("output")) == output).collect();
    let before: Vec<_> = copies.iter().map(|v| vk::BufferMemoryBarrier::default().buffer(v.source)
        .offset(v.at).size(v.sample.size).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)).collect();
    unsafe { c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &before, &[]); }
    for v in &copies { hal::Cmd::raw(cmd).copy_buffer(v.source, dst, &[hal::BufferCopy {
        src_offset: v.at, dst_offset: probe.lease.as_ref().unwrap().0 as u64 * SLOT_BYTES + v.sample.offset, size: v.sample.size }]); }
    let after: Vec<_> = copies.iter().map(|v| vk::BufferMemoryBarrier::default().buffer(v.source)
        .offset(v.at).size(v.sample.size).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .src_access_mask(vk::AccessFlags::TRANSFER_READ).dst_access_mask(vk::AccessFlags::MEMORY_WRITE)).collect();
    let host = [vk::BufferMemoryBarrier::default().buffer(dst).offset(probe.lease.as_ref().unwrap().0 as u64 * SLOT_BYTES).size(probe.bytes)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
    unsafe {
        c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &after, &[]);
        if output { c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[], &host, &[]); }
    }
}
pub(super) fn before(e: &Exec, probe: &Probe) { copy(e.cmd(), probe, false); }
pub(super) fn after(e: &mut Exec, probe: Probe) {
    copy(e.cmd(), &probe, true);
    // Actions run after this batch's ordinary completion, including deferred executors.
    e.actions.push(Box::new(move || complete(probe)));
}

struct Completed { probe: Probe, bytes: Vec<u8>, changed: usize, changed_sgpr: usize, nan: bool }
#[derive(Default)]
struct Reports { batches: HashMap<(String, u64, u64), VecDeque<Completed>>, triggered: Option<(String, u64, u64)>, reported: usize }
static REPORTS: Mutex<Option<Reports>> = Mutex::new(None);
fn canonical_nan(bytes: &[u8], float_positions: bool) -> bool {
    float_positions && bytes.chunks_exact(4).any(|w| u32::from_le_bytes(w.try_into().unwrap()) == 0xffc0_0000)
}
fn complete(mut probe: Probe) {
    let ptr = ring().unwrap().lock().ptr + probe.lease.as_ref().unwrap().0 * SLOT_BYTES as usize;
    // The completion action owns the lease, so it cannot be recycled while these bytes are read.
    let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, probe.bytes as usize) }.to_vec();
    drop(probe.lease.take());
    let mut changed = 0; let mut changed_sgpr = 0; let mut nan = false;
    for s in probe.copies.iter().map(|v| &v.sample) {
        let b = &bytes[s.offset as usize..(s.offset + s.size) as usize];
        if s.role.starts_with("output") { nan |= canonical_nan(b, probe.float_positions); }
        else if s.role == "launch-sgpr" {
            changed_sgpr += b.chunks_exact(4).enumerate().filter(|(i, w)| probe.sgpr.get(*i).copied() != Some(u32::from_le_bytes((*w).try_into().unwrap()))).count();
        } else { for (k, w) in b.chunks_exact(4).enumerate() {
            changed += usize::from(probe.expected.get(&(s.address + k as u64 * 4)).copied() != Some(u32::from_le_bytes(w.try_into().unwrap())));
        } }
    }
    if probe.id == 0 || (probe.id + 1).is_power_of_two() {
        crate::info!("skin watch completed launch={} flip={} queue={} bytes={} selection_changed={} sgpr_changed={} output_nan={}",
            probe.id, probe.flip, probe.queue, probe.bytes, changed, changed_sgpr, nan);
    }
    let key = (probe.queue.clone(), probe.batch, probe.command);
    let mut lock = REPORTS.lock(); let r = lock.get_or_insert_with(Default::default);
    // Completed batches from this queue give way; never retain an unbounded history.
    r.batches.retain(|(queue, batch, command), _| queue != &key.0 || (*batch, *command) == (key.1, key.2));
    let list = r.batches.entry(key.clone()).or_default();
    list.push_back(Completed { probe, bytes, changed, changed_sgpr, nan });
    if list.len() > MAX_REPORTS { list.pop_front(); }
    if nan && r.triggered.is_none() {
        r.triggered = Some(key.clone()); STOP.store(true, Ordering::Release);
        crate::warn!("skin watch TRIGGER queue {} batch {}: canonical ffc00000 output; first four plus used first-wave vertices; no added CPU wait", key.0, key.1);
    }
    if r.triggered.as_ref() == Some(&key) {
        let list = r.batches.remove(&key).unwrap_or_default();
        for entry in list { if r.reported < MAX_REPORTS { report(&entry); r.reported += 1; } }
    }
}
fn report(e: &Completed) {
    let p = &e.probe;
    let mut text = format!("command={:#x} queue={} batch={} launch={} flip={} cs={:#x} task={:#x} field={:#x} vertices={} NaN={} changed_selection_words={}\nuser={:08x?}\nsgpr={:08x?}\n", p.command, p.queue, p.batch, p.id, p.flip, p.program, p.task, p.field, p.count, e.nan, e.changed, p.user, p.sgpr);
    text.push_str(&format!("changed_sgpr_words={} selection_lanes={}\n", e.changed_sgpr, p.selection_lanes));
    if let Some(bytes) = &p.cpu_sample {
        let words: Vec<_> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        text.push_str(&format!("CPU first-four output at recording={words:08x?}; this is a prediction, not GPU data\n"));
    }
    for copy in &p.copies {
        let s = &copy.sample;
        text.push_str(&format!("buffer={:#x} source_offset={:#x}\n", copy.source.as_raw(), copy.at));
        let b = &e.bytes[s.offset as usize..(s.offset + s.size) as usize];
        let words: Vec<_> = b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        if s.role == "launch-sgpr" { text.push_str(&format!("launch-sgpr GPU ring words={words:08x?}\n")); continue; }
        text.push_str(&format!("{} {:#x}+{:#x} actual_bound={} gpu={:08x?}\nwrite_history={}\ncpu_write_history={:?}\n", s.role, s.address, s.size, s.bound, words,
            super::super::writehist::near(s.address, s.size), super::super::replay::recent_writes_near(s.address, s.size)));
    }
    text.push_str("Unchanged selection and SGPR words are necessary checks for the CPU-chosen addresses, not proof that every input was good. Inputs are partial: finite samples do not prove every skinning input finite. Unbound samples are labelled; indirect global stores are absent from write_history. Histories are queried at completion and may include later-recorded work; they are not GPU dependency proof.\n");
    if let Some(dir) = crate::run_dir() { let path = dir.join(format!("skin-watch-{:06}.txt", p.id)); if let Err(v) = std::fs::write(&path, &text) { crate::warn!("skin watch: write {}: {v}", path.display()); } }
    crate::info!("skin watch report launch={} flip={} queue={} batch={} cs={:#x} output_nan={} changed_selection_words={} bytes={}", p.id, p.flip, p.queue, p.batch, p.program, e.nan, e.changed, e.bytes.len());
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires Vulkan; run alone under the GPU turn lock"]
    fn gpu_samples_before_and_after_the_write_keep_their_slot_until_completion() {
        crate::hle::kernel::time::init();
        crate::gpu::vk::init().unwrap();
        let (source, memory, mapped) = hal::host_buffer(64, hal::BufUsage::TRANSFER_SRC | hal::BufUsage::TRANSFER_DST).unwrap();
        unsafe { std::slice::from_raw_parts_mut(mapped as *mut u32, 16).fill(0x3f80_0000); }
        let available = ring().unwrap().lock().free.len();
        let lease = Lease(ring().unwrap().lock().free.pop().unwrap());
        let slot = lease.0;
        let probe = Probe { lease: Some(lease), copies: vec![
            Copy { source, at: 0, sample: Sample { address: 0x1000, offset: 0, size: 16, role: "palette", bound: true } },
            Copy { source, at: 16, sample: Sample { address: 0x2000, offset: 16, size: 48, role: "output", bound: true } },
        ], expected: (0..4).map(|k| (0x1000 + 4*k, 0x3f80_0000)).collect(), bytes: 64,
            id: 0, flip: 0, program: 0, batch: 0, command: 0, queue: "card-copy-test".into(),
            field: 0x6000_0000, count: 4, task: 0, selection_lanes: 4, cpu_sample: None, user: Vec::new(), sgpr: Vec::new(), float_positions: true };
        crate::gpu::images::with(|im| im.one_shot(|cmd| {
            copy(cmd, &probe, false);
            hal::Cmd::raw(cmd).fill_buffer(source, 16, 48, 0xffc0_0000);
            copy(cmd, &probe, true);
        }));
        assert_eq!(ring().unwrap().lock().free.len(), available - 1, "GPU completion alone cannot recycle a slot before its callback reads it");
        let at = ring().unwrap().lock().ptr + slot * SLOT_BYTES as usize;
        let words = unsafe { std::slice::from_raw_parts(at as *const u32, 16) };
        assert!(words[..4].iter().all(|&w| w == 0x3f80_0000));
        assert!(words[4..].iter().all(|&w| w == 0xffc0_0000));
        complete(probe);
        assert_eq!(ring().unwrap().lock().free.len(), available);
        let reports = REPORTS.lock(); let reports = reports.as_ref().unwrap();
        assert_eq!(reports.reported, 1); assert!(reports.triggered.is_some());
        hal::free_buffer(source, memory);
    }
    #[test]
    fn retained_leg_selectors_name_the_observed_first_xyz() {
        assert_eq!(output_range(0x6105_8685, 4107, 0x120c_280000), (0x120c_806870, 48));
        assert_eq!(output_range(0x6102_77f4, 4107, 0x120c_280000), (0x120c_4f7f60, 48));
        assert_eq!(output_range(0x4100_0000, 2, 0x120c_280000), (0x120c_280020, 16));
    }
    #[test]
    fn canonical_output_nan_excludes_sentinels_and_packed_words() {
        assert!(!canonical_nan(&[255; 48], true));
        let mut b = [0; 48]; b[20..24].copy_from_slice(&0xffc0_0000u32.to_le_bytes());
        assert!(canonical_nan(&b, true)); assert!(!canonical_nan(&b, false));
        assert!(!canonical_nan(&0x7fc0_0000u32.to_le_bytes(), true));
    }
}
