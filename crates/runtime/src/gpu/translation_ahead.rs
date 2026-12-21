//! Bounded translation from shader stage specs recorded on previous uses.
//!
//! A register or object gives a program address, not the descriptor-derived
//! specialization. Only owned code and a recorded exact spec reach the translator.
//! Normal preparation still resolves every descriptor and selects its exact key.

use super::shaders::{self, Translated};
use crate::mem;
use parking_lot::Mutex;
use rdna::translate::{Spec, Stage};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const MAX_REFERENCES: usize = 8192;
const MAX_PENDING: usize = 8;
const MAX_GRAPHICS_PENDING: usize = MAX_PENDING / 2;
const MAX_CODE_WORDS: usize = 64 * 1024;
const MIN_COMPUTE_WORDS: usize = 4096;
const MIN_GRAPHICS_WORDS: usize = 1024;
const MAX_READY_BYTES: usize = 32 << 20;
const MAX_READY: usize = 16;
const MAX_GRAPHICS_BYTES: usize = 8 << 20;
const MAX_GRAPHICS_READY: usize = 4;
const RETRY: Duration = Duration::from_secs(2);
const MAX_AGE: Duration = Duration::from_secs(30);

/// 0 off, 1 first-reference and actual-use metrics, 2 also translate.
pub(super) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let requested = std::env::var("DS_TRANSLATE_AHEAD").ok().and_then(|v| v.parse::<u8>().ok()).unwrap_or(0).min(2);
        if requested == 2 && (super::trcache::verify() || std::env::var("DS_TRANSLATE_STATS").ok().as_deref() == Some("2")) {
            1
        } else {
            requested
        }
    })
}

pub(super) fn graphics() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    mode() != 0 && *ENABLED.get_or_init(|| std::env::var("DS_TRANSLATE_AHEAD_GFX").ok().as_deref() == Some("1"))
}

pub(super) fn enabled(stage: Stage) -> bool {
    if stage == Stage::Compute { mode() != 0 } else { graphics() }
}

fn min_words(stage: Stage) -> usize {
    if stage == Stage::Compute { MIN_COMPUTE_WORDS } else { MIN_GRAPHICS_WORDS }
}

type Program = (u64, Stage);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Source {
    Object,
    Registers,
    Scan,
    Decoded,
}

#[derive(Clone, Copy)]
struct Candidate {
    addr: u64,
    stage: Stage,
    registration: Option<u64>,
    repage: u64,
    since: Instant,
}

struct Reference {
    first: Candidate,
    last: Option<(Source, Instant)>,
    checked: bool,
    owned_hash: Option<u64>,
}

struct Job {
    candidate: Candidate,
    owned: Option<(u64, Arc<Vec<rdna::Inst>>)>,
}

type Key = (u64, u64);

struct Ready {
    key: Key,
    tr: Arc<Translated>,
    cost: Duration,
    since: Instant,
    finished: Instant,
}

#[derive(Default)]
struct State {
    references: HashMap<Program, Reference>,
    pending: VecDeque<Job>,
    running: bool,
    ready: VecDeque<Ready>,
    bytes: usize,
    high_bytes: usize,
    seen_code: std::collections::HashSet<Program>,
    seen_spec: std::collections::HashSet<Key>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static COUNTS: [AtomicU64; 22] = [const { AtomicU64::new(0) }; 22];
const OBJECT: usize = 0;
const PGM: usize = 1;
const QUEUED: usize = 2;
const DROPPED: usize = 3;
const STALE: usize = 4;
const SNAPSHOTS: usize = 5;
const UNKNOWN: usize = 6;
const MADE: usize = 7;
const USED: usize = 8;
const EVICTED: usize = 9;
const NEW_CODE: usize = 10;
const NEW_SPEC: usize = 11;
const WORK_NS: usize = 12;
const WAIT_NS: usize = 13;
const SCAN: usize = 14;
const DECODED: usize = 15;
const RECORDED_SPEC: usize = 16;
const OVERLAP_NS: usize = 17;
const INELIGIBLE: usize = 18;
const GRAPHICS_MADE: usize = 19;
const GRAPHICS_USED: usize = 20;
const GRAPHICS_MISS: usize = 21;

fn add(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Ordering::Relaxed);
}

pub(crate) fn reference(addr: u64, stage: Stage, source: Source) {
    enqueue(addr, stage, source, None);
}

/// The normal preparation already owns this decoded program. It can
/// warm other recorded variants without taking a new guest memory snapshot,
/// including code originally uploaded into mutable mappings.
pub(super) fn decoded(addr: u64, stage: Stage, hash: u64, insts: &Arc<Vec<rdna::Inst>>) {
    const MAX_OWNED_INSTS: usize = (2 << 20) / std::mem::size_of::<rdna::Inst>();
    if !(min_words(stage) / 2..=MAX_OWNED_INSTS).contains(&insts.len()) {
        return;
    }
    enqueue(addr, stage, Source::Decoded, Some((hash, insts)));
}

#[derive(Clone, Copy)]
struct Recent {
    addr: u64,
    stage: Stage,
    registrations: u64,
    repage: u64,
    source: Source,
    owned: Option<u64>,
    when: Instant,
}

thread_local! {
    static RECENT: std::cell::RefCell<[Option<Recent>; 64]> = const { std::cell::RefCell::new([None; 64]) };
}

fn enqueue(addr: u64, stage: Stage, source: Source, owned: Option<(u64, &Arc<Vec<rdna::Inst>>)>) {
    let mode = mode();
    if !enabled(stage) || addr & 0xff != 0 || !super::cp::valid(addr, 4) {
        return;
    }
    let registrations = crate::hle::libs::agc::shader_registrations();
    let repage = mem::repage_seq();
    let now = Instant::now();
    let owned_hash = owned.map(|(hash, _)| hash);
    let index = (((addr >> 8) ^ (addr >> 17)) & 63) as usize;
    if RECENT.with(|m| m.borrow()[index].is_some_and(|r| {
        r.addr == addr && r.stage == stage && r.registrations == registrations && r.repage == repage
            && r.source >= source && r.owned == owned_hash && now.duration_since(r.when) < RETRY
    })) {
        return;
    }
    let registration = crate::hle::libs::agc::shader_registration(addr);
    let Some(mut g) = STATE.try_lock() else { return };
    RECENT.with(|m| m.borrow_mut()[index] = Some(Recent { addr, stage, registrations, repage, source, owned: owned_hash, when: now }));
    let c = Candidate { addr, stage, registration, repage, since: now };
    let program = (addr, stage);
    let wake = {
        let s = g.get_or_insert_with(State::default);
        if s.references.len() == MAX_REFERENCES && !s.references.contains_key(&program) {
            if let Some(old) = s.references.keys().next().copied() {
                s.references.remove(&old);
            }
        }
        let r = s.references.entry(program).or_insert(Reference { first: c, last: None, checked: false, owned_hash: None });
        if r.first.registration != registration || r.first.repage != repage && mem::repaged_since(addr, addr + 4, r.first.repage) {
            *r = Reference { first: c, last: None, checked: false, owned_hash: None };
        }
        if let Some((hash, _)) = owned {
            if r.owned_hash == Some(hash) {
                return;
            }
            r.owned_hash = Some(hash);
            if s.seen_code.len() < MAX_REFERENCES {
                s.seen_code.insert((hash, stage));
            }
        } else if r.checked || r.owned_hash.is_some() || r.last.is_some_and(|(prior, t)| prior >= source && (mode == 1 || now.duration_since(t) < RETRY)) {
            return;
        }
        r.last = Some((source, now));
        add(match source { Source::Object => OBJECT, Source::Registers => PGM, Source::Scan => SCAN, Source::Decoded => DECODED }, 1);
        if mode < 2 {
            return;
        }
        let job = Job { candidate: c, owned: owned.map(|(hash, insts)| (hash, insts.clone())) };
        if !s.queue(job, source) {
            return;
        }
        add(QUEUED, 1);
        if s.running {
            false
        } else {
            s.running = true;
            true
        }
    };
    drop(g);
    if wake {
        super::compile::submit_translation_ahead();
    }
}

pub(super) fn worker_unavailable() {
    if let Some(s) = STATE.lock().as_mut() {
        add(DROPPED, s.pending.len() as u64);
        s.pending.clear();
        s.running = false;
    }
}

struct Running;

impl Drop for Running {
    fn drop(&mut self) {
        let wake = {
            let mut g = STATE.lock();
            let s = g.get_or_insert_with(State::default);
            s.running = !s.pending.is_empty() && !super::shutting_down();
            s.running
        };
        if wake {
            super::compile::submit_translation_ahead();
        }
    }
}

pub(super) fn run() {
    let _running = Running;
    let job = STATE.lock().as_mut().and_then(|s| s.pending.pop_front());
    let Some(Job { candidate: c, owned }) = job else { return };
    if super::shutting_down() || c.since.elapsed() > MAX_AGE {
        add(STALE, 1);
        return;
    }
    // Reclaimable page-cache memory is available to the worker on Linux.
    if super::precompile::available_host_kib().is_some_and(|kib| kib < 2 << 20) {
        add(DROPPED, 1);
        return;
    }
    let t = Instant::now();
    let (hash, insts) = match owned {
        Some(owned) => owned,
        None => {
            let words = match snapshot(c) {
                Snapshot::Words(words) => {
                    mark_checked(c);
                    add(SNAPSHOTS, 1);
                    words
                }
                Snapshot::Ineligible => {
                    mark_checked(c);
                    add(INELIGIBLE, 1);
                    return;
                }
                Snapshot::Busy => {
                    add(STALE, 1);
                    return;
                }
            };
            let Ok(insts) = rdna::decode_program(&words) else { return };
            let Some(last) = insts.last() else { return };
            let n = (last.pc / 4 + u32::from(last.len)) as usize;
            let Some(code) = words.get(..n) else { return };
            if n < min_words(c.stage) {
                return;
            }
            (shaders::hash_words(code), Arc::new(insts))
        }
    };
    let bytes = insts.last().map_or(0, |i| (u64::from(i.pc) / 4 + u64::from(i.len)) * 4);
    let specs = super::precompile::translation_ahead_specs(hash, c.stage);
    if specs.is_empty() {
        add(UNKNOWN, 1);
        return;
    }
    // The latest records often already have stored output. Spend the two
    // attempts on missing variants, including an older recorded shape.
    let missing = specs.into_iter().filter(|s| shaders::needs_translation_ahead(hash, s)).take(2);
    for (i, spec) in missing.enumerate() {
        if i > 0 && super::compile::foreground_pending() {
            break;
        }
        if !still_current(c, bytes) || c.since.elapsed() > MAX_AGE || super::shutting_down() {
            add(STALE, 1);
            break;
        }
        if shaders::translate_ahead(c.addr, hash, &insts, spec, c.since, || still_current(c, bytes)).is_some() {
            add(MADE, 1);
            if c.stage != Stage::Compute {
                add(GRAPHICS_MADE, 1);
            }
        }
    }
    add(WORK_NS, t.elapsed().as_nanos() as u64);
}

fn still_current(c: Candidate, bytes: u64) -> bool {
    !mem::repaged_since(c.addr, c.addr + bytes, c.repage)
        && crate::hle::libs::agc::shader_registration(c.addr) == c.registration
}

fn mark_checked(c: Candidate) {
    if let Some(r) = STATE.lock().as_mut().and_then(|s| s.references.get_mut(&(c.addr, c.stage))) {
        if r.first.registration == c.registration && r.first.repage <= c.repage {
            r.checked = true;
        }
    }
}

enum Snapshot {
    Words(Vec<u32>),
    Ineligible,
    Busy,
}

/// Copy only read-only modules with no writable guest alias. The mapping guard
/// keeps protection and backing stable. Already decoded code comes from the
/// normal preparation path and can also describe a mutable mapping.
fn snapshot(c: Candidate) -> Snapshot {
    let registered = crate::hle::libs::agc::shader_code_size(c.addr);
    let bound = registered.unwrap_or(MAX_CODE_WORDS * 4).min(MAX_CODE_WORDS * 4);
    if crate::hle::libs::agc::shader_registration(c.addr) != c.registration
        || super::exec::pending_writes(c.addr, bound as u64).is_some()
        || super::backend::pending_raw_write(c.addr, bound as u64)
    {
        return Snapshot::Busy;
    }
    let Some(mapping) = mem::try_mapping_read() else { return Snapshot::Busy };
    let Some(vma) = mapping.find(c.addr) else { return Snapshot::Busy };
    let n = bound.min((vma.end() - c.addr) as usize);
    if !eligible(vma, n, c.stage)
        || mapping.phys_run(c.addr, n as u64).is_some() && !mapping.has_unique_section_backing(c.addr, n as u64)
    {
        return Snapshot::Ineligible;
    }
    if mem::repaged_since(c.addr, c.addr + n as u64, c.repage)
        || super::resident::gpu_protected_or_dirty(c.addr, n as u64)
    {
        return Snapshot::Busy;
    }
    // SAFETY: program addresses are aligned. The entire copy is within the
    // host-readable read-only module view held by MappingRead, with no alias.
    let words = unsafe { std::slice::from_raw_parts(c.addr as *const u32, n / 4) }.to_vec();
    drop(mapping);
    if !still_current(c, n as u64) || super::exec::pending_writes(c.addr, n as u64).is_some()
        || super::backend::pending_raw_write(c.addr, n as u64)
        || super::resident::gpu_protected_or_dirty(c.addr, n as u64)
    {
        return Snapshot::Busy;
    }
    Snapshot::Words(words)
}

fn eligible(vma: &mem::Vma, bytes: usize, stage: Stage) -> bool {
    bytes >= min_words(stage) * 4
        && vma.kind == mem::VmaKind::Module
        && vma.prot & mem::PROT_CPU_READ != 0
        && vma.prot & (mem::PROT_CPU_WRITE | mem::PROT_GPU_WRITE) == 0
}

impl State {
    fn forget_owned(&mut self, job: &Job) {
        if let Some((hash, _)) = job.owned {
            let c = job.candidate;
            if let Some(r) = self.references.get_mut(&(c.addr, c.stage)) {
                if r.owned_hash == Some(hash) {
                    r.owned_hash = None;
                }
            }
        }
    }

    fn queue(&mut self, job: Job, source: Source) -> bool {
        let c = job.candidate;
        let graphics = c.stage != Stage::Compute;
        if let Some(i) = self.pending.iter().position(|j| j.candidate.addr == c.addr && j.candidate.stage == c.stage) {
            self.pending.remove(i);
        } else {
            let full = self.pending.len() >= MAX_PENDING;
            let graphics_full = self.pending.iter().filter(|j| j.candidate.stage != Stage::Compute).count() >= MAX_GRAPHICS_PENDING;
            if full || graphics && graphics_full {
                let victim = if graphics {
                    None
                } else {
                    self.pending.iter().rposition(|j| j.candidate.stage != Stage::Compute)
                        .or_else(|| (source != Source::Object).then(|| self.pending.len() - 1))
                };
                let Some(victim) = victim.and_then(|i| self.pending.remove(i)) else {
                    self.forget_owned(&job);
                    add(DROPPED, 1);
                    return false;
                };
                self.forget_owned(&victim);
                add(DROPPED, 1);
            }
        }
        if graphics {
            self.pending.push_back(job);
        } else if source == Source::Object {
            let i = self.pending.iter().position(|j| j.candidate.stage != Stage::Compute).unwrap_or(self.pending.len());
            self.pending.insert(i, job);
        } else {
            self.pending.push_front(job);
        }
        true
    }

    fn push_ready(&mut self, entry: Ready) {
        let bytes = entry.tr.spirv_len().saturating_mul(4);
        let graphics = entry.tr.spec.stage != Stage::Compute;
        if bytes > if graphics { MAX_GRAPHICS_BYTES } else { MAX_READY_BYTES } {
            add(DROPPED, 1);
            return;
        }
        loop {
            let over_total = self.bytes > MAX_READY_BYTES - bytes || self.ready.len() >= MAX_READY;
            let index = if graphics {
                let mut graphic = self.ready.iter().enumerate().filter(|(_, r)| r.tr.spec.stage != Stage::Compute);
                let first = graphic.next();
                let (count, size) = first.into_iter().chain(graphic).fold((0, 0), |(n, size), (_, r)| (n + 1, size + r.tr.spirv_len() * 4));
                if !over_total && count < MAX_GRAPHICS_READY && size <= MAX_GRAPHICS_BYTES - bytes {
                    break;
                }
                // A graphics hint must not displace a compute result.
                first.map(|(i, _)| i)
            } else if over_total {
                Some(self.ready.iter().position(|r| r.tr.spec.stage != Stage::Compute).unwrap_or(0))
            } else {
                break;
            };
            let Some(old) = index.and_then(|i| self.ready.remove(i)) else {
                add(DROPPED, 1);
                return;
            };
            self.bytes -= old.tr.spirv_len() * 4;
            add(EVICTED, 1);
        }
        self.ready.push_back(entry);
        self.bytes += bytes;
        self.high_bytes = self.high_bytes.max(self.bytes);
    }

    fn take_exact(&mut self, key: Key, spec: &Spec) -> Option<Ready> {
        let index = self.ready.iter().position(|r| r.key == key && r.tr.spec == *spec)?;
        let entry = self.ready.remove(index)?;
        self.bytes -= entry.tr.spirv_len() * 4;
        Some(entry)
    }
}

pub(super) fn ready(key: Key) -> bool {
    STATE.lock().as_ref().is_some_and(|s| s.ready.iter().any(|r| r.key == key))
}

pub(super) fn publish(key: Key, tr: Arc<Translated>, cost: Duration, since: Instant) {
    let mut g = STATE.lock();
    g.get_or_insert_with(State::default).push_ready(Ready { key, tr, cost, since, finished: Instant::now() });
}

/// The caller has computed the actual live plan and spec. Consume only an
/// exact match and remember the overlap between the reference and main use.
pub(super) fn take(key: Key, spec: &Spec, requested: Instant) -> Option<Arc<Translated>> {
    let entry = {
        let mut g = STATE.lock();
        g.as_mut()?.take_exact(key, spec)?
    };
    add(USED, 1);
    if spec.stage != Stage::Compute {
        add(GRAPHICS_USED, 1);
    }
    let overlap = entry.cost.saturating_sub(entry.finished.saturating_duration_since(requested));
    add(OVERLAP_NS, overlap.as_nanos() as u64);
    let lead = requested.saturating_duration_since(entry.since);
    crate::info!("translation ahead: exact {} key {:016x}/{:016x} used, candidate lead {} ms, worker emission {} ms, overlapped {} ms", stage_name(spec.stage), key.0, key.1,
        lead.as_millis(), entry.cost.as_millis(), overlap.as_millis());
    Some(entry.tr)
}

fn stage_name(stage: Stage) -> &'static str {
    match stage {
        Stage::Compute => "compute",
        Stage::Vertex => "vertex",
        Stage::Fragment => "fragment",
    }
}

pub(super) fn note_wait(wait: Duration) {
    add(WAIT_NS, wait.as_nanos() as u64);
}

/// Record only actual live emission (after a store miss), once per key.
pub(super) fn live_miss(addr: u64, stage: Stage, key: Key, code: u64, started: Instant) {
    if mode() == 0 {
        return;
    }
    let (known, first) = {
        let mut g = STATE.lock();
        let s = g.get_or_insert_with(State::default);
        if s.seen_spec.len() == MAX_REFERENCES {
            s.seen_spec.clear();
            s.seen_code.clear();
        }
        if !s.seen_spec.insert(key) {
            return;
        }
        let known = !s.seen_code.insert((code, stage));
        (known, s.references.get(&(addr, stage)).map(|r| r.first))
    };
    let lead = first.and_then(|r| still_current(r, 4).then(|| started.checked_duration_since(r.since)).flatten())
        .map(|d| d.as_millis());
    let cost = started.elapsed();
    let known = known || super::precompile::translation_ahead_known(code);
    let description = if stage == Stage::Compute {
        let recorded = super::precompile::translation_ahead_recorded(code, key.1);
        let class = if recorded { RECORDED_SPEC } else if known { NEW_SPEC } else { NEW_CODE };
        add(class, 1);
        match class { RECORDED_SPEC => "recorded exact spec", NEW_SPEC => "known code, new spec", _ => "new code" }
    } else {
        add(GRAPHICS_MISS, 1);
        if known { "known graphics code" } else { "new graphics code" }
    };
    if cost >= Duration::from_millis(50) {
        crate::info!("translation ahead: live {} {addr:#x} key {:016x}/{:016x}, {} ms; {description}, first reference lead {lead:?} ms",
            stage_name(stage), key.0, key.1, cost.as_millis());
    }
}

pub(super) fn status() -> String {
    if mode() == 0 {
        return String::new();
    }
    let n = COUNTS.each_ref().map(|x| x.load(Ordering::Relaxed));
    let (ready, bytes, high) = STATE.lock().as_ref().map_or((0, 0, 0), |s| (s.ready.len(), s.bytes, s.high_bytes));
    format!("    translation ahead: object {} PGM {} scan {} decoded {}, queued {}, dropped {}, stale/busy {}, ineligible {}, snapshots {}, no exact specs {}, made {}, used {}, evicted {}, ready {ready}/{bytes} B (peak {high} B), live new code {} new spec {} recorded spec {}, worker {:.1} ms, live flight wait {:.1} ms, overlapped emission {:.1} ms, graphics made {} used {} live misses {}\n",
        n[OBJECT], n[PGM], n[SCAN], n[DECODED], n[QUEUED], n[DROPPED], n[STALE], n[INELIGIBLE], n[SNAPSHOTS], n[UNKNOWN], n[MADE], n[USED], n[EVICTED], n[NEW_CODE], n[NEW_SPEC], n[RECORDED_SPEC], n[WORK_NS] as f64 / 1e6, n[WAIT_NS] as f64 / 1e6, n[OVERLAP_NS] as f64 / 1e6, n[GRAPHICS_MADE], n[GRAPHICS_USED], n[GRAPHICS_MISS])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translation_ahead_only_accepts_readonly_module_code() {
        let mut vma = mem::Vma {
            start: mem::GUEST_BASE, size: (MIN_COMPUTE_WORDS * 4) as u64,
            kind: mem::VmaKind::Module, prot: mem::PROT_CPU_READ,
            phys: 0, mtype: 0, name: String::new(), slots: 0, off: 0, born: 0,
        };
        let bytes = vma.size as usize;
        assert!(eligible(&vma, bytes, Stage::Compute));
        assert!(!eligible(&vma, bytes - 4, Stage::Compute));
        for flag in [mem::PROT_CPU_WRITE, mem::PROT_GPU_WRITE] {
            vma.prot = mem::PROT_CPU_READ | flag;
            assert!(!eligible(&vma, bytes, Stage::Compute));
        }
        vma.prot = mem::PROT_CPU_READ;
        vma.kind = mem::VmaKind::Direct;
        assert!(!eligible(&vma, bytes, Stage::Compute));
    }

    #[test]
    fn translation_ahead_graphics_queue_leaves_room_for_compute_objects() {
        let job = |i, stage| Job {
            candidate: Candidate {
                addr: mem::GUEST_BASE + i * 256,
                stage,
                registration: None,
                repage: 0,
                since: Instant::now(),
            },
            owned: None,
        };
        let mut s = State::default();
        for i in 0..MAX_GRAPHICS_PENDING as u64 {
            assert!(s.queue(job(i, Stage::Fragment), Source::Scan));
        }
        assert!(!s.queue(job(100, Stage::Vertex), Source::Scan));
        for i in 0..(MAX_PENDING - MAX_GRAPHICS_PENDING + 1) as u64 {
            assert!(s.queue(job(200 + i, Stage::Compute), Source::Object));
        }
        assert_eq!(s.pending.len(), MAX_PENDING);
        let first_graphics = s.pending.iter().position(|j| j.candidate.stage != Stage::Compute);
        assert_eq!(first_graphics, Some(MAX_PENDING - MAX_GRAPHICS_PENDING + 1));
        assert!(s.pending.iter().skip(first_graphics.unwrap()).all(|j| j.candidate.stage == Stage::Fragment));
    }

    #[test]
    fn translation_ahead_graphics_respects_the_compute_ready_budget() {
        let code = [0xbf81_0000]; // s_endpgm
        let hash = shaders::hash_words(&code);
        let compute = Spec::compute([32, 1, 1]);
        let fragment = Spec { stage: Stage::Fragment, ..compute.clone() };
        let compute = Arc::new(shaders::translate_code_unkept(&code, hash, compute).unwrap());
        let fragment = Arc::new(shaders::translate_code_unkept(&code, hash, fragment).unwrap());
        let ready = |i, tr| Ready {
            key: (hash, i),
            tr,
            cost: Duration::ZERO,
            since: Instant::now(),
            finished: Instant::now(),
        };
        let mut s = State::default();
        for i in 0..MAX_READY {
            s.push_ready(ready(i as u64, compute.clone()));
        }
        s.push_ready(ready(100, fragment.clone()));
        assert_eq!(s.ready.len(), MAX_READY);
        assert!(s.ready.iter().all(|r| r.tr.spec.stage == Stage::Compute));
        s.take_exact((hash, 0), &compute.spec).unwrap();
        s.push_ready(ready(100, fragment.clone()));
        s.push_ready(ready(101, fragment.clone()));
        assert_eq!(s.ready.len(), MAX_READY);
        assert!(s.take_exact((hash, 100), &fragment.spec).is_none());
        assert!(s.take_exact((hash, 101), &compute.spec).is_none());
        s.push_ready(ready(102, compute.clone()));
        assert!(s.take_exact((hash, 101), &fragment.spec).is_none());
        assert!(s.take_exact((hash, 1), &compute.spec).is_some());
    }

    #[test]
    fn translation_ahead_ready_requires_exact_code_plan_and_spec() {
        let code = [0xbf81_0000]; // s_endpgm
        let hash = shaders::hash_words(&code);
        let spec = rdna::translate::Spec::compute([32, 1, 1]);
        let tr = Arc::new(shaders::translate_code_unkept(&code, hash, spec.clone()).unwrap());
        let key = (hash, 9);
        let mut s = State::default();
        s.bytes = tr.spirv_len() * 4;
        s.ready.push_back(Ready { key, tr: tr.clone(), cost: Duration::ZERO, since: Instant::now(), finished: Instant::now() });
        let mut other = spec.clone();
        other.cs_local_size[0] = 16;
        assert!(s.take_exact(key, &other).is_none());
        assert!(s.take_exact((hash ^ 1, 9), &spec).is_none());
        assert!(s.take_exact((hash, 10), &spec).is_none());
        assert!(Arc::ptr_eq(&s.take_exact(key, &spec).unwrap().tr, &tr));
        assert_eq!(s.bytes, 0);
        assert!(s.take_exact(key, &spec).is_none());
    }
}
