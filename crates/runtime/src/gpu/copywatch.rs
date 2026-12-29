//! Opt-in copy diagnosis. Records bindings, not buffer contents. A CPU fault is
//! observed directly or delivered later by tracking; GPU writers are declarations at recording,
//! not completion observations. Neither is presented as execution-order proof.
use parking_lot::{Mutex, RwLock};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const FRAME_KEEP: usize = 4;
const READ_MAX: usize = 32768;
const WRITER_MAX: usize = 16384;
const CPU_SLOTS: usize = 8192;
const MAX_TARGETS: usize = 4096;
static ON: AtomicBool = AtomicBool::new(false);
static FORCING: AtomicBool = AtomicBool::new(false);
static SESSION: AtomicU64 = AtomicU64::new(0);
static SEQ: AtomicU64 = AtomicU64::new(0);
static CPU_LOST: AtomicU64 = AtomicU64::new(0);
static FILTER: RwLock<Filter> = RwLock::new(Filter { kind: 0, ids: Vec::new(), bindings: Vec::new() });
static STATE: Mutex<Option<State>> = Mutex::new(None);

#[derive(Clone, Debug, PartialEq, Eq)]
struct Filter { kind: u8, ids: Vec<u64>, bindings: Vec<(u64, u32)> }
impl Filter {
    fn parse(text: &str) -> Result<Self, String> {
        let mut args = text.split_whitespace();
        let kind = match args.next() {
            Some("none") if args.next().is_none() => return Ok(Self { kind: 0, ids: Vec::new(), bindings: Vec::new() }),
            Some("base") => 1,
            Some("program") => 2,
            Some("binding") => 3,
            _ => return Err("usage: copyforce none | base HEX[,HEX...] | program HEX[,HEX...] | binding PROGRAM:INDEX[,PROGRAM:INDEX...]".into()),
        };
        let raw = args.next().ok_or("missing force targets")?;
        if args.next().is_some() { return Err("unexpected force arguments".into()); }
        let mut ids = Vec::new();
        let mut bindings = Vec::new();
        if kind == 3 {
            for word in raw.split(',') {
                let (p, b) = word.split_once(':').ok_or("binding requires PROGRAM:decimal-index")?;
                let p = u64::from_str_radix(p.trim_start_matches("0x"), 16).map_err(|_| "invalid program")?;
                let b: u32 = b.parse().map_err(|_| "invalid decimal binding")?;
                if p == 0 { return Err("zero program".into()); }
                bindings.push((p, b));
                if bindings.len() > MAX_TARGETS { return Err("at most4096 binding targets".into()); }
            }
            bindings.sort_unstable(); bindings.dedup();
            return Ok(Self { kind, ids, bindings });
        }
        for word in raw.split(',') {
            let n = u64::from_str_radix(word.trim_start_matches("0x"), 16).map_err(|_| "invalid hexadecimal force target")?;
            if n == 0 { return Err("zero is not a force target".into()); }
            ids.push(n);
            if ids.len() > MAX_TARGETS { return Err("at most4096 force targets".into()); }
        }
        ids.sort_unstable(); ids.dedup();
        Ok(Self { kind, ids, bindings })
    }
    fn matches(&self, base: u64, reader: u64, binding: u32) -> bool {
        if self.kind == 3 { return self.bindings.binary_search(&(reader, binding)).is_ok(); }
        let target = match self.kind { 1 => base, 2 => reader, _ => return false };
        self.ids.binary_search(&target).is_ok()
    }
}

pub fn forced(base: u64, reader: u64, binding: u32) -> bool {
    FORCING.load(Ordering::Relaxed) && FILTER.read().matches(base, reader, binding)
}
/// A token permits excluding events that began before a watch reset.
pub fn token() -> u64 { if ON.load(Ordering::Relaxed) { SESSION.load(Ordering::Acquire) } else { 0 } }

struct CpuSlot {
    version: AtomicU64, session: AtomicU64, page: AtomicU64,
    flip: AtomicU64, kind: AtomicU64,
}
impl CpuSlot {
    const fn new() -> Self { Self { version: AtomicU64::new(0), session: AtomicU64::new(0), page: AtomicU64::new(0), flip: AtomicU64::new(0), kind: AtomicU64::new(0) } }
    fn put(&self, session: u64, page: u64, kind: u64) {
        let old = self.version.load(Ordering::Acquire);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        if old & 1 != 0 || self.version.compare_exchange(old, seq * 2 + 1, Ordering::AcqRel, Ordering::Acquire).is_err() {
            CPU_LOST.fetch_add(1, Ordering::Relaxed); return;
        }
        if self.session.load(Ordering::Relaxed) == session && self.page.load(Ordering::Relaxed) != page { CPU_LOST.fetch_add(1, Ordering::Relaxed); }
        self.session.store(session, Ordering::Relaxed);
        self.page.store(page, Ordering::Relaxed);
        self.flip.store(super::FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
        self.kind.store(kind, Ordering::Relaxed);
        self.version.store(seq * 2, Ordering::Release);
    }
    fn get(&self, session: u64) -> Option<CpuEvent> {
        let a = self.version.load(Ordering::Acquire);
        if a == 0 || a & 1 != 0 { return None; }
        let s = self.session.load(Ordering::Relaxed);
        let v = CpuEvent { seq: a / 2, page: self.page.load(Ordering::Relaxed), flip: self.flip.load(Ordering::Relaxed), kind: self.kind.load(Ordering::Relaxed) };
        (s == session && a == self.version.load(Ordering::Acquire)).then_some(v)
    }
}
static CPU: [CpuSlot; CPU_SLOTS] = [const { CpuSlot::new() }; CPU_SLOTS];
#[derive(Clone, Copy)]
struct CpuEvent { seq: u64, page: u64, flip: u64, kind: u64 }
/// Signal-safe: bounded atomics only, no locks, allocation, formatting or waits.
pub fn cpu_fault(page: u64) { cpu_note(page, 1); }
/// A write-watch take found a CPU-written page; detection can lag the store.
pub fn cpu_observed(page: u64) { cpu_note(page, 2); }
fn cpu_note(page: u64, kind: u64) {
    let session = token();
    if session != 0 { let page = page & !4095; CPU[((page >> 12) as usize) % CPU_SLOTS].put(session, page, kind); }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Reader { pub program: u64, pub code: u64, pub binding: u32, pub descriptor_binding: u32, pub stage: u8 }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key { base: u64, size: u64, reader: Reader, queue: usize }
#[derive(Clone, Default)]
struct Counts { calls: u64, served: u64, issued: u64, forced: u64, record_ns: u64 }
#[derive(Clone, Default)]
struct Frame { rows: HashMap<Key, Counts>, dropped: u64 }
#[derive(Clone, Copy)]
struct Writer { base: u64, size: u64, reader: Reader, queue: usize, flip: u64, seq: u64 }
struct State { session: u64, frames: BTreeMap<u64, Frame>, writers: VecDeque<Writer>, queues: Vec<String>, writers_lost: u64, late_reads: u64, queue_drops: u64 }
impl State {
    fn new(session: u64) -> Self { Self { session, frames: BTreeMap::new(), writers: VecDeque::new(), queues: Vec::new(), writers_lost: 0, late_reads: 0, queue_drops: 0 } }
    fn queue(&mut self, name: &str) -> Option<usize> {
        if let Some(i) = self.queues.iter().position(|q| q == name) { return Some(i); }
        if self.queues.len() == 64 { self.queue_drops += 1; return None; }
        self.queues.push(name.into()); Some(self.queues.len() - 1)
    }
    fn note(&mut self, flip: u64, key: Key, served: bool, forced: bool, issued: u64, ns: u64) {
        if !self.frames.contains_key(&flip) && self.frames.len() == FRAME_KEEP {
            let first = *self.frames.keys().next().unwrap();
            if flip < first { self.late_reads += 1; return; }
            self.frames.remove(&first);
        }
        let f = self.frames.entry(flip).or_default();
        if f.rows.len() == READ_MAX && !f.rows.contains_key(&key) { f.dropped += 1; return; }
        let c = f.rows.entry(key).or_default();
        c.calls += 1; c.served += served as u64; c.forced += forced as u64; c.issued += issued; c.record_ns += ns;
    }
}
pub fn read(session: u64, flip: u64, queue: &str, reader: Reader, base: u64, size: u64, served: bool, forced: bool, issued: u64, ns: u64) {
    if session == 0 { return; }
    let mut g = STATE.lock();
    let Some(s) = g.as_mut().filter(|s| s.session == session) else { return };
    let Some(queue) = s.queue(queue) else { return };
    s.note(flip, Key { base, size, reader, queue }, served, forced, issued, ns);
}
pub fn gpu_writer(queue: &str, reader: Reader, base: u64, size: u64) {
    let session = token(); if session == 0 || size == 0 { return; }
    let mut g = STATE.lock();
    let Some(s) = g.as_mut().filter(|s| s.session == session) else { return };
    let Some(queue) = s.queue(queue) else { return };
    if s.writers.len() == WRITER_MAX { s.writers.pop_front(); s.writers_lost += 1; }
    s.writers.push_back(Writer { base, size, reader, queue, flip: super::FRAMES.load(Ordering::Relaxed), seq: SEQ.fetch_add(1, Ordering::Relaxed) + 1 });
}
fn overlaps(a: u64, n: u64, b: u64, m: u64) -> bool { n != 0 && m != 0 && a < b.saturating_add(m) && b < a.saturating_add(n) }
fn stage(n: u8) -> &'static str { match n { 0 => "vertex", 1 => "fragment", 2 => "compute", 3 => "index", _ => "unknown" } }
fn reader_json(r: Reader) -> serde_json::Value { serde_json::json!({"program":format!("{:#x}",r.program),"code_hash":format!("{:#x}",r.code),"binding":r.binding,"resource_index":r.binding,"descriptor_binding":(r.descriptor_binding != u32::MAX).then_some(r.descriptor_binding),"binding_selector":"plan resource index","stage":stage(r.stage)}) }

pub fn command_watch(text: &str) -> Result<(), String> {
    match text.trim() {
        "on" => {
            if !ON.load(Ordering::Acquire) {
                let session = SESSION.fetch_add(1, Ordering::AcqRel) + 1;
                *STATE.lock() = Some(State::new(session)); CPU_LOST.store(0, Ordering::Relaxed); ON.store(true, Ordering::Release);
                super::tune::set("pre_max", super::tune::pre_max());
            }
            crate::info!("copywatch enabled session {}", SESSION.load(Ordering::Acquire));
        }
        "off" => { ON.store(false, Ordering::Release); crate::info!("copywatch disabled; force filter unchanged"); }
        "list" => {
            let presented = super::FRAMES.load(Ordering::Relaxed);
            let (session, flip, frame, writers, queues, lost, late_reads, queue_drops) = {
                let g = STATE.lock(); let s = g.as_ref().ok_or("copywatch has not been enabled")?;
                let (&flip, frame) = s.frames.range(..presented).next_back().or_else(|| s.frames.iter().next_back()).ok_or("copywatch has no binding rows")?;
                (s.session, flip, frame.clone(), s.writers.iter().copied().collect::<Vec<_>>(), s.queues.clone(), s.writers_lost, s.late_reads, s.queue_drops)
            };
            let cpu: Vec<_> = CPU.iter().filter_map(|s| s.get(session)).collect();
            let mut rows = Vec::new();
            for (k, c) in frame.rows {
                let cp = cpu.iter().filter(|e| overlaps(k.base,k.size,e.page,4096)).max_by_key(|e| e.seq);
                let gp = writers.iter().filter(|w| overlaps(k.base,k.size,w.base,w.size)).max_by_key(|w| w.seq);
                let cpu = cp.map(|v| serde_json::json!({"observation_seq":v.seq,"recording_flip":v.flip,"page":format!("{:#x}",v.page),"kind":if v.kind==1 {"CPU write-fault observation (handler or host ring)"} else {"CPU write tracking observed by a take"}}));
                let observed = match (cp, gp) { (Some(c), Some(g)) if c.seq > g.seq => "CPU observation newer than GPU declaration", (Some(_), None) => "CPU observation only", (_, Some(_)) => "GPU declaration (execution not observed)", _ => "unknown" };
                let gpu = gp.map(|v| serde_json::json!({"observation_seq":v.seq,"recording_flip":v.flip,"queue":queues[v.queue],"writer":reader_json(v.reader),"base":format!("{:#x}",v.base),"size":v.size,"kind":"declared GPU write at binding recording; completion not observed"}));
                rows.push(serde_json::json!({"base":format!("{:#x}",k.base),"size":k.size,"reader":reader_json(k.reader),"queue":queues[k.queue],"calls_per_recording_flip":c.calls,"served_copy_bindings":c.served,"new_copy_commands":c.issued,"forced_bindings":c.forced,"pre_copy_record_ns":c.record_ns,"cpu_write_observation":cpu,"gpu_write_declaration":gpu,"last_observed_writer":observed,"last_actual_writer":"unknown: observations/declarations are not a GPU execution timeline"}));
            }
            rows.sort_by_key(|v| (v["reader"]["program"].as_str().unwrap_or("").to_string(),v["base"].as_str().unwrap_or("").to_string(),v["reader"]["binding"].as_u64()));
            let result = serde_json::json!({"session":session,"presented_flip":presented,"selected_recording_flip":flip,"association":"recording-time FRAMES; not a proven presentation-to-draw association","pre_max":super::tune::pre_max(),"read_rows_dropped":frame.dropped,"late_read_rows_dropped":late_reads,"queue_rows_dropped":queue_drops,"writer_history_evicted":lost,"cpu_history_collisions_or_drops":CPU_LOST.load(Ordering::Relaxed),"rows":rows});
            crate::info!("copywatch-list {}", result);
        }
        _ => return Err("usage: copywatch on | off | list".into()),
    }
    Ok(())
}
pub fn command_force(text: &str) -> Result<(), String> {
    let f = Filter::parse(text)?;
    if f.kind != 0 && super::tune::pre_max() != 0 { return Err("set pre_max0 before selecting copy forces".into()); }
    let kind = f.kind; let count = f.ids.len() + f.bindings.len();
    FORCING.store(false, Ordering::Release); *FILTER.write() = f; FORCING.store(kind != 0, Ordering::Release);
    // Rebind cached resources, without changing any shader or pipeline key.
    super::tune::set("pre_max", super::tune::pre_max());
    crate::info!("copyforce kind {kind} applied {count} targets; pre_max {}; existing pending/open/inflight/raw-write refusals still apply",super::tune::pre_max());
    Ok(())
}

#[cfg(test)]
pub(super) fn cpu_fault_observed(base: u64, size: u64) -> bool {
    let session = SESSION.load(Ordering::Acquire);
    CPU.iter().filter_map(|s| s.get(session)).any(|e| e.kind == 1 && overlaps(base, size, e.page, 4096))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selective_force_matches_only_the_exact_base_or_reader() {
        let b = Filter::parse("base 0x1000,2000,1000").unwrap();
        assert_eq!(b.ids, vec![0x1000,0x2000]); assert!(b.matches(0x1000,0x3000,3)); assert!(!b.matches(0x1001,0x1000,3));
        let p = Filter::parse("program 3000").unwrap(); assert!(p.matches(0x9999,0x3000,3)); assert!(!p.matches(0x3000,0x3001,3));
        let one = Filter::parse("binding 3000:3").unwrap(); assert!(one.matches(0x9999,0x3000,3)); assert!(!one.matches(0x9999,0x3000,4));
        assert!(!Filter::parse("none").unwrap().matches(0x1000,0x3000,3));
        for bad in ["", "base", "base 0", "base 1,", "program xyz", "none extra", "all"] { assert!(Filter::parse(bad).is_err(),"{bad}"); }
    }
    #[test]
    fn large_binding_groups_fit_a_single_force_update() {
        let targets: Vec<String> = (0..1422u32).map(|i| format!("{:x}:{}", 0x10000 + (i / 32) * 256, i % 32)).collect();
        let filter = Filter::parse(&format!("binding {}", targets.join(","))).expect("a full observed-size group must fit before the picture search starts");
        assert_eq!(filter.bindings.len(), 1422);
        assert!(filter.matches(0x9999, 0x10000, 0));
        let last = 1421u32;
        assert!(filter.matches(0x9999, 0x10000 + (last / 32) as u64 * 256, last % 32));
    }

    #[test]
    fn recording_frames_count_memo_uses_and_bound_memory_without_contents() {
        let mut s = State::new(1); let key=Key { base:0x1000,size:8192,reader:Reader{program:0x88,code:7,binding:3,descriptor_binding:7,stage:0},queue:0 };
        s.note(10,key,true,true,1,20); s.note(10,key,true,true,0,30);
        let c=&s.frames[&10].rows[&key]; assert_eq!((c.calls,c.served,c.issued,c.record_ns),(2,2,1,50));
        for flip in 11..20 { s.note(flip,key,false,false,0,1); }
        assert_eq!(s.frames.len(),FRAME_KEEP); assert!(!s.frames.contains_key(&10));
        assert!(overlaps(u64::MAX-8,8,u64::MAX-4,4)); assert!(!overlaps(100,0,100,1)); assert!(!overlaps(100,10,110,1));
    }
    #[test]
    fn cpu_slot_publishes_a_complete_observation_and_excludes_old_sessions() {
        let s=CpuSlot::new(); s.put(7,0x4000,1); let e=s.get(7).unwrap(); assert_eq!(e.page,0x4000); assert_eq!(e.kind,1); assert!(s.get(8).is_none());
        s.version.store(5,Ordering::Release); assert!(s.get(7).is_none());
    }
}
