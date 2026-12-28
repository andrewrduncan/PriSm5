//! Opt-in, bounded CPU-visible input and readback provenance. No GPU waits or image readbacks.
//! `DS_INPUT_TRACE_PROGRAMS=<hex,...>`, then control `inputtrace <first flip> <last flip>`.
//! A native load from an already readable coherent mapping has no runtime callback: it is not
//! observed here. Fault events identify pages, not the scalar value the instruction read.

use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{OnceLock, atomic::{AtomicU64, Ordering}, mpsc};
use serde_json::{Value, json};

const MOST: usize = 65536;
const MAX_BUFFER: u64 = 512 << 10;
static FIRST: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST: AtomicU64 = AtomicU64::new(0);
static SERIAL: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static WRITE_ERRORS: AtomicU64 = AtomicU64::new(0);
static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);

struct Recording;
impl Drop for Recording {
    fn drop(&mut self) { IN_FLIGHT.fetch_sub(1,Ordering::Release); }
}
fn enter() -> Option<Recording> {
    if !active() { return None; }
    IN_FLIGHT.fetch_add(1,Ordering::AcqRel);
    let guard=Recording;
    if !active() { return None; }
    Some(guard)
}

fn programs() -> &'static [u64] {
    static P: OnceLock<Vec<u64>> = OnceLock::new();
    P.get_or_init(|| std::env::var("DS_INPUT_TRACE_PROGRAMS").unwrap_or_default().split(',')
        .filter_map(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"),16).ok()).collect())
}

pub fn enabled() -> bool { !programs().is_empty() }
fn between(flip: u64, first: u64, last: u64) -> bool { first <= flip && flip <= last }
fn active() -> bool {
    enabled() && between(super::FRAMES.load(Ordering::Relaxed), FIRST.load(Ordering::Acquire), LAST.load(Ordering::Acquire))
}

pub fn arm(first: u64, last: u64) -> Result<(), String> {
    if !enabled() { return Err("set DS_INPUT_TRACE_PROGRAMS before launch".into()); }
    if first > last || last-first > 256 { return Err("inputtrace: window must contain at most 257 flips".into()); }
    LAST.store(last, Ordering::Release);
    FIRST.store(first, Ordering::Release);
    send(json!({"kind":"window", "first":first, "last":last,
        "coverage":"CPU-visible selected inputs, CP synchronized reads, native fault pages. Unfaulted native coherent loads are unobserved. Submitted/completed batch provenance is not a CPU write trace."}), Vec::new());
    crate::info!("input trace armed for flips {first}..{last}; {} queued events dropped", DROPPED.load(Ordering::Relaxed));
    Ok(())
}

fn context() -> Value {
    json!({"published_flip":super::FRAMES.load(Ordering::Relaxed),
        "graphics_flip":super::capture::flips(),
        "queued_flip":crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed),
        "host_ms":crate::log::elapsed_ms(),"dropped":DROPPED.load(Ordering::Relaxed)})
}

struct Event { text: String, files: Vec<(String,Vec<u8>)>, ack: Option<mpsc::SyncSender<()>> }
fn sender() -> &'static Option<mpsc::SyncSender<Event>> {
    static TX: OnceLock<Option<mpsc::SyncSender<Event>>> = OnceLock::new();
    TX.get_or_init(|| {
        let dir = crate::run_dir()?.join("input-trace");
        std::fs::create_dir_all(&dir).ok()?;
        let (tx,rx) = mpsc::sync_channel::<Event>(1024);
        std::thread::Builder::new().name("input-trace-files".into()).spawn(move || {
            use std::io::Write;
            let Ok(mut log) = std::fs::File::create(dir.join("events.jsonl")) else { return };
            for e in rx {
                for (name,bytes) in e.files {
                    if let Err(err) = std::fs::write(dir.join(name),bytes) { WRITE_ERRORS.fetch_add(1,Ordering::Relaxed); crate::warn!("input trace file: {err}"); }
                }
                if writeln!(log,"{}",e.text).is_err() { WRITE_ERRORS.fetch_add(1,Ordering::Relaxed); break; }
                if let Some(ack)=e.ack {
                    let end=json!({"kind":"writer_drained","dropped":DROPPED.load(Ordering::Relaxed),"write_errors":WRITE_ERRORS.load(Ordering::Relaxed)});
                    if writeln!(log,"{end}").and_then(|_|log.flush()).is_err() { WRITE_ERRORS.fetch_add(1,Ordering::Relaxed); break; }
                    let _=ack.send(());
                } else if log.flush().is_err() { WRITE_ERRORS.fetch_add(1,Ordering::Relaxed); break; }
            }
        }).ok()?;
        Some(tx)
    })
}
fn send(mut value: Value, files: Vec<(String,Vec<u8>)>) {
    value["context"] = context();
    if sender().as_ref().is_none_or(|tx| tx.try_send(Event {text:value.to_string(),files,ack:None}).is_err()) {
        if DROPPED.fetch_add(1,Ordering::Relaxed) == 0 { crate::warn!("input trace lost an event (writer unavailable or full); trace is incomplete"); }
    }
}

/// Drain the diagnostic file queue after the observed window, before quitting the process.
pub fn finish() -> Result<(),String> {
    FIRST.store(u64::MAX,Ordering::Release);
    let deadline=std::time::Instant::now()+std::time::Duration::from_secs(5);
    while IN_FLIGHT.load(Ordering::Acquire)!=0 {
        if std::time::Instant::now()>=deadline { return Err("input trace producers did not finish in 5 seconds".into()); }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let Some(tx)=sender().as_ref() else { return Err("input trace writer unavailable".into()) };
    let (ack,rx)=mpsc::sync_channel(0);
    let event=json!({"kind":"finished","context":context(),"dropped":DROPPED.load(Ordering::Relaxed)});
    let mut event=Event {text:event.to_string(),files:Vec::new(),ack:Some(ack)};
    loop {
        match tx.try_send(event) {
            Ok(())=>break,
            Err(mpsc::TrySendError::Disconnected(_))=>return Err("input trace writer stopped".into()),
            Err(mpsc::TrySendError::Full(e))=>event=e,
        }
        if std::time::Instant::now()>=deadline { return Err("input trace file queue did not drain in 5 seconds".into()); }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    rx.recv_timeout(deadline.saturating_duration_since(std::time::Instant::now())).map_err(|_| "input trace file drain did not finish in 5 seconds".to_string())?;
    crate::info!("input trace drained; {} events dropped, {} file errors",DROPPED.load(Ordering::Relaxed),WRITE_ERRORS.load(Ordering::Relaxed));
    Ok(())
}

#[derive(Clone,Copy)]
struct Write { base:u64, size:u64, seq:u64, flip:u64 }
#[derive(Default)]
struct History { writes:VecDeque<Write>, pending:BTreeMap<u64,Vec<Write>>, completed:BTreeMap<u64,u64>, order:VecDeque<u64> }
static HISTORY: Mutex<Option<History>> = Mutex::new(None);

/// The batch's submitted writes, retained before the window too: a read may use an older frame.
pub fn submitted(seq:u64, base:u64, size:u64) {
    if !enabled() || size == 0 { return; }
    let mut g=HISTORY.lock(); let h=g.get_or_insert_with(Default::default);
    if h.writes.len() == MOST { h.writes.pop_front(); }
    let w=Write {base,size,seq,flip:super::FRAMES.load(Ordering::Relaxed)};
    h.writes.push_back(w); h.pending.entry(seq).or_default().push(w);
}
pub fn completed(seq:u64) {
    if !enabled() { return; }
    let mut g=HISTORY.lock(); let h=g.get_or_insert_with(Default::default);
    if h.completed.insert(seq,super::FRAMES.load(Ordering::Relaxed)).is_none() { h.order.push_back(seq); }
    while h.order.len()>MOST { if let Some(s)=h.order.pop_front() { h.completed.remove(&s); } }
    let mut due=Vec::new();
    while h.pending.first_key_value().is_some_and(|(&s,_)|s<=seq) {
        if let Some((_,writes))=h.pending.pop_first() { due.extend(writes); }
    }
    drop(g);
    if let Some(_recording)=enter() {
        for w in due.into_iter().filter(|w|w.size<=256) {
            send(json!({"kind":"gpu_write_complete","base":format!("{:#x}",w.base),"size":w.size,
                "seq":w.seq,"submitted_flip":w.flip,"first_bytes":cpu_copy(w.base,w.size.min(64)),
                "note":"CPU-visible after existing completion, not an observation of the game's native load"}),Vec::new());
        }
    }
}

pub fn result(kind:&str,base:u64,size:u64,value:u64,other:Option<u64>,changed:Option<bool>) {
    if let Some(_recording)=enter() { send(json!({"kind":kind,"base":format!("{base:#x}"),"size":size,"value":value,
        "other_value":other,"changed":changed}),Vec::new()); }
}
fn overlaps(w:Write, base:u64, size:u64) -> bool { w.base < base.saturating_add(size) && base < w.base.saturating_add(w.size) }
fn sources(h:&History, base:u64, size:u64) -> Vec<Value> {
    h.writes.iter().rev().filter(|&&w| overlaps(w,base,size)).take(8).map(|w| json!({
        "base":format!("{:#x}",w.base),"size":w.size,"seq":w.seq,"submitted_flip":w.flip,
        "completion_observed_flip":h.completed.range(w.seq..).next().map(|(_,f)|f),"covers_whole_read":w.base<=base && w.base.saturating_add(w.size)>=base.saturating_add(size)
    })).collect()
}

/// Called only after the CP's existing synchronization. Never adds a wait.
pub fn cp_read(queue:&str, opcode:u32, packet:u64, reads:&[(u64,u64)]) {
    let Some(_recording)=enter() else { return };
    for &(base,size) in reads {
        let from=HISTORY.lock().as_ref().map_or_else(Vec::new,|h| sources(h,base,size));
        if from.is_empty() { continue; }
        let n=size.min(64);
        let bytes=cpu_copy(base,n);
        send(json!({"kind":"cp_read", "queue":queue,"opcode":opcode,"packet":format!("{packet:#x}"),
            "base":format!("{base:#x}"),"size":size,"first_bytes":bytes,"gpu_writers":from,
            "pending_seq":super::exec::pending_writes(base,size),"effects_done_seq":super::exec::done_now()}),Vec::new());
    }
}

/// Existing fault observations only: neither protects a page nor resumes/stalls a thread.
pub fn fault(page:u64, write:bool, rip:u64) {
    let Some(_recording)=enter() else { return };
    let from=HISTORY.lock().as_ref().map_or_else(Vec::new,|h| sources(h,page,4096));
    send(json!({"kind":if write {"native_write_fault"} else {"native_read_fault"},
        "page":format!("{page:#x}"),"rip":format!("{rip:#x}"),"gpu_writers":from,
        "note":"fault-drain observation time; exact native load size/value and unfaulted loads are not observed"}),Vec::new());
}

fn cpu_copy(base:u64,size:u64) -> Option<Vec<u8>> {
    if size == 0 || !super::cp::guest_readable(base,size) || !crate::mem::os_readable(base,size) { return None; }
    // os_readable excludes pages armed for fault observation: sampling must not create a wait.
    Some(unsafe { std::slice::from_raw_parts(::platform::guestspace::host(base) as *const u8,size as usize) }.to_vec())
}

/// Selected preparations only. The bytes are CPU-visible at this boundary, not forced GPU data.
pub fn bindings(queue:&str, p:&super::shaders::Prepared, groups:[u32;3]) {
    bindings_impl(queue,p,groups,&[],p.user.words(),false);
}

pub fn joined(queue:&str,p:&super::shaders::Prepared,groups:[u32;3],items:&[(usize,super::shaders::Resolved)],user:&[u32]) {
    bindings_impl(queue,p,groups,items,user,true);
}

fn bindings_impl(queue:&str, p:&super::shaders::Prepared, groups:[u32;3], overrides:&[(usize,super::shaders::Resolved)],user:&[u32],joined:bool) {
    if !programs().contains(&p.addr) { return; }
    let Some(_recording)=enter() else { return };
    let sampling_begin=context();
    let serial=SERIAL.fetch_add(1,Ordering::Relaxed);
    let flip=super::FRAMES.load(Ordering::Relaxed);
    let mut files=Vec::new(); let mut buffers=Vec::new(); let mut images=Vec::new(); let mut globals=Vec::new();
    for (slot,r) in p.resources.iter().enumerate() {
        let r=overrides.iter().find_map(|(i,r)|(*i==slot).then_some(r)).unwrap_or(r);
        let written=p.tr.plan.resources.get(slot).is_some_and(|r| r.written);
        if let super::shaders::Resolved::Image(t)=r {
            images.push(json!({"slot":slot,"base":format!("{:#x}",t.base),"format":t.format,
                "width":t.width,"height":t.height,"depth":t.depth,"type":t.ty,"last_level":t.last_level,"written":written}));
        }
        if let super::shaders::Resolved::Global(base,len)=r {
            let size=len.unwrap_or(8192).min(16384);
            let name=format!("{flip}_{serial:06}_{:x}_{slot:02}_global_{base:x}.bin",p.addr);
            let copied=if !written {cpu_copy(*base,size)} else {None};let saved=copied.is_some();
            if let Some(bytes)=copied {files.push((name.clone(),bytes));}
            globals.push(json!({"slot":slot,"base":format!("{base:#x}"),"size":size,"written":written,"file":saved.then_some(name),
                "mapping":crate::mem::input_trace_mapping(*base,size)}));
        }
        let super::shaders::Resolved::Buffer(v)=r else { continue };
        let size=v.byte_size().unwrap_or(0);
        let name=format!("{flip}_{serial:06}_{:x}_{slot:02}_{:x}_s{}.bin",p.addr,v.base,v.stride);
        let copied=if !written && size<=MAX_BUFFER { cpu_copy(v.base,size) } else { None };
        let saved=copied.is_some(); if let Some(bytes)=copied { files.push((name.clone(),bytes)); }
        buffers.push(json!({"slot":slot,"base":format!("{:#x}",v.base),"stride":v.stride,"records":v.num_records,
            "size":size,"written":written,"file":saved.then_some(name),"pending_seq":super::exec::pending_writes(v.base,size),
            "mapping":crate::mem::input_trace_mapping(v.base,size)}));
    }
    let user_base=if user.len()>=2 {(user[1] as u64)<<32|user[0] as u64} else {0};
    let user_name=format!("{flip}_{serial:06}_{:x}_user_{user_base:x}.bin",p.addr);
    let user_bytes=[8192,4096,2048].into_iter().find_map(|n|cpu_copy(user_base,n));let saved_user=user_bytes.is_some();
    if let Some(bytes)=user_bytes { files.push((user_name.clone(),bytes)); }
    send(json!({"kind":"bindings","queue":queue,"joined":joined,"program":format!("{:#x}",p.addr),"code_hash":format!("{:016x}",p.code_hash),
        "sampling_begin":sampling_begin,"sampling_end":context(),
        "groups":groups,"map_gen":p.map_gen,"buffers":buffers,"images":images,"globals":globals,"user_sgprs":user,"user_base":format!("{user_base:#x}"),
        "user_file":saved_user.then_some(user_name),"description":"CPU-visible before dispatch; GPU-written bytes may still be pending; no extra synchronization"}),files);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_window_includes_both_endpoints() {
        assert!(!between(9,10,42)); assert!(between(10,10,42)); assert!(between(42,10,42)); assert!(!between(43,10,42));
    }
    #[test]
    fn a_read_keeps_pending_and_older_completed_writers_distinct() {
        let mut h=History::default();
        h.writes.push_back(Write {base:0x1000,size:16,seq:7,flip:20});
        h.completed.insert(7,21);
        h.writes.push_back(Write {base:0x1004,size:4,seq:8,flip:22});
        let s=sources(&h,0x1004,4);
        assert_eq!(s.len(),2); assert_eq!(s[0]["seq"],8); assert!(s[0]["completion_observed_flip"].is_null());
        assert_eq!(s[1]["seq"],7); assert_eq!(s[1]["completion_observed_flip"],21);
        assert!(sources(&h,0x1010,4).is_empty());
    }
}
