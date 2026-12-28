//! Opt-in bounded records of writes made by the runtime, not writes by guest CPU code.
//! GPU records name destinations at recording time; they do not claim GPU completion.
use std::sync::{OnceLock, atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}}};

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum Kind { Label, WriteData, Dma, Gds, Query, Mirror, Kernel, File, Shader, ImportMap, ImportFree }
const KINDS: usize = 11;
const CAP: usize = 32768;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum Phase { Recorded = 0, Completed = 1, ScopeEnded = 2, Observed = 3 }

#[derive(Default)]
struct Slot { stamp: AtomicU64, base: AtomicU64, end: AtomicU64, us: AtomicU64,
    packet: AtomicU64, source: AtomicU64, value: AtomicU64, phase: AtomicU64, queue: [AtomicU64; 3] }
struct Ring { next: AtomicU64, dropped: AtomicU64, slots: Box<[Slot]> }
impl Ring {
    fn new(cap: usize) -> Self { Self { next: AtomicU64::new(1), dropped: AtomicU64::new(0), slots: (0..cap).map(|_| Slot::default()).collect() } }
    fn push(&self, r: &Record) {
        let seq = self.next.fetch_add(1, Relaxed);
        let s = &self.slots[seq as usize % self.slots.len()];
        let old = s.stamp.load(Acquire);
        // Never wait for a preempted producer and never replace a newer generation.
        if old & 1 != 0 || old >> 1 >= seq || s.stamp.compare_exchange(old, seq << 1 | 1, Acquire, Relaxed).is_err() {
            self.dropped.fetch_add(1, Relaxed); return;
        }
        s.base.store(r.base, Relaxed); s.end.store(r.end, Relaxed); s.us.store(r.us, Relaxed);
        s.packet.store(r.packet, Relaxed); s.source.store(r.source, Relaxed); s.value.store(r.value, Relaxed); s.phase.store(r.phase as u64, Relaxed);
        for (to, from) in s.queue.iter().zip(r.queue) { to.store(from, Relaxed); }
        s.stamp.store(seq << 1, Release);
    }
    fn near(&self, a: u64, n: u64) -> Vec<Record> { self.near_at(a,n,self.next.load(Acquire)) }
    fn near_at(&self, a:u64, n:u64, before:u64)->Vec<Record> {
        let top = before.min(self.next.load(Acquire)); let mut out = Vec::new();
        for seq in (top.saturating_sub(self.slots.len() as u64).max(1)..top).rev() {
            let s = &self.slots[seq as usize % self.slots.len()]; let stamp = s.stamp.load(Acquire);
            if stamp != seq << 1 { continue; }
            let r = Record { base:s.base.load(Relaxed), end:s.end.load(Relaxed), us:s.us.load(Relaxed), packet:s.packet.load(Relaxed),
                source:s.source.load(Relaxed), value:s.value.load(Relaxed), phase:match s.phase.load(Relaxed) { 1=>Phase::Completed, 2=>Phase::ScopeEnded, 3=>Phase::Observed, _=>Phase::Recorded },
                queue: std::array::from_fn(|i| s.queue[i].load(Relaxed)) };
            // Atomic payloads avoid data races even when this generation was overwritten.
            std::sync::atomic::fence(Acquire);
            if s.stamp.load(Acquire) != stamp { continue; }
            if overlaps(r.base, r.end, a, a.saturating_add(n)) { out.push(r); if out.len()==8 { break; } }
        }
        out
    }
}
#[derive(Clone, Debug)]
struct Record { base:u64, end:u64, us:u64, packet:u64, source:u64, value:u64, phase:Phase, queue:[u64;3] }
fn overlaps(a:u64,b:u64,c:u64,d:u64)->bool { a < b && c < d && a < d && c < b }
static RINGS: [OnceLock<Ring>; KINDS] = [const { OnceLock::new() }; KINDS];
static ON:OnceLock<bool>=OnceLock::new();
pub fn on()->bool { *ON.get_or_init(|| std::env::var("DS_GUEST_WRITE_HISTORY").ok().as_deref()==Some("1")) }
fn parse_range(value:&str)->Option<(u64,u64)> {
    let (a,b)=value.split_once("..")?;
    let hex=|s:&str|u64::from_str_radix(s.trim().strip_prefix("0x").unwrap_or(s.trim()),16).ok();
    let (a,b)=(hex(a)?,hex(b)?);
    (a<b).then_some((a,b))
}
fn selected_range()->Option<(u64,u64)> {
    static RANGE:OnceLock<Option<(u64,u64)>>=OnceLock::new();
    *RANGE.get_or_init(||std::env::var("DS_GUEST_WRITE_HISTORY_RANGE").ok().map(|s| {
        parse_range(&s).unwrap_or_else(|| {
            crate::warn!("write history: invalid DS_GUEST_WRITE_HISTORY_RANGE (expected hex_start..hex_end); records disabled");
            (0,0)
        })
    }))
}
fn selected(base:u64,len:u64,range:Option<(u64,u64)>)->bool {
    len!=0 && range.is_none_or(|(a,b)|overlaps(base,base.saturating_add(len),a,b))
}
/// Signal context: no environment access, allocation, initialization or waiting.
pub fn active()->bool { ON.get().copied().unwrap_or(false) }
pub type Cutoff=[u64;KINDS];
pub fn cutoff()->Cutoff { std::array::from_fn(|k|RINGS[k].get().map_or(1,|r|r.next.load(Acquire))) }
fn now_us()->u64 { static START:OnceLock<std::time::Instant>=OnceLock::new(); START.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64 }
/// Value is the first known word, source is a program/packet identifier (0 if unknown).
/// No allocation or blocking after this kind's ring is first initialized. Contention drops
/// a record rather than delaying the game; reports include the count of such drops.
pub fn note(kind:Kind, phase:Phase, base:u64, len:u64, queue:&str, packet:u64, source:u64, value:u64) {
    if !on() || !selected(base,len,selected_range()) { return; }
    let mut q=[0u8;24]; let n=queue.len().min(q.len());q[..n].copy_from_slice(&queue.as_bytes()[..n]);
    let r=Record {base,end:base.saturating_add(len),us:now_us(),packet,source,value,phase,queue:std::array::from_fn(|i|u64::from_le_bytes(q[i*8..i*8+8].try_into().unwrap()))};
    let cap=match kind {Kind::Shader=>262144,Kind::WriteData=>131072,Kind::File|Kind::ImportMap|Kind::ImportFree=>65536,_=>CAP};
    RINGS[kind as usize].get_or_init(||Ring::new(cap)).push(&r);
}
/// Exact contiguous dword runs from a page's written-bit mask. Holes are never
/// attributed to the writer, which matters when an allocator shares that page.
pub fn masked(kind:Kind, phase:Phase, page:u64, masks:&[u32], queue:&str, source:u64) {
    if !on() { return; }
    let mut start=None;
    for d in 0..=masks.len()*32 {
        let set=d<masks.len()*32 && masks[d/32] & (1<<(d%32))!=0;
        match (start,set) {
            (None,true)=>start=Some(d),
            (Some(a),false)=>{note(kind,phase,page+4*a as u64,4*(d-a) as u64,queue,0,source,0);start=None;}
            _=>{}
        }
    }
}
pub fn near(a:u64,n:u64)->Vec<String> { near_before(a,n,cutoff()) }
pub fn near_before(a:u64,n:u64,before:Cutoff)->Vec<String> {
    if !on() { return vec!["disabled (DS_GUEST_WRITE_HISTORY=1 enables)".into()]; }
    let kinds=[Kind::Label,Kind::WriteData,Kind::Dma,Kind::Gds,Kind::Query,Kind::Mirror,Kind::Kernel,Kind::File,Kind::Shader,Kind::ImportMap,Kind::ImportFree];
    let now=now_us();let mut out=Vec::new();
    for (index,(k,ring)) in kinds.into_iter().zip(&RINGS).enumerate() {
        let Some(ring)=ring.get() else {continue};
        for r in ring.near_at(a,n,before[index]) {
            let q:Vec<u8>=r.queue.into_iter().flat_map(u64::to_le_bytes).take_while(|b|*b!=0).collect();
            out.push(format!("{k:?} {:?} {:#x}..{:#x}, {}us ago, queue={}, packet={:#x}, source={:#x}, value={:#x}",r.phase,r.base,r.end,now.saturating_sub(r.us),String::from_utf8_lossy(&q),r.packet,r.source,r.value));
        }
        let dropped=ring.dropped.load(Relaxed); let total=ring.next.load(Acquire).saturating_sub(1);
        out.push(format!("{k:?}: at most {} recent records retained of {total} reservations; {dropped} contended records dropped; no match does not exclude an older or indirect GPU write",ring.slots.len().min(total as usize)));
    }
    out
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn selected_ranges_keep_intersecting_writes_and_reject_bad_bounds() {
        let range=parse_range("0x1000..2000");assert_eq!(range,Some((0x1000,0x2000)));
        assert!(selected(0xffc,8,range));assert!(selected(0x1fff,1,range));
        assert!(!selected(0xffc,4,range));assert!(!selected(0x2000,4,range));assert!(!selected(0x1000,0,range));
        assert!(selected(0x3000,4,None));assert!(!selected(0x1000,4,Some((0,0))));
        for bad in ["1000..1000","2000..1000","xyz..2000","1000",""] { assert_eq!(parse_range(bad),None); }
    }
    fn record(a:u64,n:u64,value:u64)->Record { Record {base:a,end:a+n,us:7,packet:0xc001,source:3,value,phase:Phase::Completed,queue:[0;3]} }
    #[test] fn planted_write_is_found_and_old_generations_expire() {
        let r=Ring::new(4);r.push(&record(0x1000,8,0xdeadbeef));
        assert_eq!(r.near(0x1004,4)[0].value,0xdeadbeef);
        assert!(r.near(0x1008,1).is_empty());assert!(r.near(0x1004,0).is_empty());
        for _ in 0..4 {r.push(&record(0x2000,4,7));}
        assert!(r.near(0x1000,8).is_empty());assert_eq!(r.near(0x2000,4).len(),4);
    }
    #[test] fn stalled_producer_is_skipped_without_waiting() {
        let r=Ring::new(1);r.slots[0].stamp.store(3,Release);r.push(&record(1,1,9));
        assert_eq!(r.dropped.load(Relaxed),1);assert!(r.near(1,1).is_empty());
    }
    #[test] fn concurrent_payloads_are_never_torn() {
        let r=Ring::new(32);
        std::thread::scope(|s| {for k in 1..5 {let r=&r;s.spawn(move||{for _ in 0..500 {r.push(&record(k*0x1000,8,k));}});}
            for _ in 0..100 {for x in r.near(0,0x10000) {assert_eq!(x.base,x.value*0x1000);assert_eq!(x.end,x.base+8);}}
        });
    }
}

#[cfg(test)]
#[test]
fn a_planted_runtime_store_reaches_fault_lookup() {
    const CHILD:&str="PRISM_WRITE_HISTORY_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status=std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact","write_history::a_planted_runtime_store_reaches_fault_lookup","--nocapture"])
            .env(CHILD,"1").env("DS_GUEST_WRITE_HISTORY","1").status().unwrap();
        assert!(status.success());return;
    }
    let mut word=Box::new(0u32);let at=(&mut *word) as *mut u32 as u64;
    crate::hle::libs::ampr::history_test_store(at,0xc0ffee);
    assert_eq!(*word,0xc0ffee);
    let found=near(at,4);assert!(found.iter().any(|x|x.contains("apr-cpu") && x.contains("Completed") && x.contains("0xc0ffee")),"{found:?}");
    assert!(!near(at+4,1).iter().any(|x|x.contains("apr-cpu")));
    masked(Kind::Mirror,Phase::Completed,0x10000,&[0b101],"mask-test",1);
    assert!(near(0x10000,4).iter().any(|x|x.contains("mask-test")));
    assert!(!near(0x10004,4).iter().any(|x|x.contains("mask-test")),"an unwritten dword was attributed to the copy");
    assert!(near(0x10008,4).iter().any(|x|x.contains("mask-test")));
}

#[cfg(test)]
#[test]
fn a_fault_cutoff_excludes_later_writers() {
    let ring=Ring::new(8);
    let r=|v|Record{base:0x1000,end:0x1008,us:v,packet:0,source:0,value:v,phase:Phase::Completed,queue:[0;3]};
    ring.push(&r(1));let before=ring.next.load(Acquire);ring.push(&r(2));
    let found=ring.near_at(0x1000,8,before);assert_eq!(found.len(),1);assert_eq!(found[0].value,1);
    assert_eq!(ring.near(0x1000,8)[0].value,2);
}
