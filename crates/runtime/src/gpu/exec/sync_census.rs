//! Diagnosis only. Classify the original quick decision; never supply a cached answer.
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Reason {
    Clean, Blind, LaneOff, CleanPagesOff, RunWrites, HeldWrites, Hooks, Trace,
    StaleTag, EmptySlot, OtherPage, RegionMoved, C4Unknown,
}
const REASONS: usize = Reason::C4Unknown as usize + 1;
const NAMES: [&str; REASONS] = ["clean", "blind", "lane off", "clean pages off", "run writes", "held writes", "hooks", "trace",
    "stale tag moved", "empty/invalidated slot", "other page in slot", "region moved (writer unknown)", "C4 unknown"];
#[derive(Clone, Copy, Debug)]
pub(super) struct Quick { pub reason: Reason, pub pages: u64 }
impl Quick {
    #[inline]
    pub(super) fn accepted(self) -> bool { self.reason == Reason::Clean }
}

/// Same order and short circuit as the original sync_quick. COUNT=false keeps page counting
/// out of the ordinary path. Closures keep hooks, regions and C4 lazy, as before.
#[inline]
pub(super) fn probe<const COUNT: bool>(reads: &[(u64,u64)], mut blocked: impl FnMut(Reason)->bool,
    tag_known: impl FnOnce()->bool, mut page: impl FnMut(u64)->Reason, c4_known: impl FnOnce()->bool) -> Quick {
    let mut q=Quick {reason: Reason::Clean, pages: 0};
    for reason in [Reason::Blind, Reason::LaneOff, Reason::CleanPagesOff, Reason::RunWrites, Reason::HeldWrites, Reason::Hooks, Reason::Trace] {
        if blocked(reason) {q.reason=reason;return q;}
    }
    if !tag_known() {q.reason=Reason::StaleTag;return q;}
    for &(a,n) in reads {
        if n==0 {continue;}
        for p in (a>>super::CLEAN_SHIFT)..=((a+n-1)>>super::CLEAN_SHIFT) {
            if COUNT {q.pages+=1;}
            let reason=page(p);
            if reason!=Reason::Clean {q.reason=reason;return q;}
        }
    }
    if !c4_known() {q.reason=Reason::C4Unknown;}
    q
}

/// Empty does not mean never seen: own writes and stale-tag changes also empty slots.
/// Occupied by another page is a collision NOW, not proof this requested page lived here before.
#[inline]
pub(super) fn page_reason(stored: u64, requested: u64, region_known: impl FnOnce()->bool) -> Reason {
    if stored != requested {
        if stored==u64::MAX {Reason::EmptySlot} else {Reason::OtherPage}
    } else if !region_known() {Reason::RegionMoved} else {Reason::Clean}
}

// First reason is exclusive. Checked-quick is the diagnostic full verification of a quick hit.
// Full false means no wait/stop, not that all full-path side effects were unnecessary.
struct Counters { calls: AtomicU64, pages: AtomicU64, max_pages: AtomicU64,
    full_false: AtomicU64, full_true: AtomicU64, checked_false: AtomicU64, checked_true: AtomicU64 }
impl Counters {
    const fn new()->Self {Self {calls:AtomicU64::new(0),pages:AtomicU64::new(0),max_pages:AtomicU64::new(0),
        full_false:AtomicU64::new(0),full_true:AtomicU64::new(0),checked_false:AtomicU64::new(0),checked_true:AtomicU64::new(0)}}
    fn record(&self,q:Quick,full:bool,waited:bool) {
        self.calls.fetch_add(1,Ordering::Relaxed);
        self.pages.fetch_add(q.pages,Ordering::Relaxed);
        self.max_pages.fetch_max(q.pages,Ordering::Relaxed);
        if full {
            let c=match (q.accepted(),waited) {
                (false,false)=>&self.full_false,(false,true)=>&self.full_true,
                (true,false)=>&self.checked_false,(true,true)=>&self.checked_true,
            };
            c.fetch_add(1,Ordering::Relaxed);
        }
    }
}
static COUNTS:[Counters;REASONS]=[const {Counters::new()};REASONS];
static EMPTY:AtomicU64=AtomicU64::new(0);
static ZERO_BYTES:AtomicU64=AtomicU64::new(0);
#[cold]
pub(super) fn observe(q:Quick,reads:&[(u64,u64)],full:bool,waited:bool) {
    if reads.is_empty() {EMPTY.fetch_add(1,Ordering::Relaxed);}
    if reads.iter().all(|&(_,n)|n==0) {ZERO_BYTES.fetch_add(1,Ordering::Relaxed);}
    COUNTS[q.reason as usize].record(q,full,waited);
}
pub(super) fn line()->String {
    let load=|v:&AtomicU64|v.load(Ordering::Relaxed);
    let calls:u64=COUNTS.iter().map(|c|load(&c.calls)).sum();
    if calls==0 {return String::new();}
    let mut s=format!("    sync CENSUS ONLY (tune sync_census): {calls} calls, {} empty lists, {} lists with zero bytes (includes empty); ORIGINAL quick/full paths and actual answer ALWAYS used; first reason only; pages include duplicates and stop at first failed page\n",load(&EMPTY),load(&ZERO_BYTES));
    for (name,c) in NAMES.iter().zip(&COUNTS) {
        let n=load(&c.calls);
        if n==0 {continue;}
        let pages=load(&c.pages);
        s+=&format!("      {name}: {n} ({:.2}%), {pages} pages, {:.2}/call, max {}; full no-wait/stop {}, waited/stopped {}; quick-check full no-wait/stop {}, waited/stopped {}\n",
            n as f64*100.0/calls as f64,pages as f64/n as f64,load(&c.max_pages),load(&c.full_false),load(&c.full_true),load(&c.checked_false),load(&c.checked_true));
    }
    s+"      empty/invalidated is NOT never seen; another page in slot is NOT proof of prior residence; region writer not attributed; full false can still release pages/run hooks/bookkeep\n"
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reference(reads:&[(u64,u64)],guards:[bool;7],tag:bool,slots:&[(u64,u64)],region:bool,c4:bool)->bool {
        if guards.into_iter().any(|b|b) {return false;}
        if !tag {return false;}
        for &(a,n) in reads {
            if n==0 {continue;}
            for p in (a>>super::super::CLEAN_SHIFT)..=((a+n-1)>>super::super::CLEAN_SHIFT) {
                let stored=slots.iter().find(|(key,_)|*key==p).map(|&(_,v)|v).unwrap_or(u64::MAX);
                if stored!=p || !region {return false;}
            }
        }
        c4
    }
    #[test]
    fn sync_census_probe_matches_original_answer_with_count_off_and_on() {
        let guard_reasons=[Reason::Blind,Reason::LaneOff,Reason::CleanPagesOff,Reason::RunWrites,Reason::HeldWrites,Reason::Hooks,Reason::Trace];
        let ranges=[vec![],vec![(0,0)],vec![(0,1)],vec![(0xffff,2)],vec![(0,1),(0,1)],vec![(0x10000,1)]];
        for mask in 0..128 {
            let guards=std::array::from_fn(|i|mask&(1<<i)!=0);
            for tag in [false,true] {for region in [false,true] {for c4 in [false,true] {
                for stored in [u64::MAX,0,99] {for reads in &ranges {
                    let slots=[(0,stored),(1,1)];
                    let blocked=|r|guards[guard_reasons.iter().position(|&g|g==r).unwrap()];
                    let page=|p|page_reason(slots.iter().find(|(key,_)|*key==p).map(|&(_,v)|v).unwrap_or(u64::MAX),p,||region);
                    let off=probe::<false>(reads,blocked,||tag,page,||c4);
                    let on=probe::<true>(reads,blocked,||tag,page,||c4);
                    assert_eq!(off.accepted(),reference(reads,guards,tag,&slots,region,c4));
                    assert_eq!(on.accepted(),off.accepted());assert_eq!(on.reason,off.reason);assert_eq!(off.pages,0);
                }}
            }}}}
        }
    }
    #[test]
    fn sync_census_first_failure_preserves_lazy_queries_and_page_counts() {
        let reads=[(0xffff,2),(0,0),(0,1)];
        let n=probe::<true>(&reads,|_|false,||true,|_|Reason::Clean,||true);
        assert_eq!(n.reason,Reason::Clean);assert_eq!(n.pages,3,"cross-page range and repeated page counted");
        let n=probe::<true>(&reads,|_|false,||true,|p|if p==1 {Reason::RegionMoved}else{Reason::Clean},||panic!("C4 after failed page"));
        assert_eq!(n.reason,Reason::RegionMoved);assert_eq!(n.pages,2);
        let n=probe::<true>(&reads,|r|r==Reason::RunWrites,||panic!("tag after run writes"),|_|panic!("pages after run writes"),||panic!("C4 after run writes"));
        assert_eq!(n.reason,Reason::RunWrites);assert_eq!(n.pages,0);
        let n=probe::<true>(&reads,|r|{assert_ne!(r,Reason::Trace);r==Reason::Hooks},||panic!("tag after hooks"),|_|panic!(),||panic!());
        assert_eq!(n.reason,Reason::Hooks);
        let n=probe::<true>(&reads,|_|false,||false,|_|panic!("pages after changed tag"),||panic!());
        assert_eq!(n.reason,Reason::StaleTag);
        assert_eq!(page_reason(u64::MAX,0,||panic!("no region read for empty slot")),Reason::EmptySlot);
        assert_eq!(page_reason(99,0,||panic!("no region read for other page")),Reason::OtherPage);
        assert_eq!(probe::<true>(&[],|_|false,||true,|_|panic!(),||false).reason,Reason::C4Unknown);
    }
    #[test]
    fn sync_census_partitions_full_no_wait_from_wait_stop_and_checked_quick() {
        let c=Counters::new();let q=Quick {reason:Reason::EmptySlot,pages:2};
        c.record(q,true,false);c.record(q,true,true);
        c.record(Quick {reason:Reason::Clean,pages:7},false,false);
        c.record(Quick {reason:Reason::Clean,pages:3},true,false);
        c.record(Quick {reason:Reason::Clean,pages:1},true,true);
        let v=|c:&AtomicU64|c.load(Ordering::Relaxed);
        assert_eq!(v(&c.calls),5);assert_eq!(v(&c.pages),15);assert_eq!(v(&c.max_pages),7);
        assert_eq!(v(&c.full_false),1);assert_eq!(v(&c.full_true),1);
        assert_eq!(v(&c.checked_false),1);assert_eq!(v(&c.checked_true),1);
    }
}
