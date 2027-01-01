//! Census only. The original range builder always runs and its output is never replaced.
use std::sync::{Arc,Weak};
use std::sync::atomic::{AtomicU64,Ordering};
use super::super::{desc::Tsharp,shaders::Found};

type Fact=((u64,u64),Tsharp);
const SLOTS:usize=64;
const BYTES:usize=1024*1024;
struct Entry<T> { owner:Weak<T>,layout:u64,facts:Vec<Fact> }
struct Memo<T> { entries:Vec<Entry<T>>,bytes:usize }
#[derive(Default,Debug)]
struct Note { hit:bool,different:bool,oversized:bool,evicted:usize,rank:usize }
impl<T> Memo<T> {
    const fn new()->Self {Self {entries:Vec::new(),bytes:0}}
    fn observe(&mut self,owner:&Arc<T>,layout:u64,facts:&[Fact])->Note {
        let mut note=Note::default();
        if facts.is_empty() {return note;}
        // The Weak retains the allocation's identity, not its large resources. An address
        // cannot be reused while it lives, and get_mut/make_mut cannot silently change it.
        if let Some(i)=self.entries.iter().position(|e|e.owner.as_ptr()==Arc::as_ptr(owner)&&e.layout==layout) {
            note.hit=true;
            note.rank=self.entries.len()-i;
            note.different=self.entries[i].facts!=facts;
            if !note.different {
                let entry=self.entries.remove(i);self.entries.push(entry);
                return note;
            }
            let old=self.entries.remove(i);self.bytes-=old.facts.len()*std::mem::size_of::<Fact>();
        }
        let Some(bytes)=facts.len().checked_mul(std::mem::size_of::<Fact>()).filter(|&n|n<=BYTES) else {note.oversized=true;return note};
        while self.entries.len()>=SLOTS||self.bytes+bytes>BYTES {
            let old=self.entries.remove(0);self.bytes-=old.facts.len()*std::mem::size_of::<Fact>();note.evicted+=1;
        }
        self.entries.push(Entry {owner:Arc::downgrade(owner),layout,facts:facts.to_vec()});self.bytes+=bytes;
        note
    }
}
thread_local! {static MEMO:std::cell::RefCell<Memo<Found>>=const {std::cell::RefCell::new(Memo::new())};}
// calls, empty, identity hits, equal hits, different hits, oversized, evictions, facts compared;
// equal hits at cumulative retained-LRU ranks <=4, <=16, <=64 (1 is the newest).
static COUNTS:[AtomicU64;11]=[const {AtomicU64::new(0)};11];
pub(super) fn observe(owner:&Arc<Found>,layout:u64,facts:&[Fact]) {
    COUNTS[0].fetch_add(1,Ordering::Relaxed);
    if facts.is_empty() {COUNTS[1].fetch_add(1,Ordering::Relaxed);return;}
    let note=MEMO.with(|m|m.borrow_mut().observe(owner,layout,facts));
    if note.hit {
        COUNTS[2].fetch_add(1,Ordering::Relaxed);COUNTS[7].fetch_add(facts.len() as u64,Ordering::Relaxed);
        if note.different {
            if COUNTS[4].fetch_add(1,Ordering::Relaxed)<8 {crate::warn!("texture_facts census: retained stage had different ordered range/T# facts");}
        } else {
            COUNTS[3].fetch_add(1,Ordering::Relaxed);
            for (i,rank) in [4,16,64].into_iter().enumerate() {
                if note.rank<=rank {COUNTS[8+i].fetch_add(1,Ordering::Relaxed);}
            }
        }
    }
    COUNTS[5].fetch_add(note.oversized as u64,Ordering::Relaxed);COUNTS[6].fetch_add(note.evicted as u64,Ordering::Relaxed);
}
pub(super) fn line()->String {
    let c=COUNTS.each_ref().map(|v|v.load(Ordering::Relaxed));if c[0]==0 {return String::new();}
    let nonempty=c[0].saturating_sub(c[1]);
    format!("    texture facts CENSUS ONLY (tune texture_facts): {} calls, {} empty, {} nonempty, {} retained-identity hits, {} same ({:.2} % of nonempty), {} differences, {} too large, {} evictions, {} facts compared; same hits at retained recency <=4/16/64: {:?}; {SLOTS} weak owners and {BYTES} fact bytes per thread; original builder ALWAYS returned\n",c[0],c[1],nonempty,c[2],c[3],if nonempty==0 {0.0}else {c[3] as f64*100.0/nonempty as f64},c[4],c[5],c[6],c[7],&c[8..11])
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fact(base:u64)->Fact {let mut t=Tsharp::decode(&[0;8]);t.base=base;((base,16),t)}

    #[test]
    fn texture_facts_census_compares_order_duplicates_and_every_descriptor_field() {
        let owner=Arc::new(7u32);let mut m=Memo::new();let a=fact(0);let b=fact(0x1000);
        assert!(!m.observe(&owner,0,&[a,b,a]).hit);
        let note=m.observe(&owner,0,&[a,b,a]);assert!(note.hit&&!note.different);
        assert!(m.observe(&owner,0,&[b,a,a]).different,"order is an answer field");
        assert!(m.observe(&owner,0,&[b,a]).different,"duplicates are retained");
        let mut changed=b;changed.1.raw[7]=1;
        assert!(m.observe(&owner,0,&[changed,a]).different,"all T# words, not range alone");
        changed.0.1=17;assert!(m.observe(&owner,0,&[changed,a]).different);
        assert!(!m.observe(&owner,1,&[changed,a]).hit,"layout mode differs");
        assert!(!m.observe(&Arc::new(7),1,&[changed,a]).hit,"equal owner payload is not same ownership");
    }

    #[test]
    fn texture_facts_census_does_not_pin_owners_and_bounds_retained_facts() {
        let owner=Arc::new(1);let weak=Arc::downgrade(&owner);let mut m=Memo::new();
        m.observe(&owner,0,&[fact(0)]);drop(owner);assert!(weak.upgrade().is_none());
        let n=BYTES/std::mem::size_of::<Fact>();let big=vec![fact(1);n+1];
        assert!(m.observe(&Arc::new(2),0,&big).oversized);
        assert_eq!(m.entries.len(),1,"oversized list is not retained");
        let chunk=vec![fact(2);n/2+1];let owners:Vec<_>=(0..8).map(Arc::new).collect();
        for owner in &owners {m.observe(owner,0,&chunk);assert!(m.bytes<=BYTES);}
        assert!(!m.observe(&owners[0],0,&chunk).hit,"evicted owner is a miss");
        assert!(!m.observe(&owners[0],0,&[]).hit,"empty lists cannot inflate useful hits");
    }

    #[test]
    fn texture_facts_census_reports_recency_for_four_sixteen_and_sixty_four() {
        let owners:Vec<_>=(0..64).map(Arc::new).collect();
        for rank in [1,4,16,64] {
            let mut m=Memo::new();
            for owner in &owners {assert!(!m.observe(owner,0,&[fact(1)]).hit);}
            let note=m.observe(&owners[64-rank],0,&[fact(1)]);
            assert!(note.hit&&!note.different);assert_eq!(note.rank,rank);
            assert_eq!(m.observe(&owners[64-rank],0,&[fact(1)]).rank,1,"hit becomes newest");
        }
    }

    #[test]
    fn texture_ranges_original_append_keeps_nulls_tables_duplicates_and_prefix() {
        let t=fact(0x2000).1;let null=fact(0).1;let prefix=fact(0x7777);
        let resources=[super::super::Resolved::Image(t),super::super::Resolved::ImageTable(vec![Some(null),None,Some(t)]),super::super::Resolved::Sampler([0;4])];
        let mut out=vec![prefix];super::super::texture_ranges_build(&resources,&mut out);
        assert_eq!(out.len(),4);assert_eq!(out[0],prefix);assert_eq!(out[1],out[3]);
        assert_eq!(out[1].1,t);assert_eq!(out[2].1,null);
        assert_eq!(out[1].0,(t.base,super::super::texture_bytes(&t)));
        assert_eq!(out[2].0,(null.base,super::super::texture_bytes(&null)));
    }
}
