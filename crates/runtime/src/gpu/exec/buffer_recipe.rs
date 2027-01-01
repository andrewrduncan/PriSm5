//! Measurement only: copy the original recipe and final buffer outputs. Never return them.
use super::super::{desc::Vsharp, hal, shaders::Found};
use super::Placement;
use rdna::translate::BindingKind;
use std::sync::{Arc, Weak};
use std::sync::atomic::{AtomicU64, Ordering};

const SLOTS: usize = 64;
const BYTES: usize = 1024 * 1024;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Input { Descriptor(Vsharp), Global(u64, Option<u64>) }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Recipe {
    pub binding: u32, pub kind: BindingKind, pub input: Input,
    pub base: u64, pub bytes: Option<u64>, pub stride: u32, pub limit: u32,
    pub res_word_at: usize, pub addr_word_at: usize,
    // read, written, atomic, runtime, selected from bind_items (not Found).
    pub flags: u8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Output<B = hal::Buffer> {
    // Copied handle VALUE only. No resource ownership, lookup or lifetime proof.
    pub buffer: B, pub offset: u64, pub range: u64,
    pub bias: u64, pub bound_size: u64, pub placement: Placement,
    pub res_words: [u32; 4], pub address_words: Option<[u32; 3]>, pub mark_word: Option<u32>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fact<B = hal::Buffer> { pub recipe: Recipe, pub output: Output<B> }
struct Entry<T, B> { owner: Weak<T>, only: Option<u64>, facts: Vec<Fact<B>> }
struct Memo<T, B> { entries: Vec<Entry<T, B>>, bytes: usize }
#[derive(Default, Debug)]
struct Note { hit: bool, rank: usize, recipe_same: bool, output_same: bool, changed: [bool;5], evicted: usize, oversized: bool }
impl<T, B: Copy + Eq> Memo<T, B> {
    const fn new() -> Self { Self { entries: Vec::new(), bytes: 0 } }
    fn observe(&mut self, owner: &Arc<T>, only: Option<u64>, facts: &[Fact<B>]) -> Note {
        let mut n=Note::default();
        if facts.is_empty() {return n;}
        if let Some(i)=self.entries.iter().position(|e| e.owner.as_ptr()==Arc::as_ptr(owner) && e.only==only) {
            n.hit=true;n.rank=self.entries.len()-i;
            let old=&self.entries[i].facts;
            n.recipe_same=old.len()==facts.len() && old.iter().zip(facts).all(|(a,b)|a.recipe==b.recipe);
            if n.recipe_same {
                for (a,b) in old.iter().zip(facts) {
                    let (a,b)=(&a.output,&b.output);
                    n.changed[0]|=a.buffer!=b.buffer;
                    n.changed[1]|=a.offset!=b.offset;
                    n.changed[2]|=a.range!=b.range;
                    n.changed[3]|=a.bias!=b.bias || a.bound_size!=b.bound_size || a.res_words!=b.res_words || a.address_words!=b.address_words || a.mark_word!=b.mark_word;
                    n.changed[4]|=a.placement!=b.placement;
                }
                n.output_same=!n.changed.into_iter().any(|x|x);
            }
            if n.output_same {
                let old=self.entries.remove(i);self.entries.push(old);return n;
            }
            let old=self.entries.remove(i);self.bytes-=old.facts.len()*std::mem::size_of::<Fact<B>>();
        }
        let Some(bytes)=facts.len().checked_mul(std::mem::size_of::<Fact<B>>()).filter(|&n|n<=BYTES) else {n.oversized=true;return n;};
        while self.entries.len()>=SLOTS || self.bytes+bytes>BYTES {
            let old=self.entries.remove(0);self.bytes-=old.facts.len()*std::mem::size_of::<Fact<B>>();n.evicted+=1;
        }
        self.entries.push(Entry {owner:Arc::downgrade(owner),only,facts:facts.to_vec()});self.bytes+=bytes;
        n
    }
}
thread_local! {static MEMO:std::cell::RefCell<Memo<Found,hal::Buffer>>=const {std::cell::RefCell::new(Memo::new())};}
#[derive(Clone, Copy)]
#[repr(usize)]
enum Metric { Started, Complete, Aborted, Empty, TooLarge, GpuAddress, Bindings, Bounded, Unbounded, Override, Runtime, Written,
    Hits, SameRecipe, ChangedRecipe, SameOutput, Handle, Offset, Range, SgprBounds, Placement, Evicted,
    Recipe4, Recipe16, Recipe64, Output4, Output16, Output64 }
static COUNTS:[AtomicU64;Metric::Output64 as usize+1]=[const {AtomicU64::new(0)};Metric::Output64 as usize+1];
fn add(m:Metric,n:u64) {COUNTS[m as usize].fetch_add(n,Ordering::Relaxed);}
pub(super) struct Collector { facts: Vec<Fact>, oversized: bool, finished: bool }
impl Collector {
    pub(super) fn new() -> Self {add(Metric::Started,1);Self {facts:Vec::new(),oversized:false,finished:false}}
    pub(super) fn gpu_address(&mut self) {add(Metric::GpuAddress,1);}
    pub(super) fn push(&mut self, fact: Fact) {
        use Metric::*;
        add(Bindings,1);add(if fact.recipe.bytes.is_some() {Bounded}else{Unbounded},1);
        add(Override,(fact.recipe.flags&16!=0) as u64);add(Runtime,(fact.recipe.flags&8!=0) as u64);add(Written,(fact.recipe.flags&2!=0) as u64);
        if self.facts.len()>=BYTES/std::mem::size_of::<Fact>() {self.oversized=true;} else if !self.oversized {self.facts.push(fact);}
    }
    pub(super) fn finish(mut self,owner:&Arc<Found>,only:Option<u64>) {
        use Metric::*;
        self.finished=true;add(Complete,1);
        if self.oversized {add(TooLarge,1);return;}
        if self.facts.is_empty() {add(Empty,1);return;}
        let n=MEMO.with(|m|m.borrow_mut().observe(owner,only,&self.facts));
        add(Hits,n.hit as u64);add(SameRecipe,n.recipe_same as u64);add(ChangedRecipe,(n.hit&&!n.recipe_same) as u64);
        add(SameOutput,n.output_same as u64);add(TooLarge,n.oversized as u64);add(Evicted,n.evicted as u64);
        for (metric,changed) in [Handle,Offset,Range,SgprBounds,Placement].into_iter().zip(n.changed) {add(metric,changed as u64);}
        for (r,o,rank) in [(Recipe4,Output4,4),(Recipe16,Output16,16),(Recipe64,Output64,64)] {
            if n.rank!=0&&n.rank<=rank {add(r,n.recipe_same as u64);add(o,n.output_same as u64);}
        }
    }
}
impl Drop for Collector {fn drop(&mut self) {if !self.finished {add(Metric::Aborted,1);}}}
pub(super) fn line()->String {
    use Metric::*;
    let c=COUNTS.each_ref().map(|v|v.load(Ordering::Relaxed));let v=|m:Metric|c[m as usize];
    if v(Started)==0 {return String::new();}
    // Oversized completed stages remain in this denominator. Failed buffer phases are explicit.
    let nonempty=v(Complete).saturating_sub(v(Empty));
    format!("    buffer recipe CENSUS ONLY (tune buffer_recipe): {} started, {} completed buffer phases, {} aborted, {} empty, {} nonempty, {} oversized; {} regular bindings, bounded/unbounded {:?}, override/runtime/written {:?}; {} GPU-address bindings excluded; {} owner+mask hits, {} same recipes ({:.2}% of nonempty), {} changed recipes; {} same OUTPUT VALUES ({:.2}%), changed handle/offset/range/SGPR-bounds/placement {:?} (overlap, only for same recipe); recipe/output recency<=4/16/64 {:?}/{:?}; {} evictions; {SLOTS} Weak owners, {BYTES} retained payload bytes/thread, {BYTES} temporary payload bytes/call (Vec capacity overhead separate); original recipe, placement and output ALWAYS used; copied native handle values are NOT a resource lifetime proof\n",
        v(Started),v(Complete),v(Aborted),v(Empty),nonempty,v(TooLarge),v(Bindings),[v(Bounded),v(Unbounded)],[v(Override),v(Runtime),v(Written)],v(GpuAddress),v(Hits),v(SameRecipe),if nonempty==0 {0.0}else{100.0*v(SameRecipe) as f64/nonempty as f64},v(ChangedRecipe),v(SameOutput),if nonempty==0 {0.0}else{100.0*v(SameOutput) as f64/nonempty as f64},[v(Handle),v(Offset),v(Range),v(SgprBounds),v(Placement)],[v(Recipe4),v(Recipe16),v(Recipe64)],[v(Output4),v(Output16),v(Output64)],v(Evicted))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fact()->Fact<u64> {
        Fact {recipe:Recipe {binding:2,kind:BindingKind::Buffer(0),input:Input::Global(0x1000,Some(16)),base:0x1000,bytes:Some(16),stride:0,limit:u32::MAX,res_word_at:16,addr_word_at:32,flags:1},
            output:Output {buffer:1,offset:0,range:16,bias:0,bound_size:16,placement:Placement::Host,res_words:[0,0,16,u32::MAX],address_words:None,mark_word:None}}
    }
    #[test]
    fn buffer_recipe_census_separates_inputs_and_every_output_change() {
        let owner=Arc::new(1);let a=fact();let mut m=Memo::new();
        assert!(!m.observe(&owner,None,&[a]).hit);
        let n=m.observe(&owner,None,&[a]);assert!(n.recipe_same&&n.output_same);
        for field in 0..8 {
            let mut m=Memo::new();m.observe(&owner,None,&[a]);let mut b=a;
            match field {0=>b.output.buffer+=1,1=>b.output.offset+=1,2=>b.output.range+=1,3=>b.output.res_words[3]=7,
                4=>b.output.address_words=Some([1,2,3]),5=>b.output.mark_word=Some(4),6=>b.output.bias+=1,_=>b.output.placement=Placement::Snapshot}
            let n=m.observe(&owner,None,&[b]);assert!(n.recipe_same&&!n.output_same);assert!(n.changed.into_iter().any(|x|x));
        }
        let mut b=a;b.recipe.flags|=16;assert!(!m.observe(&owner,None,&[b]).recipe_same);
        let mut b=a;b.recipe.input=Input::Global(0x1000,None);b.recipe.bytes=None;assert!(!m.observe(&owner,None,&[b]).recipe_same);
        assert!(!m.observe(&owner,Some(1),&[a]).hit);
    }
    #[test]
    fn buffer_recipe_census_keeps_order_duplicates_and_full_descriptor_words() {
        let owner=Arc::new(1);let mut a=fact();let mut b=a;b.recipe.binding=3;
        let mut m=Memo::new();m.observe(&owner,None,&[a,b,a]);
        assert!(!m.observe(&owner,None,&[b,a,a]).recipe_same);assert!(!m.observe(&owner,None,&[b,a]).recipe_same);
        a.recipe.input=Input::Descriptor(Vsharp::decode(&[0;4]));m.observe(&owner,None,&[a]);
        if let Input::Descriptor(ref mut v)=a.recipe.input {v.raw[3]=1;}
        assert!(!m.observe(&owner,None,&[a]).recipe_same,"raw descriptor words included even with the same derived tuple");
    }
    #[test]
    fn buffer_recipe_census_weak_identity_recency_and_budgets() {
        let owners:Vec<_>=(0..64).map(Arc::new).collect();let a=fact();
        for rank in [1,4,16,64] {
            let mut m=Memo::new();for o in &owners {m.observe(o,None,&[a]);}
            let n=m.observe(&owners[64-rank],None,&[a]);assert_eq!(n.rank,rank);assert!(n.output_same);
        }
        let owner=Arc::new(1);let weak=Arc::downgrade(&owner);let mut m=Memo::new();m.observe(&owner,None,&[a]);drop(owner);assert!(weak.upgrade().is_none());
        assert!(!m.observe(&Arc::new(1),None,&[a]).hit);
        let big=vec![a;BYTES/std::mem::size_of::<Fact<u64>>()+1];assert!(m.observe(&owners[0],None,&big).oversized);
        assert!(!m.observe(&owners[0],None,&[]).hit);
        let chunk=vec![a;BYTES/std::mem::size_of::<Fact<u64>>()/2+1];
        for o in &owners {m.observe(o,None,&chunk);assert!(m.bytes<=BYTES);assert!(m.entries.len()<=64);}
    }
}
