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
struct Entry<T, B> { translation: Weak<T>, facts: Vec<Fact<B>> }
struct Memo<T, B> { entries: Vec<Entry<T, B>>, bytes: usize }
#[derive(Default, Debug)]
struct Note {
    hit: bool, rank: usize, known: u64, unknown: u64, same_recipe: u64, same_output: u64, same_both: u64,
    changed: [u64;5], recipe_changes: usize, output_changes: usize,
    evicted: usize, oversized: bool, duplicate_keys: bool,
}
fn same_binding<B>(a:&Fact<B>,b:&Fact<B>)->bool {a.recipe.binding==b.recipe.binding&&a.recipe.kind==b.recipe.kind}
fn output_changes<B:Eq>(a:&Output<B>,b:&Output<B>)->[bool;5] {
    [a.buffer!=b.buffer,a.offset!=b.offset,a.range!=b.range,
        a.bias!=b.bias||a.bound_size!=b.bound_size||a.res_words!=b.res_words||a.address_words!=b.address_words||a.mark_word!=b.mark_word,
        a.placement!=b.placement]
}
fn bucket(changed:usize)->usize {match changed {0=>0,1=>1,2..=3=>2,_=>3}}
impl<T, B: Copy + Eq> Memo<T, B> {
    const fn new() -> Self { Self { entries: Vec::new(), bytes: 0 } }
    fn observe(&mut self, translation: &Arc<T>, facts: &[Fact<B>]) -> Note {
        let mut n=Note::default();
        if facts.is_empty() {return n;}
        // A duplicate binding key would make 'last use' ambiguous; do not invent a match.
        if facts.iter().enumerate().any(|(i,a)|facts[..i].iter().any(|b|same_binding(a,b))) {n.duplicate_keys=true;return n;}
        let found=self.entries.iter().position(|e|e.translation.as_ptr()==Arc::as_ptr(translation));
        let mut entry=if let Some(i)=found {
            n.hit=true;n.rank=self.entries.len()-i;
            let old=self.entries.remove(i);self.bytes-=old.facts.len()*std::mem::size_of::<Fact<B>>();old
        } else {Entry {translation:Arc::downgrade(translation),facts:Vec::new()}};
        // Compare against the preceding phase, before updating ANY binding. Found identity,
        // order and partial-only mask deliberately do not enter this key.
        for fact in facts {
            if let Some(old)=entry.facts.iter().find(|old|same_binding(old,fact)) {
                n.known+=1;
                let recipe_same=old.recipe==fact.recipe;
                let changed=output_changes(&old.output,&fact.output);
                let output_same=!changed.into_iter().any(|b|b);
                n.same_recipe+=recipe_same as u64;n.same_output+=output_same as u64;n.same_both+=(recipe_same&&output_same) as u64;
                n.recipe_changes+=(!recipe_same) as usize;n.output_changes+=(!output_same) as usize;
                for (count,b) in n.changed.iter_mut().zip(changed) {*count+=b as u64;}
            } else {n.unknown+=1;}
        }
        // Retain the last use of EACH binding, including those omitted by a partial stage.
        for fact in facts {
            if let Some(old)=entry.facts.iter_mut().find(|old|same_binding(old,fact)) {*old=*fact;} else {
                if entry.facts.len()>=BYTES/std::mem::size_of::<Fact<B>>() {n.oversized=true;return n;}
                entry.facts.push(*fact);
            }
        }
        let Some(bytes)=entry.facts.len().checked_mul(std::mem::size_of::<Fact<B>>()).filter(|&n|n<=BYTES) else {n.oversized=true;return n;};
        while self.entries.len()>=SLOTS||self.bytes+bytes>BYTES {
            let old=self.entries.remove(0);self.bytes-=old.facts.len()*std::mem::size_of::<Fact<B>>();n.evicted+=1;
        }
        self.entries.push(entry);self.bytes+=bytes;
        n
    }
}
// Underlying shared translation, not Found or its per-thread Local wrapper. New descriptor
// snapshots can therefore compare with earlier uses of the SAME translation/binding.
thread_local! {static MEMO:std::cell::RefCell<Memo<super::super::shaders::Translated,hal::Buffer>>=const {std::cell::RefCell::new(Memo::new())};}
#[derive(Clone, Copy)]
#[repr(usize)]
enum Metric { Started,Complete,Aborted,Empty,TooLarge,DuplicateKeys,GpuAddress,Bindings,CompleteBindings,Bounded,Unbounded,Override,Runtime,Written,
    TranslationHits,Known,Unknown,SameRecipe,SameOutput,SameBoth,Handle,Offset,Range,SgprBounds,Placement,Evicted,
    FullyKnownPhases,UnknownPhases,PartialPhases,Recipe0,Recipe1,Recipe23,RecipeMore,Output0,Output1,Output23,OutputMore }
static COUNTS:[AtomicU64;Metric::OutputMore as usize+1]=[const {AtomicU64::new(0)};Metric::OutputMore as usize+1];
fn add(m:Metric,n:u64) {COUNTS[m as usize].fetch_add(n,Ordering::Relaxed);}
pub(super) struct Collector { facts:Vec<Fact>,bindings:u64,oversized:bool,finished:bool }
impl Collector {
    pub(super) fn new()->Self {add(Metric::Started,1);Self {facts:Vec::new(),bindings:0,oversized:false,finished:false}}
    pub(super) fn gpu_address(&mut self) {add(Metric::GpuAddress,1);}
    pub(super) fn push(&mut self,fact:Fact) {
        use Metric::*;
        self.bindings+=1;add(Bindings,1);add(if fact.recipe.bytes.is_some() {Bounded}else{Unbounded},1);
        add(Override,(fact.recipe.flags&16!=0) as u64);add(Runtime,(fact.recipe.flags&8!=0) as u64);add(Written,(fact.recipe.flags&2!=0) as u64);
        if self.facts.len()>=BYTES/std::mem::size_of::<Fact>() {self.oversized=true;} else if !self.oversized {self.facts.push(fact);}
    }
    pub(super) fn finish(mut self,owner:&Arc<Found>,partial:bool) {
        use Metric::*;
        self.finished=true;add(Complete,1);add(CompleteBindings,self.bindings);add(PartialPhases,partial as u64);
        if self.oversized {add(TooLarge,1);return;}
        if self.facts.is_empty() {add(Empty,1);return;}
        let n=MEMO.with(|m|m.borrow_mut().observe(&owner.tr.0,&self.facts));
        add(TranslationHits,n.hit as u64);add(Known,n.known);add(Unknown,n.unknown);
        add(SameRecipe,n.same_recipe);add(SameOutput,n.same_output);add(SameBoth,n.same_both);
        add(TooLarge,n.oversized as u64);add(DuplicateKeys,n.duplicate_keys as u64);add(Evicted,n.evicted as u64);
        for (metric,count) in [Handle,Offset,Range,SgprBounds,Placement].into_iter().zip(n.changed) {add(metric,count);}
        if !partial {
            if n.unknown==0&&!n.duplicate_keys {
                add(FullyKnownPhases,1);add([Recipe0,Recipe1,Recipe23,RecipeMore][bucket(n.recipe_changes)],1);
                add([Output0,Output1,Output23,OutputMore][bucket(n.output_changes)],1);
            } else {add(UnknownPhases,1);}
        }
    }
}
impl Drop for Collector {fn drop(&mut self) {if !self.finished {add(Metric::Aborted,1);}}}
pub(super) fn line()->String {
    use Metric::*;
    let c=COUNTS.each_ref().map(|v|v.load(Ordering::Relaxed));let v=|m:Metric|c[m as usize];if v(Started)==0 {return String::new();}
    let denom=v(CompleteBindings);let percent=|n:u64|if denom==0 {0.0}else{100.0*n as f64/denom as f64};
    format!("    buffer recipe CENSUS ONLY (tune buffer_recipe): {} started, {} completed BUFFER phases, {} aborted, {} empty, {} oversized, {} duplicate-key phases; {} bindings seen (includes aborted), {} in completed phases; bounded/unbounded {:?}, override/runtime/written {:?} (seen); {} GPU-address excluded; {} retained-translation hits; BY TRANSLATION+BINDING: {} known, {} unseen, {} same recipe ({:.2}% of completed bindings), {} same OUTPUT VALUES ({:.2}%), {} both; changes handle/offset/range/SGPR-bounds/placement {:?} (overlap); {} fully known full phases, {} full phases with unseen/ambiguous bindings, {} partial phases (not histogrammed); changed-binding histogram 0/1/2-3/more: recipe {:?}, output {:?} (fully known nonempty FULL regular-buffer phases ONLY); {} evictions; {SLOTS} Weak translations, {BYTES} retained payload bytes/thread + {BYTES} temporary payload/call (Vec capacity separate); original work/output ALWAYS used; copied handle values are NOT resource lifetime proof\n",
        v(Started),v(Complete),v(Aborted),v(Empty),v(TooLarge),v(DuplicateKeys),v(Bindings),denom,[v(Bounded),v(Unbounded)],[v(Override),v(Runtime),v(Written)],v(GpuAddress),v(TranslationHits),v(Known),v(Unknown),v(SameRecipe),percent(v(SameRecipe)),v(SameOutput),percent(v(SameOutput)),v(SameBoth),[v(Handle),v(Offset),v(Range),v(SgprBounds),v(Placement)],v(FullyKnownPhases),v(UnknownPhases),v(PartialPhases),[v(Recipe0),v(Recipe1),v(Recipe23),v(RecipeMore)],[v(Output0),v(Output1),v(Output23),v(OutputMore)],v(Evicted))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fact(binding:u32)->Fact<u64> {
        Fact {recipe:Recipe {binding,kind:BindingKind::Buffer(binding as usize),input:Input::Global(0x1000,Some(16)),base:0x1000,bytes:Some(16),stride:0,limit:u32::MAX,res_word_at:16,addr_word_at:32,flags:1},
            output:Output {buffer:1,offset:0,range:16,bias:0,bound_size:16,placement:Placement::Host,res_words:[0,0,16,u32::MAX],address_words:None,mark_word:None}}
    }
    #[test]
    fn buffer_recipe_census_compares_across_snapshots_and_partial_binding_sets() {
        struct Snapshot {tr:Arc<u32>,facts:Vec<Fact<u64>>}
        let tr=Arc::new(1);let a=Snapshot {tr:tr.clone(),facts:vec![fact(0),fact(1)]};
        let mut b=Snapshot {tr:tr.clone(),facts:vec![fact(1),fact(0)]};b.facts[0].recipe.base+=1;b.facts[0].output.offset+=1;
        let mut m=Memo::new();assert_eq!(m.observe(&a.tr,&a.facts).unknown,2);
        let n=m.observe(&b.tr,&b.facts);assert_eq!((n.known,n.unknown,n.same_recipe,n.same_output,n.same_both),(2,0,1,1,1));
        assert_eq!((n.recipe_changes,n.output_changes),(1,1));assert_eq!(n.changed[1],1);
        m.observe(&tr,&[b.facts[0]]); // partial update must not forget binding 0
        let n=m.observe(&tr,&[fact(0)]);assert_eq!((n.known,n.same_output),(1,1));
        assert_eq!(m.observe(&Arc::new(1),&[fact(0)]).unknown,1,"different translation allocation, equal contents");
    }
    #[test]
    fn buffer_recipe_census_separates_recipe_from_all_output_fields() {
        let tr=Arc::new(1);let a=fact(0);
        for field in 0..9 {
            let mut m=Memo::new();m.observe(&tr,&[a]);let mut b=a;
            match field {0=>b.output.buffer+=1,1=>b.output.offset+=1,2=>b.output.range+=1,3=>b.output.res_words[3]=7,
                4=>b.output.address_words=Some([1,2,3]),5=>b.output.mark_word=Some(4),6=>b.output.bias+=1,7=>b.output.bound_size+=1,_=>b.output.placement=Placement::Snapshot}
            let n=m.observe(&tr,&[b]);assert_eq!(n.same_recipe,1);assert_eq!(n.same_output,0);assert!(n.changed.into_iter().any(|x|x!=0));
        }
        let mut m=Memo::new();m.observe(&tr,&[a]);let mut b=a;b.recipe.flags|=16;
        let n=m.observe(&tr,&[b]);assert_eq!((n.same_recipe,n.same_output,n.same_both),(0,1,0),"same output is independent of recipe equality");
        b.recipe.input=Input::Descriptor(Vsharp::decode(&[0;4]));m.observe(&tr,&[b]);
        if let Input::Descriptor(ref mut v)=b.recipe.input {v.raw[3]=1;}
        assert_eq!(m.observe(&tr,&[b]).same_recipe,0,"every raw descriptor word included");
    }
    #[test]
    fn buffer_recipe_census_histograms_require_known_bindings_and_count_changed_bindings() {
        let tr=Arc::new(1);let a:Vec<_>=(0..6).map(fact).collect();
        for changed in 0..=6 {
            let mut m=Memo::new();m.observe(&tr,&a);let mut b=a.clone();for f in b.iter_mut().take(changed) {f.output.range+=1;}
            let n=m.observe(&tr,&b);assert_eq!(n.unknown,0);assert_eq!(n.output_changes,changed);
            assert_eq!(bucket(n.output_changes),match changed {0=>0,1=>1,2|3=>2,_=>3});
        }
        let mut m=Memo::new();m.observe(&tr,&a[..1]);let n=m.observe(&tr,&a);assert_eq!((n.known,n.unknown),(1,5));
        assert!(m.observe(&tr,&[a[0],a[0]]).duplicate_keys,"ambiguous keys do not invent an unchanged phase");
    }
    #[test]
    fn buffer_recipe_census_weak_translation_and_retained_payload_budget() {
        let tr=Arc::new(1);let weak=Arc::downgrade(&tr);let mut m=Memo::new();m.observe(&tr,&[fact(0)]);drop(tr);assert!(weak.upgrade().is_none());
        assert_eq!(m.observe(&Arc::new(1),&[fact(0)]).unknown,1);
        let many:Vec<_>=(0..(BYTES/std::mem::size_of::<Fact<u64>>()+1) as u32).map(fact).collect();
        assert!(m.observe(&Arc::new(2),&many).oversized);
        let owners:Vec<_>=(0..70).map(Arc::new).collect();
        for o in &owners {m.observe(o,&[fact(0)]);assert!(m.bytes<=BYTES);assert!(m.entries.len()<=64);}
        assert_eq!(m.observe(&owners[0],&[fact(0)]).unknown,1,"old translation evicted");
    }
}
