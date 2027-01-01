//! Observation only: original image-hazard work and answer are always used.
use super::super::{images::ImageKey,desc::Tsharp,fx};
use std::mem::size_of;
const KEPT:usize=64;
const BYTES:usize=1<<20;
#[derive(Clone,PartialEq,Eq,Hash,Default)]
pub(super) struct Request {
    pub attachments:Vec<ImageKey>,
    pub stages:Vec<usize>,
    pub textures:Vec<(Tsharp,bool)>,
}
#[derive(Clone,PartialEq,Eq,Default)]
pub(super) struct Stamp {pub global:[u64;10],pub bases:Vec<u32>}
struct Entry {request:Request,after:Stamp,stable:bool,keys:Vec<ImageKey>,pending:bool}
impl Entry {
    fn bytes(&self)->usize {payload(&self.request,&self.after,self.keys.len()).unwrap_or(usize::MAX)}
}
fn payload(r:&Request,s:&Stamp,keys:usize)->Option<usize> {
    r.attachments.len().checked_add(keys)?.checked_mul(size_of::<ImageKey>())?
        .checked_add(r.stages.len().checked_mul(size_of::<usize>())?)?
        .checked_add(r.textures.len().checked_mul(size_of::<(Tsharp,bool)>())?)?
        .checked_add(s.bases.len().checked_mul(size_of::<u32>())?)
}
#[derive(Default,Debug)]
struct Note {repeated:bool,rank:usize,strict:bool,equal:bool,global_changed:[bool;10],base_changed:bool,moved_during:bool,evicted:usize,censored:bool,collision:bool}
#[derive(Default)]
struct Model {entries:fx::Map<u64,Entry>,lru:Vec<u64>,bytes:usize}
impl Model {
    fn observe(&mut self,hash:u64,request:Request,before:Stamp,after:Stamp,keys:&[ImageKey],pending:bool)->Note {
        let mut n=Note {moved_during:before!=after,..Default::default()};
        if let Some(old)=self.entries.get(&hash) {
            if old.request==request {
                n.repeated=true;
                n.rank=self.lru.iter().position(|&h|h==hash).unwrap()+1;
                n.equal=old.pending==pending&&old.keys==keys;
                n.global_changed=std::array::from_fn(|i|old.after.global[i]!=before.global[i]);
                n.base_changed=old.after.bases!=before.bases;
                n.strict=old.stable&&!n.moved_during&&old.after==before;
            } else {n.collision=true;}
        }
        if let Some(old)=self.entries.remove(&hash) {self.bytes-=old.bytes();self.lru.retain(|&h|h!=hash);}
        let Some(bytes)=payload(&request,&after,keys.len()).filter(|&n|n<=BYTES) else {n.censored=true;return n;};
        while self.entries.len()>=KEPT||self.bytes+bytes>BYTES {
            let h=self.lru.pop().expect("over capacity implies a retained entry");
            self.bytes-=self.entries.remove(&h).unwrap().bytes();n.evicted+=1;
        }
        self.entries.insert(hash,Entry {request,after,stable:!n.moved_during,keys:keys.to_vec(),pending});
        self.lru.insert(0,hash);self.bytes+=bytes;n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key(n:u64)->ImageKey {ImageKey {base:n,format:super::super::super::hal::Format::R8_UNORM,width:16,height:16,layers:1,levels:1,ty3d:false,cube:false,samples:1}}
    fn req(n:u32)->Request {Request {attachments:vec![key(1)],stages:vec![1],textures:vec![(Tsharp::decode(&[n;8]),false)]}}
    fn stamp()->Stamp {Stamp {global:[1;10],bases:vec![1]}}
    #[test]
    fn hazard_census_observes_full_original_output_and_epoch_changes() {
        let mut m=Model::default();let r=req(1);let s=stamp();let keys=vec![key(1),key(2)];
        assert!(!m.observe(1,r.clone(),s.clone(),s.clone(),&keys,false).repeated);
        let n=m.observe(1,r.clone(),s.clone(),s.clone(),&keys,false);assert!(n.repeated&&n.strict&&n.equal);
        let mut different=keys.clone();different[1].width+=1;
        let n=m.observe(1,r.clone(),s.clone(),s.clone(),&different,false);assert!(n.strict&&!n.equal,"all output fields checked");
        let n=m.observe(1,r.clone(),s.clone(),s.clone(),&different,true);assert!(n.strict&&!n.equal,"boolean checked as well");
        for i in 0..10 {
            let mut next=s.clone();next.global[i]+=1;
            let n=m.observe(1,r.clone(),next.clone(),next,&different,true);
            assert!(n.repeated&&!n.strict&&n.global_changed[i],"each observed global epoch participates");
            m.observe(1,r.clone(),s.clone(),s.clone(),&different,true);
        }
        let mut moved=s.clone();moved.global[2]+=1;
        let n=m.observe(1,r.clone(),moved.clone(),moved.clone(),&different,true);assert!(n.repeated&&n.equal&&!n.strict&&n.global_changed[2]);
        let n=m.observe(1,r.clone(),moved.clone(),s.clone(),&different,true);assert!(n.moved_during&&!n.strict);
        let n=m.observe(1,r.clone(),s.clone(),s.clone(),&different,true);assert!(!n.strict,"previous query moved, even with equal final stamp");
        let mut base=s.clone();base.bases[0]+=1;
        let n=m.observe(1,r,base.clone(),base,&different,true);assert!(n.base_changed&&!n.strict);
    }
    #[test]
    fn hazard_census_live_hook_preserves_original_query_and_off_does_not_observe() {
        use super::super::super::tune;
        let sc=scope();let before=COUNTS[sc][0].load(Relaxed);
        let mut keys=vec![key(0x6A_1000_0000)];let expected=keys.clone();
        assert!(tune::set("hazard_census",0));
        assert!(!super::super::image_hazards(&[],&mut keys));assert_eq!(keys,expected);
        assert_eq!(COUNTS[sc][0].load(Relaxed),before,"off does not observe");
        MODEL.with_borrow_mut(|m|*m=Model::default());
        let same=COUNTS[sc][6].load(Relaxed);
        assert!(tune::set("hazard_census",1));
        for _ in 0..2 {assert!(!super::super::image_hazards(&[],&mut keys));assert_eq!(keys,expected);}
        assert_eq!(COUNTS[sc][0].load(Relaxed),before+2);
        assert_eq!(COUNTS[sc][6].load(Relaxed),same+1,"original equal output observed, never substituted");
        assert!(tune::set("hazard_census",0));
    }
    #[test]
    fn hazard_census_checks_inputs_despite_hash_collision_and_bounds_retention() {
        let mut m=Model::default();let s=stamp();let r=req(1);
        m.observe(1,r.clone(),s.clone(),s.clone(),&[],false);
        let mut changed=r.clone();changed.textures[0].1=true;
        let n=m.observe(1,changed,s.clone(),s.clone(),&[],false);assert!(!n.repeated&&n.collision);
        let mut changed=r.clone();changed.textures[0].0.width+=1;
        assert!(!m.observe(1,changed,s.clone(),s.clone(),&[],false).repeated,"decoded fields count even if raw bytes agree");
        let mut changed=r.clone();changed.stages[0]=0;
        assert!(!m.observe(1,changed,s.clone(),s.clone(),&[],false).repeated,"stage boundaries matter");
        let mut changed=r.clone();changed.attachments[0].height+=1;
        assert!(!m.observe(1,changed,s.clone(),s.clone(),&[],false).repeated,"attachment fields matter");
        for i in 0..64 {m.observe(i,req(i as u32),s.clone(),s.clone(),&[],false);}
        assert_eq!(m.entries.len(),64);
        let n=m.observe(0,req(0),s.clone(),s.clone(),&[],false);assert_eq!(n.rank,64);
        assert_eq!(m.observe(0,req(0),s.clone(),s.clone(),&[],false).rank,1);
        assert_eq!(m.observe(100,req(100),s.clone(),s.clone(),&[],false).evicted,1);
        assert!(m.bytes<=BYTES);
        let huge=vec![key(3);BYTES/size_of::<ImageKey>()+1];
        let n=m.observe(100,req(100),s.clone(),s,&huge,false);assert!(n.censored);assert!(!m.entries.contains_key(&100));
    }
}

use std::sync::atomic::{AtomicU64,Ordering::Relaxed};
thread_local! {static MODEL:std::cell::RefCell<Model>=std::cell::RefCell::new(Model::default());}
const SCOPES:[&str;3]=["gpu-gfx","compute queues","other recording threads"];
// calls, empty, censored, new, same input, strict, strict equal/different, equal any epoch,
// state moved within query, evictions, hash collision, strict equal rank<=4/16/64, state changed.
static COUNTS:[[AtomicU64;16];3]=[const {[const {AtomicU64::new(0)};16]};3];
static SIZES:[[AtomicU64;5];3]=[const {[const {AtomicU64::new(0)};5]};3];
static CHANGED:[[AtomicU64;11];3]=[const {[const {AtomicU64::new(0)};11]};3];
const EPOCHS:[&str;11]=["lookup","GPU images","pending set","pending count","GPU bases","depth_views","pending_set","key_lists","native lease","ms_real","per-base"];
fn scope()->usize {let t=std::thread::current();match t.name().unwrap_or("") {"gpu-gfx"=>0,n if n.starts_with("gpu-acb")=>1,_=>2}}
pub(super) struct Ticket {request:Request,before:Stamp,scope:usize}
/// Called only when the diagnosis switch was on at entry. No image lookup/lock/resource stamp.
pub(super) fn begin(stages:&[&super::Prepared],attachments:&[ImageKey])->Option<Ticket> {
    let sc=scope();COUNTS[sc][0].fetch_add(1,Relaxed);
    let mut count=0usize;
    for p in stages {count=count.saturating_add(super::stage_textures(p).take(BYTES/size_of::<(Tsharp,bool)>()+1).count());}
    if count==0&&attachments.is_empty() {COUNTS[sc][1].fetch_add(1,Relaxed);return None;}
    let maxkeys=count.checked_add(attachments.len());
    let need=maxkeys.and_then(|n|n.checked_add(attachments.len()))
        .and_then(|n|n.checked_mul(size_of::<ImageKey>()))
        .and_then(|n|count.checked_mul(size_of::<(Tsharp,bool)>()+size_of::<u32>()).and_then(|a|n.checked_add(a)))
        .and_then(|n|stages.len().checked_mul(size_of::<usize>()).and_then(|a|n.checked_add(a)));
    if need.is_none_or(|n|n>BYTES) {
        COUNTS[sc][2].fetch_add(1,Relaxed);
        // A censored request must not leave an apparently continuous observation stream.
        MODEL.with_borrow_mut(|m|*m=Model::default());return None;
    }
    let global=super::super::images::hazard_census_epoch();
    let mut request=Request {attachments:attachments.to_vec(),stages:Vec::with_capacity(stages.len()),textures:Vec::with_capacity(count)};
    let mut bases=Vec::with_capacity(count);
    for p in stages {
        for(t,written)in super::stage_textures(p) {
            let mut fact=*t;fact.raw=super::super::images::memo_raw(t);
            request.textures.push((fact,written));
            bases.push(super::super::images::hazard_census_base(t));
        }
        request.stages.push(request.textures.len());
    }
    Some(Ticket {request,before:Stamp {global,bases},scope:sc})
}
/// Only observes the ORIGINAL ordered keys and boolean. No cached answer can be returned.
pub(super) fn finish(t:Option<Ticket>,stages:&[&super::Prepared],keys:&[ImageKey],pending:bool) {
    let Some(t)=t else{return;};let sc=t.scope;
    let mut bases=Vec::with_capacity(t.request.textures.len());
    for p in stages {bases.extend(super::stage_textures(p).map(|(v,_)|super::super::images::hazard_census_base(v)));}
    let after=Stamp {bases,global:super::super::images::hazard_census_epoch()};
    use std::hash::{Hash,Hasher};let mut h=fx::FxHasher::default();t.request.hash(&mut h);let hash=h.finish();
    let (attachments,textures)=(t.request.attachments.len(),t.request.textures.len());
    let n=MODEL.with_borrow_mut(|m|m.observe(hash,t.request,t.before,after,keys,pending));
    let add=|i:usize,n:usize|{COUNTS[sc][i].fetch_add(n as u64,Relaxed);};
    for(i,v)in [(2,n.censored),(3,!n.repeated),(4,n.repeated),(5,n.strict),(6,n.strict&&n.equal),(7,n.strict&&!n.equal),(8,n.repeated&&n.equal),(9,n.moved_during),(11,n.collision),(12,n.strict&&n.equal&&n.rank<=4),(13,n.strict&&n.equal&&n.rank<=16),(14,n.strict&&n.equal&&n.rank<=64),(15,n.repeated&&(!n.strict))] {add(i,v as usize);}
    add(10,n.evicted);
    for(i,v)in [attachments,textures,keys.len(),pending as usize,if n.strict&&n.equal {keys.len()}else{0}].into_iter().enumerate() {SIZES[sc][i].fetch_add(v as u64,Relaxed);}
    if n.repeated {for(i,v)in n.global_changed.into_iter().chain([n.base_changed]).enumerate(){CHANGED[sc][i].fetch_add(v as u64,Relaxed);}}
}
pub(super) fn line()->String {
    let mut out=String::new();
    for sc in 0..3 {
        let c=COUNTS[sc].each_ref().map(|n|n.load(Relaxed));if c[0]==0 {continue;}
        let sz=SIZES[sc].each_ref().map(|n|n.load(Relaxed));let ch=CHANGED[sc].each_ref().map(|n|n.load(Relaxed));
        out+=&format!("    image-hazard CENSUS ONLY, {}: {} calls, {} empty, {} censored, {} new, {} same input; {} strict stable-state repeats ({} same ordered keys+boolean, {} DIFFERENT), {} equal output at any epoch; {} moved during query, {} evictions, {} hash collisions; strict equal at recency<=4/16/64 {:?}; same input without stable comparison {}; attachments/textures/output slots/pending/strict-equal output slots {:?}; changed since last same request {:?}\n",SCOPES[sc],c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7],c[8],c[9],c[10],c[11],&c[12..15],c[15],sz,ch);
    }
    if !out.is_empty() {out+=&format!("      epoch columns {:?}; original query/answer ALWAYS used; {KEPT} value requests and {BYTES} retained payload bytes/thread, bounded container overhead and request temporaries extra; no native resource kept, no whole-draw/held/stencil/clear-resolution safety proof, no time result from this window\n",EPOCHS);}
    out
}
