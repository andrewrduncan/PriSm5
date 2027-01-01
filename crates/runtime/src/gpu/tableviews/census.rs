//! Counter only. Two bounded metadata models (64+ and 16+) observe the ORIGINAL result.
//! No HeldView/native resource is retained, no result returned, no image lookup added.
use super::{Kind,LEAST,KEPT};
use super::super::{desc::Tsharp,hal};
use std::sync::atomic::{AtomicU64,Ordering::Relaxed};
const BYTES:usize=4*1024*1024; // each model, payload at rest
const BINS:usize=8;
const NAMES:[&str;BINS]=["0","1-3","4-7","8-15","16-31","32-63","64-127","128+"];
fn bin(n:usize)->usize {match n {0=>0,1..=3=>1,4..=7=>2,8..=15=>3,16..=31=>4,32..=63=>5,64..=127=>6,_=>7}}
struct Entry {kind:Kind,none:hal::ImageView,count:usize,words:Vec<[u32;8]>,output:Vec<[u64;3]>}
impl Entry {fn bytes(&self)->usize {self.words.len()*32+self.output.len()*24}}
struct Model {map:super::super::fx::Map<u64,Entry>,bytes:usize,min:usize}
#[derive(Default,Debug)]
struct Note {eligible:bool,input_hit:bool,equal_output:bool,different_output:bool,cleared:usize,oversized:bool}
impl Model {
    fn new(min:usize)->Self {Self {map:Default::default(),bytes:0,min}}
    fn observe(&mut self,raw_len:usize,key:u64,kind:Kind,none:hal::ImageView,count:usize,words:&[[u32;8]],output:Option<&[[u64;3]]>)->Note {
        let mut n=Note::default();
        if raw_len<self.min||words.is_empty() {return n;}
        n.eligible=true;
        if let Some(old)=self.map.get(&key) {
            n.input_hit=(old.kind,old.none,old.count)==(kind,none,count)&&old.words==words;
            if n.input_hit {
                if let Some(output)=output {n.equal_output=old.output==output;n.different_output=!n.equal_output;}
            }
        }
        let Some(output)=output else {
            if self.map.len()>=KEPT&&!self.map.contains_key(&key) {n.cleared=self.map.len();self.map.clear();self.bytes=0;}
            if let Some(old)=self.map.remove(&key) {self.bytes-=old.bytes();}
            return n;
        };
        if n.equal_output {return n;}
        let Some(bytes)=words.len().checked_mul(32).and_then(|a|output.len().checked_mul(24).and_then(|b|a.checked_add(b))).filter(|&v|v<=BYTES) else {n.oversized=true;if let Some(old)=self.map.remove(&key) {self.bytes-=old.bytes();}return n;};
        if let Some(old)=self.map.remove(&key) {self.bytes-=old.bytes();}
        // The real memo clears ALL at32, rather than LRU. Model the same pressure.
        if self.map.len()>=KEPT||self.bytes+bytes>BYTES {n.cleared=self.map.len();self.map.clear();self.bytes=0;}
        self.map.insert(key,Entry {kind,none,count,words:words.to_vec(),output:output.to_vec()});self.bytes+=bytes;
        n
    }
}
struct Models {old:Model,small:Model}
impl Models {fn new()->Self {Self {old:Model::new(LEAST),small:Model::new(16)}}}
thread_local! {static MODELS:std::cell::RefCell<Models>=std::cell::RefCell::new(Models::new());}
// Per raw-length bin: calls, success, active entries, declared slots,
// old64 input/equal/different, mixed16 input/equal/different, old-hit/mixed-miss on64+.
static COUNTS:[[AtomicU64;11];BINS]=[const {[const {AtomicU64::new(0)};11]};BINS];
static ACTIVE:[AtomicU64;BINS]=[const {AtomicU64::new(0)};BINS];
static EXTRA:[AtomicU64;7]=[const {AtomicU64::new(0)};7]; // clipped, clear64, clear16, too large64/16, cap-censored, calls
static FIRST:AtomicU64=AtomicU64::new(u64::MAX);
static LAST:AtomicU64=AtomicU64::new(0);
pub(crate) fn observe(kind:Kind,none:hal::ImageView,count:usize,entries:&[Option<Tsharp>],frame:u64,infos:Option<&[hal::ImageBinding]>) {
    let b=bin(entries.len());let active=entries.len().min(count);
    COUNTS[b][0].fetch_add(1,Relaxed);COUNTS[b][1].fetch_add(infos.is_some() as u64,Relaxed);
    COUNTS[b][2].fetch_add(active as u64,Relaxed);COUNTS[b][3].fetch_add(count as u64,Relaxed);
    ACTIVE[bin(active)].fetch_add(1,Relaxed);EXTRA[0].fetch_add((entries.len()!=active) as u64,Relaxed);EXTRA[6].fetch_add(1,Relaxed);
    FIRST.fetch_min(frame,Relaxed);LAST.fetch_max(frame,Relaxed);
    if entries.len()<16||active==0 {return;}
    // Avoid allocating the request itself beyond the model's payload limit.
    if active.checked_mul(32).and_then(|n|count.checked_mul(24).and_then(|m|n.checked_add(m))).is_none_or(|n|n>BYTES) {
        EXTRA[5].fetch_add(1,Relaxed);return;
    }
    let bound=&entries[..active];let words:Vec<_>=bound.iter().map(super::words).collect();
    let output:Option<Vec<_>>=infos.map(|v|v.iter().map(hal::binding_key).collect());
    let key=super::place(&kind,count,bound);
    let (a,c)=MODELS.with_borrow_mut(|m| {
        let a=m.old.observe(entries.len(),key,kind,none,count,&words,output.as_deref());
        let c=m.small.observe(entries.len(),key,kind,none,count,&words,output.as_deref());(a,c)
    });
    for (start,n) in [(4,&a),(7,&c)] {
        COUNTS[b][start].fetch_add(n.input_hit as u64,Relaxed);COUNTS[b][start+1].fetch_add(n.equal_output as u64,Relaxed);COUNTS[b][start+2].fetch_add(n.different_output as u64,Relaxed);
    }
    COUNTS[b][10].fetch_add((a.input_hit&&!c.input_hit) as u64,Relaxed);
    for (i,v) in [(1,a.cleared as u64),(2,c.cleared as u64),(3,a.oversized as u64),(4,c.oversized as u64)] {EXTRA[i].fetch_add(v,Relaxed);}
}
pub(super) fn line()->String {
    let load=|v:&AtomicU64|v.load(Relaxed);if load(&EXTRA[6])==0 {return String::new();}
    let mut s=format!("    table-size CENSUS ONLY (table_memo3): frames {}..{}, {} calls, raw/active length bins below; production threshold STILL{LEAST}; 32-key clear-all metadata models, no native view validity/lifetime proof\n",load(&FIRST),load(&LAST),load(&EXTRA[6]));
    for i in 0..BINS {
        let c=COUNTS[i].each_ref().map(load);if c[0]==0&&load(&ACTIVE[i])==0 {continue;}
        s+=&format!("      entries {}: raw calls {}, active-length calls {}, success {}, active slots {}, declared slots {}; old64 input/equal/different {:?}, mixed16 {:?}; old hit lost in mixed {}\n",NAMES[i],c[0],load(&ACTIVE[i]),c[1],c[2],c[3],&c[4..7],&c[7..10],c[10]);
    }
    s+=&format!("      raw clipped to declaration {}, metadata entries cleared64/16 {:?}, oversized64/16 {:?}, request cap-censored {}; {BYTES} retained payload bytes/model/thread; same output compares ALL numeric binding keys, not native object identity; ORIGINAL result/side effects ALWAYS used\n",load(&EXTRA[0]),[load(&EXTRA[1]),load(&EXTRA[2])],[load(&EXTRA[3]),load(&EXTRA[4])],load(&EXTRA[5]));s
}

#[cfg(all(test,gpu_vulkan))]
mod tests {
    use super::*;
    use ash::vk::Handle;
    use rdna::translate::{ImageDim,NumClass};
    const KIND:Kind=(ImageDim::D2,NumClass::Float,false);
    fn request(m:&mut Model,n:usize,key:u64,w:&[[u32;8]],o:Option<&[[u64;3]]>)->Note {m.observe(n,key,KIND,hal::ImageView::from_raw(1),o.map_or(16,|x|x.len()),w,o)}
    #[test]
    fn table_size_census_never_calls_small_inputs_old64_hits() {
        let w=vec![[0;8];16];let o=vec![[1,2,3];16];let (mut a,mut b)=(Model::new(64),Model::new(16));
        assert!(!request(&mut a,16,1,&w,Some(&o)).eligible);assert!(a.map.is_empty());
        assert!(!request(&mut b,16,1,&w,Some(&o)).input_hit);
        let n=request(&mut b,16,1,&w,Some(&o));assert!(n.input_hit&&n.equal_output);
        let mut changed=o.clone();changed[15][2]+=1;
        let n=request(&mut b,16,1,&w,Some(&changed));assert!(n.input_hit&&!n.equal_output&&n.different_output,"all binding-key words compared");
        let mut changed_words=w.clone();changed_words[1][7]=1;
        assert!(!request(&mut b,16,1,&changed_words,Some(&o)).input_hit,"full input check despite same sampled hash");
        assert!(request(&mut b,16,1,&changed_words,None).input_hit);assert!(b.map.is_empty(),"failed original retires this metadata entry");
    }
    #[test]
    fn table_size_census_models_small_tables_displacing_large_ones() {
        let (mut old,mut mixed)=(Model::new(64),Model::new(16));let w=vec![[0;8];64];let o=vec![[1,2,3];64];
        request(&mut old,64,0,&w,Some(&o));request(&mut mixed,64,0,&w,Some(&o));
        for key in 1..=32 {request(&mut old,16,key,&w[..16],Some(&o[..16]));request(&mut mixed,16,key,&w[..16],Some(&o[..16]));}
        assert!(request(&mut old,64,0,&w,Some(&o)).input_hit);assert!(!request(&mut mixed,64,0,&w,Some(&o)).input_hit);
        assert!(mixed.map.len()<=KEPT&&mixed.bytes<=BYTES);
    }
    #[test]
    fn table_size_census_bounds_payload_and_classifies_boundaries() {
        assert_eq!([0,1,3,4,7,8,15,16,31,32,63,64,127,128].map(bin),[0,1,1,2,2,3,3,4,4,5,5,6,6,7]);
        let mut m=Model::new(16);let w=vec![[0;8];16];let o=vec![[0;3];BYTES/24+1];
        assert!(request(&mut m,16,0,&w,Some(&o)).oversized);assert!(m.map.is_empty());
        assert!(!request(&mut m,16,0,&[],Some(&[])).eligible);
    }
}
