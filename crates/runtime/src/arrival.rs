//! Opt-in arrival diagnostics. Observes reads and the GPU bindings; never changes guest data.
use parking_lot::Mutex;
use std::{cell::Cell, collections::HashSet, io::Write, sync::{OnceLock, atomic::{AtomicU64, Ordering}}, time::Instant};

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_ARRIVAL_TRACE").ok().as_deref() == Some("1"))
}
fn hex(s: &str) -> Option<u64> { u64::from_str_radix(s.trim().trim_start_matches("0x"),16).ok() }
pub fn image() -> u64 {
    static BASE: OnceLock<u64> = OnceLock::new();
    *BASE.get_or_init(|| std::env::var("DS_ARRIVAL_IMAGE").ok().and_then(|s| hex(&s)).unwrap_or(0))
}
fn ranges() -> &'static [(u64,u64)] {
    static R: OnceLock<Vec<(u64,u64)>> = OnceLock::new();
    R.get_or_init(|| std::env::var("DS_ARRIVAL_BUFFERS").unwrap_or_default().split(',').filter_map(|s| {
        let (a,n)=s.split_once('+')?; Some((hex(a)?,hex(n)?))
    }).collect())
}
pub fn overlaps(a:u64,n:u64,b:u64,m:u64) -> bool { n!=0 && m!=0 && a < b.saturating_add(m) && b < a.saturating_add(n) }
pub fn buffer_watched(a:u64,n:u64) -> bool { ranges().iter().any(|&(b,m)| overlaps(a,n,b,m)) }
static IMAGE_SPAN: AtomicU64 = AtomicU64::new(0);
pub fn image_span(n:u64) { IMAGE_SPAN.fetch_max(n,Ordering::Relaxed); }
pub fn stamp() -> f64 { crate::log::elapsed_ms() }
pub fn flip() -> u64 { crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed)+1 }
struct Output { file: std::io::BufWriter<std::fs::File>, bytes:usize, dropped:usize }
static OUT: Mutex<Option<Output>>=Mutex::new(None);
#[derive(Default)]
struct BeforeMark { open:std::collections::HashMap<u64,serde_json::Value>, done:std::collections::VecDeque<(f64,Vec<serde_json::Value>)> }
static BEFORE:OnceLock<Mutex<BeforeMark>>=OnceLock::new();
fn before()-> &'static Mutex<BeforeMark>{BEFORE.get_or_init(||Mutex::new(BeforeMark::default()))}

pub fn record(mut v:serde_json::Value) {
    if !enabled() { return; }
    if v.get("at_ms").is_none(){v["at_ms"]=stamp().into();v["flip"]=flip().into();v["thread"]=std::thread::current().name().unwrap_or("?").into();}
    let kind=v["kind"].as_str().unwrap_or("");
    if kind.starts_with("read-") && EPOCH.load(Ordering::Acquire)==0 {
        let mut before=before().lock();
        if EPOCH.load(Ordering::Acquire)==0 {
            let id=v["id"].as_u64().unwrap_or(0);let at=v["at_ms"].as_f64().unwrap_or(0.);
            if kind=="read-request"{before.open.insert(id,v);}
            else{
                let mut pair=Vec::new();if let Some(request)=before.open.remove(&id){pair.push(request);}pair.push(v);
                before.done.push_back((at,pair));
                // Fifteen seconds tolerates picture-cue/control latency; analysis selects -10 s.
                while before.done.front().is_some_and(|(t,_)|*t<at-15_000.){before.done.pop_front();}
            }
            return;
        }
    }
    let mut out=OUT.lock();
    if out.is_none() {
        let Some(dir)=crate::run_dir() else {return};
        let Ok(f)=std::fs::OpenOptions::new().create(true).append(true).open(dir.join("arrival.jsonl")) else {return};
        *out=Some(Output{file:std::io::BufWriter::with_capacity(128<<10,f),bytes:0,dropped:0});
    }
    let o=out.as_mut().unwrap();
    if o.bytes>=256<<20 {o.dropped+=1;return;}
    let mut bytes=serde_json::to_vec(&v).unwrap_or_default(); bytes.push(b'\n');
    if o.file.write_all(&bytes).is_ok() {o.bytes+=bytes.len();}
}
pub fn flush() {
    let mut g=OUT.lock();
    if let Some(o)=g.as_mut() { let _=o.file.flush(); if o.dropped!=0 {crate::warn!("arrival: {} records dropped at 256 MiB",o.dropped);} }
}
thread_local! { static REQUESTED:Cell<Option<Instant>>=const {Cell::new(None)}; }
pub struct Requested(Option<Instant>);
impl Requested { pub fn new(at:Instant)->Self { Self(REQUESTED.with(|c| c.replace(Some(at)))) } }
impl Drop for Requested {fn drop(&mut self){REQUESTED.with(|c| c.set(self.0));}}
static READ_ID:AtomicU64=AtomicU64::new(1);
pub struct Read(Option<(u64,Instant)>);
impl Read {
    pub fn begin(stage:&str,what:impl FnOnce()->String,dest:u64,size:u64,offset:u64)->Self {
        if !enabled(){return Self(None);}
        let now=Instant::now();let id=READ_ID.fetch_add(1,Ordering::Relaxed);
        let requested=REQUESTED.with(|c|c.get()).unwrap_or(now);
        record(serde_json::json!({"kind":"read-request","id":id,"stage":stage,"what":what(),"destination":dest,"size":size,"offset":offset,
            "requested_ms":stamp()-now.saturating_duration_since(requested).as_secs_f64()*1000.,
            "lighting_image_overlap":(IMAGE_SPAN.load(Ordering::Relaxed)!=0).then(||overlaps(dest,size,image(),IMAGE_SPAN.load(Ordering::Relaxed))),"lighting_buffer_overlap":buffer_watched(dest,size)}));
        Self(Some((id,now)))
    }
    pub fn finish(mut self,result:impl std::fmt::Debug) {if let Some((id,at))=self.0.take(){record(serde_json::json!({"kind":"read-finish","id":id,"duration_ms":at.elapsed().as_secs_f64()*1000.,"result":format!("{result:?}")}));}}
}
impl Drop for Read {fn drop(&mut self){if let Some((id,at))=self.0.take(){record(serde_json::json!({"kind":"read-finish","id":id,"duration_ms":at.elapsed().as_secs_f64()*1000.,"result":"scope returned (see API result)"}));}}}
#[derive(Clone)]
pub struct Mark {pub id:u64,pub label:String,pub frame:Option<u64>,seen:HashSet<(u64,u64)>}
#[cfg(test)]
pub(crate) fn fixture_mark() -> Mark {
    Mark { id: 0, label: "fixture".into(), frame: Some(0), seen: HashSet::new() }
}
static MARK:Mutex<Option<Mark>>=Mutex::new(None);
static EPOCH:AtomicU64=AtomicU64::new(0);
pub fn mark(label:&str)->Result<Mark,String>{
    if !enabled(){return Err("DS_ARRIVAL_TRACE=1 required".into());}
    let label:String=label.chars().filter(|c|c.is_ascii_alphanumeric()||*c=='_'||*c=='-').take(40).collect();
    if label.is_empty(){return Err("empty arrival mark".into());}
    let mut before=before().lock();
    let m=Mark{id:EPOCH.fetch_add(1,Ordering::AcqRel)+1,label,frame:None,seen:HashSet::new()};
    let mut buffered:Vec<_>=before.done.drain(..).flat_map(|(_,v)|v).collect();buffered.extend(before.open.drain().map(|(_,v)|v));drop(before);
    *MARK.lock()=Some(m.clone());for event in buffered{record(event);}
    record(serde_json::json!({"kind":"mark","id":m.id,"label":m.label}));flush();Ok(m)
}
pub fn buffers_active()->bool {
    enabled() && MARK.lock().as_ref().is_some_and(|m|m.frame.is_none_or(|f|flip()<=f))
}
pub fn take_shader(addr:u64)->Option<Mark>{
    if !buffers_active(){return None;}
    let mut g=MARK.lock();let m=g.as_mut()?;
    if !m.seen.insert((addr,0)){return None;}m.frame=Some(flip());Some(m.clone())
}
pub fn take_buffer(base:u64,n:u64)->Option<Mark>{
    if !enabled()||!buffer_watched(base,n){return None;}
    let mut g=MARK.lock();let m=g.as_mut()?;let f=flip();
    if m.frame.is_some_and(|x|f>x){return None;}
    if !m.seen.insert((base,n)){return None;}
    m.frame=Some(f);Some(m.clone())
}
#[cfg(test)]mod tests{
    use super::*;
    #[test]fn nested_read_request_times_restore_the_submission_context(){
        let first=Instant::now();let _outer=Requested::new(first);
        assert_eq!(REQUESTED.with(|c|c.get()),Some(first));
        {let next=Instant::now();let _inner=Requested::new(next);assert_eq!(REQUESTED.with(|c|c.get()),Some(next));}
        assert_eq!(REQUESTED.with(|c|c.get()),Some(first));
    }
    #[test]fn range_end_is_exclusive_and_overflow_does_not_wrap(){
        assert!(!overlaps(10,5,15,3));assert!(overlaps(10,6,15,3));assert!(!overlaps(10,0,10,3));
        assert!(overlaps(u64::MAX-3,8,u64::MAX-2,1));assert!(!overlaps(u64::MAX-3,8,0,2));
    }
}

/// Per-layer byte statistics; the raw files retain compressed payloads for decoding later.
pub fn layer_stats(raw:&[u8],stride:usize)->Result<Vec<serde_json::Value>,String>{
    if stride==0 || raw.len()%stride!=0{return Err("partial/empty layer stride".into());}
    Ok(raw.chunks_exact(stride).enumerate().map(|(layer,b)|{
        let zeros=b.iter().filter(|&&x|x==0).count();
        let hash=b.iter().fold(0xcbf29ce484222325u64,|h,&x|(h^x as u64).wrapping_mul(0x100000001b3));
        serde_json::json!({"layer":layer,"bytes":b.len(),"zero_bytes":zeros,"mean_byte":b.iter().map(|&x|x as u64).sum::<u64>() as f64/b.len() as f64,"fnv64":format!("{hash:016x}")})
    }).collect())
}
#[cfg(test)] mod layer_tests {
    #[test]fn every_layer_including_the_last_is_reported(){
        let mut raw=vec![0;10*16];raw[9*16]=7;raw[3*16+5]=19;
        let s=super::layer_stats(&raw,16).unwrap();assert_eq!(s.len(),10);
        assert_eq!(s[9]["zero_bytes"],15);assert_eq!(s[0]["zero_bytes"],16);assert_eq!(s[3]["zero_bytes"],15);
        assert!(super::layer_stats(&raw[..159],16).is_err());assert!(super::layer_stats(&raw,0).is_err());
    }
}

#[cfg(gpu_vulkan)]
static IMAGE_HANDLES:OnceLock<Mutex<std::collections::HashMap<u64,serde_json::Value>>>=OnceLock::new();
#[cfg(gpu_vulkan)]fn image_handles()-> &'static Mutex<std::collections::HashMap<u64,serde_json::Value>>{IMAGE_HANDLES.get_or_init(||Mutex::new(std::collections::HashMap::new()))}
#[cfg(gpu_vulkan)]
pub fn register_image(handle:u64,base:u64,span:u64,detail:String){
    if !enabled(){return;}let mut m=image_handles().lock();
    if base==image(){m.insert(handle,serde_json::json!({"base":base,"span":span,"detail":detail}));}
    else{m.remove(&handle);}
}
#[cfg(gpu_vulkan)]pub fn forget_image(handle:u64){if enabled(){image_handles().lock().remove(&handle);}}
#[cfg(gpu_vulkan)]pub fn image_handle_watched(handle:u64)->bool{enabled()&&image_handles().lock().contains_key(&handle)}
#[cfg(gpu_vulkan)]pub fn image_copy(handle:u64,kind:&str,regions:serde_json::Value){
    let info=image_handles().lock().get(&handle).cloned();
    if let Some(info)=info{record(serde_json::json!({"kind":kind,"image_handle":handle,"image":info,"regions":regions,"time_kind":"command-recorded"}));}
}
