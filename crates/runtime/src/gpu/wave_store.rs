//! Archive completed handovers off the renderer and the pause's workers.
//! This owns no completion record: readiness comes from built-ahead.txt.
use parking_lot::Mutex;
use std::{collections::{BTreeSet,VecDeque},sync::{Arc,OnceLock,atomic::{AtomicBool,AtomicUsize,Ordering}}};

type Wanted=(u64,Option<(char,u64)>);
#[derive(Default)]
struct Wave { programs:BTreeSet<String>, wanted:Vec<Wanted>, hinted:bool }
#[derive(Default)]
struct Pending { current:Wave, sealed:VecDeque<Wave> }
static PENDING:Mutex<Pending>=Mutex::new(Pending{current:Wave{programs:BTreeSet::new(),wanted:Vec::new(),hinted:false},sealed:VecDeque::new()});
static ACTIVE:AtomicBool=AtomicBool::new(false);
static LAST:Mutex<Option<std::time::Instant>>=Mutex::new(None);
static PREFETCH:Mutex<Option<Arc<dsconfig::shader_waves::Store>>>=Mutex::new(None);
static EXPECTED:AtomicUsize=AtomicUsize::new(0);
static USED:Mutex<BTreeSet<(char,u64)>>=Mutex::new(BTreeSet::new());
#[cfg(test)]
pub(super) fn idle()->bool{
    let p=PENDING.lock();!ACTIVE.load(Ordering::Acquire) && p.current.programs.is_empty() && p.sealed.is_empty()
}
/// Called by the existing once-per-used-pipeline callbacks, never every draw/dispatch.
pub(super) fn used_key(kind:char,key:u64){if enabled(){USED.lock().insert((kind,key));}}

pub(super) fn start_read_ahead(){
    if !enabled(){return;}
    let Some(root)=super::precompile::store_dir() else{return};
    let Ok((title,version))=dsconfig::game::param_from(crate::game::source()) else{return};
    let Ok(store)=dsconfig::shader_waves::Store::open(&root,&title,&version) else{return};
    if store.waves().is_empty(){return;}
    let store=Arc::new(store);*PREFETCH.lock()=Some(store.clone());
    hint(store,0);
}
fn hint(store:Arc<dsconfig::shader_waves::Store>,ordinal:usize){
    let _=crate::thread::spawn_host("shader-wave-read",2<<20,Box::new(move||{
        if !super::buildfirst::low_priority(){return;}
        let _=store.prefetch_wave(ordinal,16<<20);
        if PREFETCH.lock().as_ref().is_none_or(|s|!Arc::ptr_eq(s,&store)){store.drop_hints();}
    }));
}
pub(super) fn prefetched(root:&std::path::Path,title:&str,version:&str)->Option<Arc<dsconfig::shader_waves::Store>>{
    PREFETCH.lock().as_ref().filter(|s|s.is_for(root,title,version)).cloned()
}
fn advance(programs:&BTreeSet<String>){
    let mut expected=PREFETCH.lock();let Some(store)=expected.as_ref() else{return};
    let ordinal=EXPECTED.load(Ordering::Relaxed);
    let signature=dsconfig::shader_waves::signature(&programs.iter().cloned().collect::<Vec<_>>()).ok();
    if store.expected_wave(ordinal).is_none_or(|w|w.late_singles || Some(&w.signature)!=signature.as_ref()){
        store.drop_hints();*expected=None;return;
    }
    EXPECTED.store(ordinal+1,Ordering::Relaxed);hint(store.clone(),ordinal+1);
}

pub(super) fn observe(programs:Vec<String>,wanted:Vec<Wanted>){
    if programs.is_empty() || !enabled(){return;}
    let mut p=PENDING.lock();p.current.programs.extend(programs);p.current.wanted.extend(wanted);
}
fn enabled()->bool {std::env::var("DS_SHADER_WAVES").ok().as_deref()!=Some("0")}

/// Called only once a set is quiet and the build pause has released the clock.
/// A failed/incomplete set is retained as singles; it never blocks a later set.
pub(super) fn seal(){
    if !enabled() || super::buildfirst::held(){return;}
    let fresh={
        let mut p=PENDING.lock();
        let fresh=!p.current.programs.is_empty();
        if !p.current.programs.is_empty(){
            let wave=std::mem::take(&mut p.current);
            if p.sealed.len()>=64 {p.sealed.pop_front();}
            p.sealed.push_back(wave);
        }
        if p.sealed.is_empty(){return;}
        fresh
    };
    let mut last=LAST.lock();
    if !fresh && last.is_some_and(|t|t.elapsed()<std::time::Duration::from_secs(30)){return;}
    if ACTIVE.swap(true,Ordering::AcqRel){return;}
    *last=Some(std::time::Instant::now());drop(last);
    if let Err(e)=crate::thread::spawn_host("shader-wave-store",4<<20,Box::new(||{
        struct Active;impl Drop for Active{fn drop(&mut self){ACTIVE.store(false,Ordering::Release);}}
        let _active=Active;
        if !super::buildfirst::low_priority(){return;}
        if super::buildfirst::held(){return;}
        let count=PENDING.lock().sealed.len();
        for _ in 0..count {
            if super::buildfirst::held() || super::shutting_down(){break;}
            let Some(mut wave)=PENDING.lock().sealed.pop_front() else{break};
            if !wave.hinted{advance(&wave.programs);wave.hinted=true;}
            let result=super::before_play::wave_keys(&wave.wanted).ok_or_else(||std::io::Error::other("wave not finished"))
                .and_then(|keys|super::pcache::archive_finished_wave(&wave.programs.iter().cloned().collect::<Vec<_>>(),&keys,clean_intermediate()));
            match result {
                Ok(r)=>crate::info!("shader wave archived: {} programs, {} native files, {} archive bytes, {} intermediate bytes removed",wave.programs.len(),r.native_files,r.archive_bytes,r.retired_bytes),
                Err(_)=>{PENDING.lock().sealed.push_back(wave);},
            }
        }
    })) {ACTIVE.store(false,Ordering::Release);crate::warn!("shader wave store worker: {e}");}
}

fn chosen(setting:&dsconfig::advanced::Setting,env:&str)->bool {
    match std::env::var(env).ok().as_deref(){Some("0")=>false,Some("1")=>true,_=>{
        crate::hdr::advanced_file().and_then(|p|setting.chosen_in(&p).map(str::to_owned)).as_deref().unwrap_or(setting.automatic)=="on"
    }}
}
pub(super) fn clean_intermediate()->bool {
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(||chosen(&dsconfig::advanced::CLEAN_SHADER_INTERMEDIATES,"DS_CLEAN_SHADER_INTERMEDIATES"))
}
pub(super) fn clean_old_versions()->bool {
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(||chosen(&dsconfig::advanced::OLD_SHADER_VERSIONS,"DS_CLEAN_OLD_SHADER_VERSIONS"))
}

/// No cleanup after a crash, a short failed launch or an incomplete handover.
pub(crate) fn finished_start(code:i32){
    if code==0 && enabled() && !ACTIVE.load(Ordering::Acquire){
        let keys=USED.lock().iter().copied().collect::<Vec<_>>();
        if !keys.is_empty(){
            match super::pcache::archive_late_singles(&keys,clean_intermediate()){
                Ok(r)=>crate::info!("late shader singles archived: {} native files, {} archive bytes, {} intermediate bytes removed",r.native_files,r.archive_bytes,r.retired_bytes),
                Err(e)=>crate::warn!("late shader singles kept: {e}"),
            }
        }
    }
    if code==0 && !ACTIVE.load(Ordering::Acquire) && clean_intermediate(){
        if let Err(e)=super::trcache::notes::retire(&[]){crate::warn!("intermediate shader files kept: {e}");}
        match super::pcache::cleanup_wave_intermediates(){
            Ok(n)=>crate::info!("stale wave transaction files: {n} bytes removed"),
            Err(e)=>crate::warn!("wave transaction files kept: {e}"),
        }
    }
    if code!=0 || super::FRAMES.load(Ordering::Relaxed)<120 || !enabled() || !clean_old_versions() || ACTIVE.load(Ordering::Acquire){return;}
    let p=PENDING.lock();
    if !p.current.programs.is_empty() || !p.sealed.is_empty(){return;}drop(p);
    match super::pcache::cleanup_old_versions(){
        Ok(r)=>crate::info!("old shader versions: {} removed, {} bytes freed, {} archive bytes copied",r.removed_versions,r.removed_bytes,r.copied_bytes),
        Err(e)=>crate::warn!("old shader versions kept: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wave_identity_is_the_set_of_programs_not_arrival_order(){
        let a=dsconfig::shader_waves::program_fingerprint(&[1,2]).unwrap();
        let b=dsconfig::shader_waves::program_fingerprint(&[3,4]).unwrap();
        let mut wave=Wave::default();wave.programs.extend([a.clone(),b.clone(),a.clone()]);
        assert_eq!(wave.programs.len(),2);
        assert_eq!(dsconfig::shader_waves::signature(&wave.programs.into_iter().collect::<Vec<_>>()).unwrap(),dsconfig::shader_waves::signature(&[b,a]).unwrap());
    }
}
