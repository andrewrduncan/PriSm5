//! Checked native replay metadata. These words are never SPIR-V for a driver.
//! A missing/rejected binary regenerates the original module from the player's code.
use super::*;
use std::{collections::{HashMap,HashSet},sync::Arc};
const TAG:u32=0x4e4f_5445;
const WORDS:usize=23;
type Key=(u64,u64);
type Native=(char,u64);
type Make=Box<dyn Fn()->Result<Output,String>+Send+Sync>;
struct Fallback {make:Make,words:OnceLock<Result<Arc<[u32]>,String>>}
static FALLBACK:Mutex<Option<HashMap<Key,Arc<Fallback>>>>=Mutex::new(None);
#[derive(Clone)]
struct Tracked {path:PathBuf,plan:u64,spec:u64,original:u64,notes:Vec<u8>,native:HashSet<Native>}
static TRACKED:Mutex<Option<HashMap<u64,Vec<Tracked>>>>=Mutex::new(None);
static ARCHIVED:Mutex<Option<HashSet<Native>>>=Mutex::new(None);
static LOADED:AtomicU64=AtomicU64::new(0);
static REGENERATED:AtomicU64=AtomicU64::new(0);
pub(crate) fn counts()->(u64,u64){(LOADED.load(Ordering::Relaxed),REGENERATED.load(Ordering::Relaxed))}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) struct Info {pub words:usize,pub model:u32,pub runtime:bool,pub wave64:bool,pub module_hash:u64,pub compute_fingerprint:u64,pub plan:u64,pub spec:u64}
fn scope()->Option<[u32;8]>{
    if !crate::gpu::hal::ready(){return None;}
    static SCOPE:OnceLock<[u32;8]>=OnceLock::new();
    if let Some(scope)=SCOPE.get(){return Some(*scope);}
    let text=format!("{}; maxr {}; nan {}:{}",crate::gpu::before_play::record_head(),crate::gpu::vk::max_reconvergence(),crate::gpu::vk::nan_preserve(),crate::gpu::vk::nan_preserve_widths());
    let mut h=dsconfig::sha::Sha256::new().ok()?;h.update(text.as_bytes()).ok()?;
    let bytes=h.finish().ok()?;let scope=std::array::from_fn(|n|u32::from_le_bytes(bytes[n*4..n*4+4].try_into().unwrap()));let _=SCOPE.set(scope);Some(scope)
}
pub(crate) fn tagged(words:&[u32])->bool{words.first()==Some(&0x0723_0203) && words.get(1)==Some(&TAG)}
fn parse(words:&[u32],scope:[u32;8])->Option<Info>{
    if !tagged(words) || words.len()!=WORDS || words[2]!=1 || words[13..21]!=scope {return None;}
    let pair=|n:usize|words[n] as u64|((words[n+1] as u64)<<32);
    let bytes=words[..21].iter().flat_map(|w|w.to_le_bytes()).collect::<Vec<_>>();
    if fnv(&bytes)!=pair(21) || words[3]<5{return None;}
    Some(Info{words:words[3] as usize,model:words[4]&0xffff,runtime:words[4]&(1<<16)!=0,wave64:words[4]&(1<<17)!=0,module_hash:pair(5),compute_fingerprint:pair(7),plan:pair(9),spec:pair(11)})
}
pub(crate) fn info(words:&[u32])->Option<Info>{if !tagged(words){return None;}parse(words,scope()?)}
fn describe(words:&[u32],plan:u64,spec:u64)->Option<Info>{
    if words.len()<5 || words[0]!=0x0723_0203 || tagged(words){return None;}
    let mut model=None;let mut at=5;
    while at<words.len(){
        let n=(words[at]>>16)as usize;if n==0 || n>words.len()-at{return None;}
        if words[at]&0xffff==15{if n<4{return None;}let next=words[at+1];if model.is_some_and(|m|m!=next){return None;}model=Some(next);}
        at+=n;
    }
    let model=model?;if model!=5{return None;}
    let code=crate::gpu::exec::module_code(words);
    Some(Info{words:words.len(),model,runtime:rdna::translate::uses_runtime_set(words),wave64:rdna::translate::asks_wave_subgroups(words),module_hash:crate::gpu::shaders::hash_words(&code),compute_fingerprint:crate::gpu::pcache::translated_fingerprint(&[&code]),plan,spec})
}
fn marker(i:Info,scope:[u32;8])->Vec<u32>{
    let mut words=vec![0x0723_0203,TAG,1,i.words as u32,i.model|((i.runtime as u32)<<16)|((i.wave64 as u32)<<17)];
    for value in [i.module_hash,i.compute_fingerprint,i.plan,i.spec]{words.extend([value as u32,(value>>32)as u32]);}
    words.extend(scope);
    let checksum=fnv(&words.iter().flat_map(|w|w.to_le_bytes()).collect::<Vec<_>>());words.extend([checksum as u32,(checksum>>32)as u32]);words
}
pub(super) fn metadata_bytes(raw:&[u8],words:usize,marker:&[u32])->Option<Vec<u8>>{
    let tail=28usize.checked_add(words.checked_mul(4)?)?;
    if raw.len()<tail.checked_add(8)? || raw.get(..8)!=Some(MAGIC.as_slice()) || raw.get(24..28)!=Some((words as u32).to_le_bytes().as_slice()){return None;}
    let mut notes=raw[..24].to_vec();notes.extend((marker.len()as u32).to_le_bytes());
    notes.extend(marker.iter().flat_map(|w|w.to_le_bytes()));notes.extend(&raw[tail..raw.len()-8]);
    let checksum=fnv(&notes);notes.extend(checksum.to_le_bytes());Some(notes)
}

pub(super) fn track(plan:u64,spec:u64,out:&Output){
    if !crate::gpu::wave_store::clean_intermediate() || std::env::var_os("DS_SPIRV_NONCE").is_some(){return;}
    track_encoded(plan,spec,out,&encode(out,plan,spec));
}
pub(super) fn track_encoded(plan:u64,spec:u64,out:&Output,raw:&[u8]){
    if !crate::gpu::wave_store::clean_intermediate() || std::env::var_os("DS_SPIRV_NONCE").is_some(){return;}
    let Some(path)=path(plan,spec) else{return};let Some(scope)=scope() else{return};
    let Some(i)=describe(&out.spirv,plan,spec) else{return};
    // Graphics still needs its SPIR-V for inter-stage linking before the backend.
    // Never remove those translations until its linked-pipeline notes are implemented.
    if i.model!=5{return;}
    let marker=marker(i,scope);
    // Retain the codec's exact non-code fields without cloning the large SPIR-V vector.
    let Some(notes)=metadata_bytes(raw,out.spirv.len(),&marker) else{return};
    let t=Tracked{path,plan,spec,original:fnv(raw),notes,native:HashSet::new()};
    let mut bank=TRACKED.lock();let entries=bank.get_or_insert_with(HashMap::new).entry(i.module_hash).or_default();
    if let Some(old)=entries.iter_mut().find(|e|e.plan==plan && e.spec==spec){let native=std::mem::take(&mut old.native);*old=t;old.native=native;}else{entries.push(t);}
}
pub(crate) fn native_success(words:&[u32],kind:char,key:u64){
    if tagged(words) || !crate::gpu::wave_store::clean_intermediate(){return;}
    let hash=crate::gpu::shaders::hash_words(&crate::gpu::exec::module_code(words));
    if let Some(entries)=TRACKED.lock().as_mut().and_then(|m|m.get_mut(&hash)){for e in entries{e.native.insert((kind,key));}}
}
pub(super) fn load(plan:u64,spec:u64)->Option<Output>{
    if verify() || std::env::var_os("DS_SPIRV_NONCE").is_some(){return None;}
    let p=path(plan,spec)?.with_extension("notes");
    use std::io::Read;
    let m=std::fs::symlink_metadata(&p).ok()?;if !m.is_file() || m.len()>16<<20{return None;}
    let mut bytes=Vec::new();std::fs::File::open(p).ok()?.take((16<<20)+1).read_to_end(&mut bytes).ok()?;if bytes.len()>16<<20{return None;}
    let out=decode(&bytes,plan,spec)?;let i=info(&out.spirv)?;
    if i.plan!=plan || i.spec!=spec || i.model!=5{return None;}LOADED.fetch_add(1,Ordering::Relaxed);Some(out)
}

/// Register only code/spec supplied by our current game's translator. Notes cannot supply code.
pub(crate) fn register(words:&[u32],make:impl Fn()->Result<Output,String>+Send+Sync+'static){
    let Some(i)=info(words) else{return};
    FALLBACK.lock().get_or_insert_with(HashMap::new).entry((i.plan,i.spec)).or_insert_with(||Arc::new(Fallback{make:Box::new(make),words:OnceLock::new()}));
}
pub(crate) fn resolve(words:&[u32])->Result<Arc<[u32]>,String>{
    let i=info(words).ok_or("native replay notes are invalid for this driver")?;
    let fallback=FALLBACK.lock().as_ref().and_then(|m|m.get(&(i.plan,i.spec)).cloned()).ok_or("native replay has no current game code")?;
    fallback.words.get_or_init(||{
        REGENERATED.fetch_add(1,Ordering::Relaxed);
        let out=(fallback.make)()?;
        if describe(&out.spirv,i.plan,i.spec)!=Some(i){return Err("regenerated module differs from native replay notes".into());}
        super::store(i.plan,i.spec,&out);
        Ok(Arc::from(out.spirv))
    }).clone()
}
pub(crate) fn runtime(words:&[u32])->bool{info(words).map_or_else(||rdna::translate::uses_runtime_set(words),|i|i.runtime)}
pub(crate) fn wave64(words:&[u32])->bool{info(words).map_or_else(||rdna::translate::asks_wave_subgroups(words),|i|i.wave64)}
pub(crate) fn module_hash(words:&[u32])->u64{info(words).map_or_else(||crate::gpu::shaders::hash_words(&crate::gpu::exec::module_code(words)),|i|i.module_hash)}

/// Native keys must already have been checked in the newly published wave archive.
/// Publish and read back metadata before removing an unchanged translation.
pub(crate) fn retire(keys:&[(char,u64)])->std::io::Result<u64>{
    use std::io::Write;
    let wanted={let mut archived=ARCHIVED.lock();let archived=archived.get_or_insert_with(HashSet::new);archived.extend(keys.iter().flat_map(|&(k,h)|if k=='c'{crate::gpu::before_play::compute_store_keys(h).into_iter().map(|h|(k,h)).collect()}else{vec![(k,h)]}));archived.clone()};
    let eligible=TRACKED.lock().as_ref().map(|bank|bank.values().flatten().filter(|t|t.native.iter().any(|k|wanted.contains(k))).cloned().collect::<Vec<_>>()).unwrap_or_default();
    let mut freed=0;
    for t in eligible{
        let _files=FILES.lock();
        let Ok(z)=std::fs::read(&t.path) else{continue};
        if z.len()>64<<20{continue;}
        let Ok(raw)=miniz_oxide::inflate::decompress_to_vec_with_limit(&z,64<<20) else{continue};
        if fnv(&raw)!=t.original{continue;}
        let final_path=t.path.with_extension("notes");let pending=t.path.with_extension(format!("notes-{}.pending",std::process::id()));
        let mut f=std::fs::File::create(&pending)?;f.write_all(&t.notes)?;f.sync_all()?;drop(f);
        let check=decode(&std::fs::read(&pending)?,t.plan,t.spec).ok_or_else(||std::io::Error::other("native notes readback"))?;
        if info(&check.spirv).is_none(){return Err(std::io::Error::other("native notes identity changed"));}
        std::fs::rename(&pending,&final_path)?;
        #[cfg(unix)]
        if let Some(dir)=final_path.parent(){std::fs::File::open(dir)?.sync_all()?;}
        std::fs::remove_file(&t.path)?;freed+=z.len()as u64;
    }
    Ok(freed)
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn metadata_is_bounded_checked_and_driver_scoped(){
        let i=Info{words:91359,model:5,runtime:true,wave64:true,module_hash:1,compute_fingerprint:2,plan:3,spec:4};
        let mut words=marker(i,[7;8]);assert_eq!(parse(&words,[7;8]),Some(i));assert!(parse(&words,[8;8]).is_none());
        words[5]^=1;assert!(parse(&words,[7;8]).is_none());assert!(tagged(&words));
    }
    #[cfg(target_os="linux")]
    #[test]
    #[ignore="six alternating reader pairs over the exact card-proven translation/notes files"]
    fn isolated_reader_race_includes_file_io(){
        use std::io::Read;
        let reference=PathBuf::from(std::env::var_os("PRISM_NOTES_REFERENCE").expect("card-proven .tr"));
        let metadata=reference.with_extension("notes");
        let raw=miniz_oxide::inflate::decompress_to_vec(&std::fs::read(&reference).unwrap()).unwrap();
        let plan=u64::from_le_bytes(raw[8..16].try_into().unwrap());let spec=u64::from_le_bytes(raw[16..24].try_into().unwrap());
        let original=decode(&raw,plan,spec).unwrap();let packed=std::fs::read(&metadata).unwrap();let short=decode(&packed,plan,spec).unwrap();
        assert_eq!(short.spirv.len(),WORDS);let scope:[u32;8]=short.spirv[13..21].try_into().unwrap();assert!(parse(&short.spirv,scope).is_some());
        assert_eq!(metadata_bytes(&raw,original.spirv.len(),&short.spirv).unwrap(),packed,"every non-code byte is identical to the unchanged path");
        let read=|fast:bool|->Output{
            if !fast {
                let bytes=read_file(&reference).unwrap();
                decode(&miniz_oxide::inflate::decompress_to_vec(&bytes).unwrap(),plan,spec).unwrap()
            }else{
                let m=std::fs::symlink_metadata(&metadata).unwrap();assert!(m.is_file() && m.len()<=16<<20);
                let mut bytes=Vec::new();std::fs::File::open(&metadata).unwrap().take((16<<20)+1).read_to_end(&mut bytes).unwrap();
                let out=decode(&bytes,plan,spec).unwrap();assert!(parse(&out.spirv,scope).is_some());out
            }
        };
        std::hint::black_box(read(false));std::hint::black_box(read(true));
        let _=crate::gpu::threadcpu::own_cycles();let mut totals=[0u64;2];
        for pair in 0..6{
            for fast in if pair%2==0{[false,true]}else{[true,false]}{
                let cpu=crate::gpu::threadcpu::own_cycles();let start=std::time::Instant::now();
                for _ in 0..128{std::hint::black_box(read(fast));}
                let wall=start.elapsed();let cycles=crate::gpu::threadcpu::own_cycles()-cpu;totals[fast as usize]+=cycles;
                eprintln!("NOTES_READER pair={} metadata={} reads=128 cpu_cycles={} wall_ns={}",pair+1,fast,cycles,wall.as_nanos());
            }
        }
        eprintln!("NOTES_READER_TOTAL unchanged_cpu_cycles={} metadata_cpu_cycles={} code_bytes={} notes_bytes={}",totals[0],totals[1],std::fs::metadata(&reference).unwrap().len(),packed.len());
        assert!(totals[1]<totals[0],"the isolated metadata reader must save processor work");
    }
}
