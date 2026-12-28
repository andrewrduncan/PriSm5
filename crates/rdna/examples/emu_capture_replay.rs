//! Offline interpreter replay of retained plain shader inputs. No fixture bytes embedded.
use rdna::emu::{Env, Group, Launch};
use std::{collections::BTreeMap, path::Path};
#[derive(Clone)]
struct Page { bytes: [u8; 4096], valid: [bool; 4096] }
impl Default for Page { fn default() -> Self { Self { bytes: [0; 4096], valid: [false; 4096] } } }
#[derive(Default)]
struct Memory {
    pages: BTreeMap<u64, Box<Page>>,
    writes: BTreeMap<u64, u8>,
    images: BTreeMap<(u64,u32), (Vec<u8>,u32,u32,usize)>,
    missing: usize,
    watch: Option<u64>,
    touched: bool,
    group: u64,
    trace_texels: bool,
    texels: BTreeMap<(u64,u64,u32,u32,u32,u32),[u32;4]>,
}
impl Memory {
    fn load(&mut self, at:u64, data:&[u8]) {
        for (i,&b) in data.iter().enumerate() {
            let a=at+i as u64; let p=self.pages.entry(a>>12).or_default();let o=(a&4095) as usize;
            assert!(!p.valid[o] || p.bytes[o]==b, "overlapping input reads changed at {a:#x}");
            p.bytes[o]=b;p.valid[o]=true;
        }
    }
}
impl Env for Memory {
    fn read(&mut self, at:u64, out:&mut[u8])->bool {
        let mut ok=true;
        for (i,b) in out.iter_mut().enumerate() {
            let a=at+i as u64;let o=(a&4095) as usize;
            if let Some(p)=self.pages.get(&(a>>12)).filter(|p|p.valid[o]) {*b=p.bytes[o];} else {*b=0;ok=false;}
        }
        if !ok {self.missing+=1;} ok
    }
    fn write(&mut self,at:u64,data:&[u8]) {
        if self.watch.is_some_and(|a| at < a+4 && a < at.saturating_add(data.len() as u64)) { self.touched=true; }
        for(i,&b)in data.iter().enumerate(){let a=at+i as u64;let p=self.pages.entry(a>>12).or_default();let o=(a&4095)as usize;p.bytes[o]=b;p.valid[o]=true;self.writes.insert(a,b);}
    }
    fn texel(&mut self,t:&[u32;8],x:u32,y:u32,z:u32,m:u32)->Option<[u32;4]>{
        let base=(t[0]as u64|((t[1]&255)as u64)<<32)<<8;
        let Some((b,w,h,n))=self.images.get(&(base,m))else{self.missing+=1;return None};
        if z!=0||x>=*w||y>=*h{return None}
        let at=(y as usize* *w as usize+x as usize)* *n;
        let mut raw=[0u8;16];assert!(*n<=16);raw[..*n].copy_from_slice(&b[at..at+n]);
        let value=std::array::from_fn(|i|u32::from_le_bytes(raw[i*4..i*4+4].try_into().unwrap()));
        if self.trace_texels {self.texels.insert((self.group,base,x,y,z,m),value);}
        Some(value)
    }
    fn store_texel(&mut self,_:&[u32;8],_:u32,_:u32,_:u32,_:u32,_:[u32;4]){panic!("this diagnostic reader requires a buffer-output dispatch")}
}
fn ranges(p:&Path)->Vec<(u64,Vec<u8>)>{
    let b=std::fs::read(p).expect("ranges");let mut at=0;let mut out=Vec::new();
    while at<b.len(){assert!(at+16<=b.len());let a=u64::from_le_bytes(b[at..at+8].try_into().unwrap());let n=u64::from_le_bytes(b[at+8..at+16].try_into().unwrap())as usize;at+=16;assert!(n<=b.len()-at);out.push((a,b[at..at+n].to_vec()));at+=n;}
    out
}
fn main(){
    let args:Vec<_>=std::env::args().skip(1).collect();assert!(args.len()>=2,"shader.bin replay-dir [watched-address-hex] [trace-pc-hex...]");
    let dir=Path::new(&args[1]);let data=std::fs::read(dir.join("launch.words")).expect("run prepare-offline-replay.py first");
    let w:Vec<u32>=data.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())).collect();let n=w[13]as usize;assert_eq!(w.len(),16+n);
    let launch=Launch{wave64:w[0]!=0,local_size:[w[1],w[2],w[3]],rsrc2:w[4],threads:[w[5],w[6],w[7]],lds_bytes:w[8],float_mode:w[9],group:[0;3],user:w[14..14+n].to_vec(),code_base:w[14+n]as u64|((w[15+n]as u64)<<32),probe:None};
    let grid=[w[10],w[11],w[12]];let total=grid[0]as u64*grid[1]as u64*grid[2]as u64;
    let code=std::fs::read(&args[0]).expect("shader");let words:Vec<u32>=code.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())).collect();let insts=rdna::decode_program(&words).expect("decode shader");
    let mut mem=Memory::default();for(a,b)in ranges(&dir.join("reads-before.bin")){mem.load(a,&b);}
    for ent in std::fs::read_dir(dir).unwrap(){let p=ent.unwrap().path();let Some(name)=p.file_name().and_then(|n|n.to_str()).and_then(|n|n.strip_prefix("image-")).filter(|n|!n.starts_with("after-"))else{continue};
        let v:Vec<_>=name.trim_end_matches(".bin").split('-').collect();assert_eq!(v.len(),3);let base=u64::from_str_radix(v[0],16).unwrap();let mip=v[1].trim_start_matches('m').parse().unwrap();let size:Vec<usize>=v[2].split('x').map(|s|s.parse().unwrap()).collect();assert_eq!(size.len(),3);let bytes=std::fs::read(&p).unwrap();assert_eq!(bytes.len(),size.iter().product::<usize>());mem.images.insert((base,mip),(bytes,size[0]as u32,size[1]as u32,size[2]));
    }
    let watch=args.get(2).map(|s|u64::from_str_radix(s.trim_start_matches("0x"),16).unwrap());
    let pcs:Vec<u32>=args.iter().skip(3).map(|s|u32::from_str_radix(s.trim_start_matches("0x"),16).unwrap()).collect();
    mem.watch=watch;
    let subset=std::env::var("PRISM_REPLAY_GROUPS").ok().map(|s|{let(a,b)=s.split_once(':').expect("PRISM_REPLAY_GROUPS=begin:end (exclusive)");let a:u64=a.parse().unwrap();let b:u64=b.parse().unwrap();assert!(a<b&&b<=total);(a,b)});
    let(first,end)=subset.unwrap_or((0,total));mem.trace_texels=subset.is_some();
    let vector_regs:Vec<usize>=std::env::var("PRISM_REPLAY_VGPRS").unwrap_or_default().split(',').filter(|s|!s.is_empty()).map(|s|s.parse().unwrap()).collect();
    let trace=std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));let mut steps=0;
    for i in first..end {mem.group=i;let g=[(i%grid[0]as u64)as u32,((i/grid[0]as u64)%grid[1]as u64)as u32,(i/(grid[0]as u64*grid[1]as u64))as u32];let mut l=launch.clone();l.group=g;mem.touched=false;
        let mut group=Group::new(&insts,&mut mem,l);if !pcs.is_empty(){let out=trace.clone();let pcs=pcs.clone();let vr=vector_regs.clone();group.trace=Some(Box::new(move|wave,inst,sgpr,vgpr|{if pcs.contains(&inst.pc){let vectors:Vec<_>=vr.iter().map(|&r|{let values=vgpr.get(r).expect("VGPR index");format!("v{r}={:08x?}",&values[..8])}).collect();out.lock().unwrap().push(format!("group={g:?} wave={wave} pc={:x} sgpr={sgpr:08x?} {}",inst.pc,vectors.join(" ")));}}));}
        group.run(50_000_000).unwrap_or_else(|e|panic!("group {g:?}: {e}"));steps+=group.steps;drop(group);
        if let Some(a)=watch{if mem.touched{let mut b=[0;4];mem.read(a,&mut b);println!("watch group={g:?} value={}",u32::from_le_bytes(b));}}
    }
    assert_eq!(mem.missing,0,"offline replay read missing data");
    let mut replay_bytes=Vec::with_capacity(mem.writes.len()*9);for(a,b)in &mem.writes{replay_bytes.extend_from_slice(&a.to_le_bytes());replay_bytes.push(*b); }
    std::fs::write(dir.join(format!("offline-writes-{first}-{end}.a8b")),replay_bytes).unwrap();
    let compare_gpu=std::env::var("PRISM_REPLAY_COMPARE").ok().as_deref()==Some("gpu");
    let mut expected=BTreeMap::new();for(a,b)in ranges(&dir.join(if compare_gpu {"writes-gpu.bin"} else {"writes-cpu.bin"})){for(i,b)in b.into_iter().enumerate(){expected.insert(a+i as u64,b);}}
    if subset.is_some() || compare_gpu {for(a,b)in &mem.writes{assert_eq!(Some(b),expected.get(a),"replay write differs from retained comparison output at {a:#x}");}}
    else {assert_eq!(mem.writes,expected,"replay differs from retained live CPU writes");}
    if compare_gpu { println!("GPU comparison: {} replay-written bytes checked; {} retained span bytes not written by corrected replay",mem.writes.len(),expected.len().saturating_sub(mem.writes.len())); }
    if mem.trace_texels {
        let mut csv=String::from("group,base,x,y,z,mip,rgba_words\n");
        for((g,b,x,y,z,m),v)in &mem.texels{csv.push_str(&format!("{g},{b:x},{x},{y},{z},{m},{v:08x?}\n"));}
        std::fs::write(dir.join(format!("offline-texels-{first}-{end}.csv")),csv).unwrap();
    }
    std::fs::write(dir.join(format!("offline-trace-{first}-{end}.txt")),trace.lock().unwrap().join("\n")).unwrap();println!("replayed groups {first}..{end} of {total}, {steps} instructions, {} output bytes: {}",mem.writes.len(),if compare_gpu {"each replay-written byte equals retained GPU output"} else if subset.is_some(){"each selected-group write equals retained CPU output; other groups were not executed"}else{"identical to retained CPU output"});
}
