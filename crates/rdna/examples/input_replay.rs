//! Offline compute replay from an explicit, local snapshot manifest.
//! No shader bytes are embedded. Missing inputs stop the replay.
//! Manifest lines: code HEX_ADDRESS FILE; user HEX_WORD...; rsrc HEX_RSRC1 HEX_RSRC2;
//! local X Y Z; wave 32|64; memory HEX_ADDRESS FILE; image HEX_BASE W H BPP FILE;
//! output HEX_BASE W H BPP. Paths are relative to the manifest.
use rdna::emu::{Env, Group, Launch};
use std::{collections::BTreeMap, fs, io::Write, path::Path};

struct Image { bytes: Option<Vec<u8>>, width: u32, height: u32, bpp: usize }
#[derive(Default)]
struct Snapshot {
    memory: BTreeMap<u64, Vec<u8>>,
    images: BTreeMap<u64, Image>,
    stores: Vec<(u64, u32, u32, u32, [u32; 4])>,
    latest: BTreeMap<(u64, u32, u32, u32), [u32; 4]>,
    missing: Vec<String>,
}
fn base(t: &[u32; 8]) -> u64 { (t[0] as u64 | ((t[1] & 255) as u64) << 32) << 8 }
impl Env for Snapshot {
    fn read(&mut self, address: u64, out: &mut [u8]) -> bool {
        for (i, dst) in out.iter_mut().enumerate() {
            let at = address + i as u64;
            let found = self.memory.range(..=at).rev().find_map(|(&a, b)| b.get((at-a) as usize));
            let Some(&byte) = found else {
                self.missing.push(format!("uncaptured memory {at:#x}"));
                return false;
            };
            *dst = byte;
        }
        true
    }
    fn write(&mut self, a: u64, bytes: &[u8]) { self.memory.insert(a, bytes.to_vec()); }
    fn texel(&mut self, t: &[u32; 8], x: u32, y: u32, z: u32, level: u32) -> Option<[u32; 4]> {
        let a = base(t);
        let Some(im) = self.images.get(&a) else {
            self.missing.push(format!("uncaptured image {a:#x}")); return None;
        };
        // Out-of-bounds coordinates have architectural zero semantics; absent payloads do not.
        if x >= im.width || y >= im.height { return None; }
        if z != 0 || level != 0 {
            self.missing.push(format!("unsupported image slice/mip {a:#x} z{z} mip{level}")); return None;
        }
        if let Some(s) = self.latest.get(&(a,x,y,z)) { return Some(*s); }
        let Some(bytes) = &im.bytes else {
            self.missing.push(format!("read of output without initial payload {a:#x}")); return None;
        };
        let at = (y as usize * im.width as usize + x as usize) * im.bpp;
        let mut raw = [0; 16]; raw[..im.bpp].copy_from_slice(&bytes[at..at+im.bpp]);
        Some(std::array::from_fn(|k| u32::from_le_bytes(raw[4*k..4*k+4].try_into().unwrap())))
    }
    fn store_texel(&mut self, t: &[u32; 8], x: u32, y: u32, z: u32, level: u32, raw: [u32; 4]) {
        let a = base(t);
        match self.images.get(&a) {
            Some(im) if x < im.width && y < im.height && z==0 && level==0 => {self.stores.push((a,x,y,z,raw)); self.latest.insert((a,x,y,z),raw);}
            _ => self.missing.push(format!("unlisted/outside output {a:#x} ({x},{y},{z}) mip{level}")),
        }
    }
}
fn hex(s: &str) -> u64 { u64::from_str_radix(s.trim_start_matches("0x"),16).unwrap() }
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert!(matches!(args.len(),4|6), "manifest group-x group-y output-directory [group-count-x group-count-y]");
    let counts: [u32;2] = if args.len()==6 {[args[4].parse().unwrap(),args[5].parse().unwrap()]} else {[1,1]};
    assert!(counts.iter().all(|&n|n>0));
    let manifest = Path::new(&args[0]); let root = manifest.parent().unwrap();
    let output = Path::new(&args[3]); fs::create_dir_all(output).unwrap();
    let mut env = Snapshot::default(); let mut user = vec![]; let mut code = vec![];
    let mut address = None; let mut rsrc = None; let mut local = None; let mut wave = None;
    for line in fs::read_to_string(manifest).unwrap().lines() {
        if line.trim().is_empty() || line.starts_with('#') { continue; }
        let v: Vec<_> = line.split_whitespace().collect();
        match v[0] {
            "code" => { let a = hex(v[1]); let b = fs::read(root.join(v[2])).unwrap(); assert_eq!(b.len()%4,0); code=b.chunks_exact(4).map(|x|u32::from_le_bytes(x.try_into().unwrap())).collect(); env.memory.insert(a,b); address=Some(a); }
            "user" => user=v[1..].iter().map(|s|hex(s) as u32).collect(),
            "rsrc" => rsrc=Some((hex(v[1]) as u32,hex(v[2]) as u32)),
            "local" => local=Some([v[1].parse().unwrap(),v[2].parse().unwrap(),v[3].parse().unwrap()]),
            "wave" => { assert!(matches!(v[1],"32"|"64")); wave=Some(v[1]=="64"); }
            "memory" => { let a=hex(v[1]); env.memory.insert(a,fs::read(root.join(v[2])).unwrap()); }
            "image"|"output" => {
                let a=hex(v[1]); let w: u32=v[2].parse().unwrap(); let h: u32=v[3].parse().unwrap(); let bpp: usize=v[4].parse().unwrap();
                assert!(matches!(bpp,1|2|4|8|16));
                let bytes=if v[0]=="image" { let b=fs::read(root.join(v[5])).unwrap(); assert_eq!(b.len(),w as usize*h as usize*bpp); Some(b) } else { None };
                assert!(env.images.insert(a,Image{bytes,width:w,height:h,bpp}).is_none(),"duplicate image base");
            }
            _ => panic!("unknown manifest line {line}"),
        }
    }
    let code=rdna::decode_program(&code).unwrap(); let (rsrc1,rsrc2)=rsrc.unwrap();
    assert_eq!(user.len(),((rsrc2>>1)&31) as usize);
    let launch=Launch {wave64:wave.unwrap(),local_size:local.unwrap(),rsrc2,user,group:[args[1].parse().unwrap(),args[2].parse().unwrap(),0],threads:[0;3],lds_bytes:((rsrc2>>15)&0x1ff)*512,code_base:address.unwrap(),float_mode:(rsrc1>>12)&255,probe:None};
    let trace=(counts==[1,1]).then(||std::rc::Rc::new(std::cell::RefCell::new(std::io::BufWriter::new(fs::File::create(output.join("registers.tsv")).unwrap()))));
    let mut stores=std::io::BufWriter::new(fs::File::create(output.join("stores.tsv")).unwrap());
    let mut steps=0;let mut store_count=0;let mut groups=0;let mut result=Ok(());
    for gy in launch.group[1]..launch.group[1]+counts[1] {
      for gx in launch.group[0]..launch.group[0]+counts[0] {
        let mut here=launch.clone();here.group=[gx,gy,launch.group[2]];
        let mut group=Group::new(&code,&mut env,here);
        if let Some(dest)=trace.clone() {group.trace=Some(Box::new(move |wave,ins,s,v| {
        let mut f=dest.borrow_mut();
        for lane in 0..64 {
            // State AFTER each instruction, including EXEC and all VGPRs for subsequent pixel selection.
            write!(f,"{wave}\t{:x}\t{lane}\t{:08x}{:08x}",ins.pc,s[127],s[126]).unwrap();
            for reg in v {write!(f,"\t{:08x}",reg[lane]).unwrap();} writeln!(f).unwrap();
        }
        }));}
        result=group.run(100_000);steps+=group.steps;drop(group);groups+=1;
        for (base,x,y,z,raw) in env.stores.drain(..) {writeln!(stores,"{base:x}\t{x}\t{y}\t{z}\t{:08x}\t{:08x}\t{:08x}\t{:08x}",raw[0],raw[1],raw[2],raw[3]).unwrap();store_count+=1;}
        if result.is_err() || !env.missing.is_empty() {break;}
      }
      println!("replayed row {gy}: {groups} groups, {store_count} stores");
      if result.is_err() || !env.missing.is_empty() {break;}
    }
    stores.flush().unwrap();if let Some(trace)=trace {trace.borrow_mut().flush().unwrap();}
    fs::write(output.join("result.txt"),format!("result {result:?}\ngroups {groups}\nsteps {steps}\nstores {store_count}\nmissing {:?}\n",env.missing)).unwrap();
    assert!(result.is_ok() && env.missing.is_empty(),"replay stopped: {result:?}, missing {:?}",env.missing);
}
