//! Opt-in card replay of a local snapshot through the existing conformance dispatcher.
//! Images are supplied as linear texels: this checks execution, not captured tiling/cache state.
use std::{collections::BTreeMap, path::Path};

fn hex(s: &str) -> u64 { u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap() }
fn words(b: &[u8]) -> Vec<u32> { assert_eq!(b.len()%4,0); b.chunks_exact(4).map(|x|u32::from_le_bytes(x.try_into().unwrap())).collect() }
struct Image { original: u64, width: u32, height: u32, bpp: usize, bytes: Vec<u8> }
struct Descriptor { at: u64, words: Vec<u32> }

#[test]
#[ignore = "requires local snapshot, DS_SECTIONS=1 and the usual resident-card GPU lock"]
fn captured_compute_snapshot_matches_cpu_stores() {
    let root = std::env::var("DS_SNAPSHOT_AUDIT_DIR").expect("local fixture directory");
    let root = Path::new(&root);
    let mut user=vec![]; let mut code=vec![]; let mut code_base=0; let mut rsrc=None; let mut local=None; let mut wave=None;
    let mut memory=BTreeMap::new(); let mut descriptors=vec![]; let mut images=vec![]; let mut outputs=vec![];
    for line in std::fs::read_to_string(root.join("snapshot.txt")).unwrap().lines() {
        let v:Vec<_>=line.split_whitespace().collect(); if v.is_empty() || v[0].starts_with('#') {continue;}
        match v[0] {
            "code" => {code_base=hex(v[1]);code=words(&std::fs::read(root.join(v[2])).unwrap());}
            "user" => user=v[1..].iter().map(|s|hex(s) as u32).collect(),
            "rsrc" => rsrc=Some((hex(v[1]) as u32,hex(v[2]) as u32)),
            "local" => local=Some([v[1].parse().unwrap(),v[2].parse().unwrap(),v[3].parse().unwrap()]),
            "wave" => {assert!(matches!(v[1],"32"|"64"));wave=Some(v[1]=="64");}
            "memory" => {
                let at=hex(v[1]);let bytes=std::fs::read(root.join(v[2])).unwrap();
                if v[2].starts_with("descriptor-") {descriptors.push(Descriptor{at,words:words(&bytes)});}
                for (i,b) in bytes.into_iter().enumerate() {assert!(memory.insert(at+i as u64,b).is_none(),"overlapping snapshot memory");}
            }
            "image"|"output" => {
                let original=hex(v[1]);let width:u32=v[2].parse().unwrap();let height:u32=v[3].parse().unwrap();let bpp:usize=v[4].parse().unwrap();
                let n=width as usize*height as usize*bpp;
                if v[0]=="output" {outputs.push(original);}
                let bytes=if v[0]=="image" {let b=std::fs::read(root.join(v[5])).unwrap();assert_eq!(b.len(),n);b} else {vec![0;n]};
                images.push(Image{original,width,height,bpp,bytes});
            }
            _=>panic!("unknown fixture line {line}"),
        }
    }
    let mut buffers:Vec<(u64,Vec<u8>)>=vec![];
    for (at,b) in memory {match buffers.last_mut() {Some((start,bytes)) if at==*start+bytes.len() as u64=>bytes.push(b),_=>buffers.push((at,vec![b]))}}
    let image_start=buffers.len();
    for im in &images {buffers.push((im.original,im.bytes.clone()));}
    let (rsrc1,rsrc2)=rsrc.unwrap();
    // CPU reference stores explicitly name the workgroup: do not infer it from a title address.
    let group:Vec<u32>=std::fs::read_to_string(root.join("group.txt")).unwrap().split_whitespace().map(|s|s.parse().unwrap()).collect();
    assert_eq!(group.len(),3);
    let expected=std::fs::read_to_string(root.join("cpu-stores.tsv")).unwrap();
    unsafe {for (k,v) in [("DS_GPU","1"),("DS_FE2","1")] {std::env::set_var(k,v);}}
    crate::mem::reserve_guest_range().unwrap();
    assert!(crate::sections::on() && crate::gpu::exec::enabled());
    let mut d=super::Dispatch{wave64:wave.unwrap(),rsrc1,rsrc2,threads:local.unwrap(),groups:[group[0]+1,group[1]+1,group[2]+1],sized:None,lds:((rsrc2>>15)&511)*512,code_orig:code_base,code,user,buffers,computes_addresses:false,from:None};
    let placed=d.place().unwrap();
    let relocated=|a:u64| placed.iter().find(|b|a>=b.orig && a<b.orig+b.len).map(|b|b.at+a-b.orig).expect("unmapped original address");
    let image_index: BTreeMap<_,_>=images.iter().enumerate().map(|(i,im)|(im.original,image_start+i)).collect();
    let linear=|tw:&mut [u32]| {
        assert_eq!(tw.len(),8);
        let original=(tw[0] as u64|((tw[1]&255) as u64)<<32)<<8;
        assert!(image_index.contains_key(&original),"image payload absent");
        let at=relocated(original);tw[0]=(at>>8) as u32;tw[1]=(tw[1]&!255)|((at>>40) as u32&255);
        tw[3]&=!(31<<20); // Linear replay layout; format, extent, swizzle and mip selection stay.
        tw[6]=0;tw[7]=0; // Captured DCC addresses cannot refer to replay guest memory.
    };
    let mut seen=BTreeMap::new();
    for descriptor in descriptors {
        let mut w=descriptor.words;
        if w.len()==8 {
            let original=(w[0] as u64|((w[1]&255) as u64)<<32)<<8;
            linear(&mut w);seen.insert(original,crate::gpu::desc::Tsharp::decode(&w));
        } else {
            assert_eq!(w.len(),4);
            let original=w[0] as u64|((w[1]&65535) as u64)<<32;
            let at=relocated(original);w[0]=at as u32;w[1]=(w[1]&!65535)|((at>>32) as u32&65535);
        }
        unsafe {std::ptr::copy_nonoverlapping(w.as_ptr(),::platform::guestspace::host(relocated(descriptor.at)) as *mut u32,w.len());}
    }
    // The direct image occupies the first eight user SGPRs; sampler words follow it.
    assert!(d.user.len()>=8);let mut direct=d.user[..8].to_vec();linear(&mut direct);d.user[..8].copy_from_slice(&direct);
    let mut wanted=BTreeMap::new();
    for line in expected.lines() {let a:Vec<_>=line.split_whitespace().collect();let base=hex(a[0]);let x:u32=a[1].parse().unwrap();let y:u32=a[2].parse().unwrap();assert_eq!(a[3],"0");let raw:Vec<u8>=a[4..].iter().flat_map(|s|(hex(s) as u32).to_le_bytes()).collect();wanted.insert((base,x,y),raw);}
    let start=std::time::Instant::now();let mut snapshots;
    loop {
        drop(d.send(&placed).unwrap());
        snapshots=BTreeMap::new();
        for &(base,_,_) in wanted.keys() {
            if snapshots.contains_key(&base) {continue;}
            let (bytes,w,h,bpp)=crate::gpu::images::with(|im|im.snapshot_raw(&seen[&base])).unwrap();
            let input=&images[*image_index.get(&base).unwrap()-image_start];
            assert_eq!((w,h,bpp),(input.width,input.height,input.bpp));snapshots.insert(base,(bytes,w,bpp));
        }
        if outputs.iter().any(|base|snapshots[base].0.iter().any(|&b|b!=0)) {break;}
        assert!(start.elapsed().as_secs()<30,"pipeline never produced output");
    }
    let mut exact=0;let mut differences=vec![];
    for ((base,x,y),want) in &wanted {
        let (raw,w,bpp)=&snapshots[base];let at=(*y as usize * *w as usize + *x as usize)*bpp;let got=&raw[at..at+bpp];
        if got==&want[..*bpp] {exact+=1;} else {differences.push(format!("{base:x} ({x},{y}): CPU {:02x?}, GPU {:02x?}",&want[..*bpp],got));}
    }
    println!("SNAPSHOT CARD {} / {} stores byte-identical; linear replay layout",exact,wanted.len());
    assert!(differences.is_empty(),"{} differences; first:\n{}",differences.len(),differences.into_iter().take(12).collect::<Vec<_>>().join("\n"));
}
