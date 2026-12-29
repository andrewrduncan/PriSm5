//! Read-only cache measurements. Explicit local input manifest; no game data in this tool.
use serde_json::{Value, json};
use sha2::{Digest,Sha256};
use std::{collections::{BTreeMap,BTreeSet},hash::{Hash,Hasher},io::{self,Read},path::{Path,PathBuf}};
const MAX:u64=256<<20;
fn read(p:&Path)->io::Result<Vec<u8>> {
    let mut b=Vec::new();std::fs::File::open(p)?.take(MAX+1).read_to_end(&mut b)?;
    if b.len() as u64>MAX{return Err(io::Error::other("input exceeds256MiB"));}Ok(b)
}
fn hex(b:&[u8])->String{b.iter().map(|v|format!("{v:02x}")).collect()}
fn digest(b:&[u8])->[u8;32]{Sha256::digest(b).into()}
fn fnv(b:&[u8])->u64{b.iter().fold(0xcbf29ce484222325,|h,v|(h^*v as u64).wrapping_mul(0x100000001b3))}
fn u32at(b:&[u8],p:usize)->Option<u32>{Some(u32::from_le_bytes(b.get(p..p+4)?.try_into().ok()?))}
fn u64at(b:&[u8],p:usize)->Option<u64>{Some(u64::from_le_bytes(b.get(p..p+8)?.try_into().ok()?))}
struct Codes{by_hash:BTreeMap<u64,[u8;32]>,set:BTreeSet<[u8;32]>,report:Value}
fn codes(p:&Path)->io::Result<Codes>{
    let b=read(p)?;let(mut at,mut skipped,mut bad,mut dup)=(0,0,0,0);let mut map=BTreeMap::new();
    while at+12<=b.len(){
        let h=u64at(&b,at).unwrap();let n=u32at(&b,at+8).unwrap() as usize;
        if h==0||n==0||n>262144||at+12+4*n>b.len(){at+=4;skipped+=4;continue;}
        let end=at+12+4*n;let words:Vec<u32>=b[at+12..end].chunks_exact(4).map(|x|u32::from_le_bytes(x.try_into().unwrap())).collect();
        let mut hash=std::collections::hash_map::DefaultHasher::new();words.hash(&mut hash);
        if hash.finish()!=h{at+=4;skipped+=4;bad+=1;if bad>10000{return Err(io::Error::other("too many damaged records"));}continue;}
        let fp=digest(&b[at+12..end]);
        if let Some(old)=map.insert(h,fp){if old!=fp{return Err(io::Error::other("ambiguous code identity"));}dup+=1;}
        at=end;
    }
    let set=map.values().copied().collect::<BTreeSet<_>>();
    let identity:Vec<u8>=set.iter().flat_map(|h|h.iter().copied()).collect();
    let report=json!({"file":p,"file_bytes":b.len(),"file_sha256":hex(&digest(&b)),"unique_runtime_hashes":map.len(),"unique_code_fingerprints":set.len(),"duplicate_records":dup,"bad_record_candidates":bad,"skipped_bytes":skipped,"trailing_bytes":b.len()-at,"sorted_fingerprint_set_sha256":hex(&digest(&identity)),"scope":"retained code records; not proof of the complete handed-over set"});
    Ok(Codes{by_hash:map,set,report})
}
fn translation(b:&[u8],name:&str)->Option<(u64,u64,u64)>{
    if b.len()<56||b.get(..8)?!=b"DSTRANS4"{return None;}
    let len=b.len();if fnv(&b[..len-8])!=u64at(b,len-8)?{return None;}
    // Match trcache::keys_of: capability suffixes follow the two identity keys.
    let mut keys=name.strip_suffix(".tr")?.split('-');
    if u64at(b,8)?!=u64::from_str_radix(keys.next()?,16).ok()?||u64at(b,16)?!=u64::from_str_radix(keys.next()?,16).ok()?{return None;}
    let n=u32at(b,24)? as usize;
    if n<5||n>16_000_000||28+4*n>len-8||u32at(b,28)?!=0x07230203{return None;}
    Some(((4*n) as u64,(len-36-4*n) as u64,n as u64))
}
fn tr_files(p:&Path,out:&mut Vec<PathBuf>,depth:usize){
    if depth>2{return;}let Ok(rd)=std::fs::read_dir(p)else{return};
    for e in rd.flatten(){let Ok(t)=e.file_type()else{continue};if t.is_symlink(){continue;}
        if t.is_dir(){tr_files(&e.path(),out,depth+1);}else if e.path().extension().is_some_and(|x|x=="tr"){out.push(e.path());}
    }
}
fn translations(roots:&[PathBuf])->Value{
    let mut files=Vec::new();for p in roots{tr_files(p,&mut files,0);}files.sort();files.dedup();
    let(mut compressed,mut raw,mut spirv,mut notes,mut valid,mut bad,mut lo,mut hi)=(0u64,0u64,0u64,0u64,0u64,0u64,u64::MAX,0u64);
    let began=std::time::Instant::now();let mut versions=BTreeMap::<String,[u64;6]>::new();
    for p in &files{let Some(name)=p.file_name().and_then(|x|x.to_str())else{bad+=1;continue};
        let Ok(z)=read(p)else{bad+=1;continue};compressed+=z.len() as u64;
        let Ok(b)=miniz_oxide::inflate::decompress_to_vec_with_limit(&z,128<<20)else{bad+=1;continue};
        let Some((s,m,n))=translation(&b,name)else{bad+=1;continue};
        valid+=1;raw+=b.len() as u64;spirv+=s;notes+=m;lo=lo.min(n);hi=hi.max(n);
        let version=p.parent().and_then(|p|p.file_name()).and_then(|p|p.to_str()).unwrap_or("unknown").to_owned();
        let e=versions.entry(version).or_default();e[0]+=1;e[1]+=z.len() as u64;e[2]+=b.len() as u64;e[3]+=s;e[4]+=m;e[5]+=36;
    }
    json!({"roots":roots,"files":files.len(),"framing_valid":valid,"rejected":bad,"compressed_bytes":compressed,"decoded_bytes":raw,"spirv_bytes":spirv,"notes_bytes":notes,"framing_bytes":36*valid,"min_spirv_words":if valid==0{None}else{Some(lo)},"max_spirv_words":hi,"spirv_share_of_decoded":if raw==0{None}else{Some(spirv as f64/raw as f64)},"versions_columns":["files","compressed","decoded","spirv","notes","framing"],"versions":versions,"scan_wall_ms":began.elapsed().as_secs_f64()*1000.0})
}
fn metadata(root:&Path)->Value{
    let mut m=serde_json::Map::new();for n in ["shader-specs.code","shader-specs.txt","shader-specs.txt.used","shader-specs.shapes","compile-times.txt","built-ahead.txt"]{
        if let Ok(x)=std::fs::metadata(root.join(n)){m.insert(n.into(),json!(x.len()));}}
    Value::Object(m)
}
fn main()->Result<(),Box<dyn std::error::Error>>{
    let input=std::env::args_os().nth(1).ok_or("input manifest required")?;
    let manifest:Value=serde_json::from_slice(&read(Path::new(&input))?)?;
    let stores=manifest["stores"].as_array().ok_or("stores array required")?;
    if stores.len()>64{return Err("at most64explicit snapshots".into());}
    let mut reports=Vec::new();let mut known=Vec::new();
    for v in stores{
        let name=v["name"].as_str().ok_or("snapshot name")?;let game=v["game"].as_str().ok_or("game label")?;
        let root=PathBuf::from(v["root"].as_str().ok_or("root")?);
        let c=codes(&root.join("shader-specs.code"));
        let (code,sets)=match c{Ok(c)=>{let mapped=c.by_hash.len();(c.report,Some((c.set,mapped)))},Err(e)=>(json!({"error":e.to_string()}),None)};
        let retained=sets.as_ref().map_or(0,|(s,_)|s.len());
        if let Some((set,_))=sets{known.push((name.to_owned(),game.to_owned(),set));}
        let roots:Vec<PathBuf>=v["translations"].as_array().map(|a|a.iter().filter_map(|x|x.as_str().map(PathBuf::from)).collect()).unwrap_or_else(||vec![root.join("translations")]);
        let t=translations(&roots);
        if let Some(expected)=v["expected_translation_counts"].as_object(){for(k,want)in expected{if t.get(k)!=Some(want){return Err(format!("independent translation-count control failed: {name} {k}: observed={} expected={want}",t[k]).into());}}}
        eprintln!("snapshot {name}: {retained} retained code fingerprints, {} translation frames checked",t["framing_valid"]);
        reports.push(json!({"name":name,"game":game,"root":root,"provenance":v["provenance"],"translation_scope":v["translation_scope"],"metadata_bytes":metadata(&root),"codes":code,"translations":t}));
    }
    let mut pairs=Vec::new();
    for i in 0..known.len(){for j in i+1..known.len(){let(a,ga,sa)=&known[i];let(b,gb,sb)=&known[j];if ga!=gb{continue;}
        let common=sa.intersection(sb).count();
        pairs.push(json!({"game":ga,"a":a,"b":b,"common":common,"only_a":sa.difference(sb).count(),"only_b":sb.difference(sa).count(),"equal_retained_sets":sa==sb,"complete_handover_equality":"not established by cumulative cache snapshots"}));
    }}
    println!("{}",serde_json::to_string_pretty(&json!({"snapshots":reports,"pairwise_retained_fingerprints":pairs,"method":"read-only; DefaultHasher-validated code records; SHA256 of exact little-endian program words; DSTRANS4 raw-deflate/checksum/key/magic checks; notes excludes36framing bytes; no raw code in output"}))?);
    Ok(())
}
