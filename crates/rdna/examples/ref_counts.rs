//! Read-only sampling census for saved shader stores and raw instruction captures.
use std::{collections::HashSet, hash::{Hash, Hasher}};

fn hash(words: &[u32]) -> u64 {
    let mut h=std::collections::hash_map::DefaultHasher::new();
    words.hash(&mut h); h.finish()
}
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())).collect()
}
fn main() -> Result<(),Box<dyn std::error::Error>> {
    let mut seen=HashSet::new();
    let (mut records,mut programs,mut samples)=(0u64,0u64,0u64);
    println!("hash\tpc\topcode\tunrm\tsampler_sgpr\timage_sgpr\tsource");
    for path in std::env::args().skip(1) {
        let bytes=std::fs::read(&path)?;
        let mut at=0;
        while at<bytes.len() {
            let raw=path.ends_with(".bin");
            let (h,code)=if raw {
                if bytes.len()%4!=0 {return Err(format!("unaligned raw capture: {path}").into());}
                at=bytes.len();let w=words(&bytes);(hash(&w),w)
            } else {
                let head=bytes.get(at..at+12).ok_or("truncated saved-code header")?;
                let h=u64::from_le_bytes(head[..8].try_into()?);
                let n=u32::from_le_bytes(head[8..].try_into()?) as usize;
                let end=at.checked_add(12).and_then(|a|a.checked_add(n.checked_mul(4)?)).ok_or("code size overflow")?;
                let w=words(bytes.get(at+12..end).ok_or("truncated saved program")?);at=end;
                if hash(&w)!=h {return Err(format!("saved-code hash mismatch: {path}").into());}
                (h,w)
            };
            records+=1;
            if !seen.insert(h) {continue;}
            let insts=rdna::decode_program(&code).map_err(|e|format!("decode {h:016x}: {e:?}"))?;
            programs+=1;
            for i in insts {
                let Some(name)=i.base_name() else {continue};
                if !name.starts_with("image_sample") && !name.starts_with("image_gather") {continue;}
                samples+=1;
                println!("{h:016x}\t{:x}\t{name}\t{}\t{}\t{}\t{path}",i.pc,i.mimg_unorm() as u8,i.mimg_ssamp(),i.mimg_srsrc());
            }
        }
    }
    eprintln!("records={records} unique_programs={programs} sample_instructions={samples}");
    Ok(())
}
