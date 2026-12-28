//! Audit local code archives without embedding their contents in the repository.
//! table_archive archive.code specs.txt output-directory [runtime-images|unknown-images]
use rdna::{analysis::{self, GpuLoads, Prov, ResKind}, translate::{self, ImageDim, NumClass, ResSpec, Spec, Stage}, Enc};
use std::{collections::{BTreeMap, HashMap}, path::PathBuf, hash::{Hash, Hasher}};

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert!(args.len() >= 3, "archive.code specs.txt output-directory [runtime-images|unknown-images]");
    let unknown = args.get(3).is_some_and(|s| s == "unknown-images");
    analysis::runtime_images_here(unknown || args.get(3).is_some_and(|s| s == "runtime-images"));
    let out = PathBuf::from(&args[2]);
    std::fs::create_dir_all(&out).unwrap();
    let mut specs: HashMap<u64, Vec<Spec>> = HashMap::new();
    for line in std::fs::read_to_string(&args[1]).unwrap().lines() {
        let w: Vec<_> = line.split_whitespace().collect();
        if w.first() != Some(&"K") || w.len() < 7 { continue; }
        let (Ok(h), Some(s)) = (u64::from_str_radix(w[1], 16), Spec::from_words(&w[4..w.len()-1].join(" "))) else { continue };
        let list = specs.entry(h).or_default();
        if !list.contains(&s) { list.push(s); }
    }
    let mut bytes = std::fs::read(&args[0]).unwrap();
    let raw_base = PathBuf::from(&args[0]).file_stem().and_then(|s|s.to_str()).and_then(|s|s.strip_prefix("mem-")).and_then(|s|u64::from_str_radix(s,16).ok());
    if args[0].ends_with(".bin") {
        let mut words: Vec<u32> = bytes.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())).collect();
        let code = rdna::decode_words(&words).expect("decode raw program");
        let end = code.iter().map(|i|i.pc as usize / 4 + i.len as usize).max().unwrap();
        words.truncate(end);
        let mut h = std::collections::hash_map::DefaultHasher::new(); words.hash(&mut h);
        bytes = h.finish().to_le_bytes().into_iter().chain((words.len() as u32).to_le_bytes()).chain(words.iter().flat_map(|w|w.to_le_bytes())).collect();
    }
    let (mut at, mut all, mut r128, mut tables) = (0, 0, 0, 0);
    let mut statuses = BTreeMap::<String, usize>::new();
    while at + 12 <= bytes.len() {
        let h = u64::from_le_bytes(bytes[at..at+8].try_into().unwrap());
        let n = u32::from_le_bytes(bytes[at+8..at+12].try_into().unwrap()) as usize;
        assert!(n > 0 && n <= 1<<18 && at + 12 + 4*n <= bytes.len(), "invalid archive record at {at}");
        let code: Vec<_> = bytes[at+12..at+12+4*n].chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())).collect();
        at += 12 + 4*n;
        all += 1;
        let Ok(insts) = rdna::decode_program(&code) else { continue };
        let has_r128 = insts.iter().any(|i| i.enc == Enc::Mimg && i.mimg_r128());
        if !has_r128 && !unknown { continue; }
        r128 += has_r128 as usize;
        let recorded = specs.get(&h);
        let mut fallback = Spec::compute([64,1,1]);
        fallback.user_sgprs = std::env::var("TABLE_USERS").ok().and_then(|s|s.parse().ok()).unwrap_or(32);
        fallback.code_base = raw_base.unwrap_or(0x1000);
        if insts.iter().any(|i| i.enc == Enc::Exp) {
            fallback.stage = if insts.iter().any(|i| i.enc == Enc::Exp && i.exp_target() >= 12) { Stage::Vertex } else { Stage::Fragment };
            fallback.user_base = if fallback.stage == Stage::Vertex { 8 } else { 0 };
        }
        let variants = recorded.cloned().unwrap_or_else(|| vec![fallback]);
        for (variant, mut spec) in variants.into_iter().enumerate() {
            let plan = analysis::analyze_opts(&insts, spec.user_sgprs, spec.user_base, GpuLoads::Cpu, false);
            let table = insts.iter().filter(|i| i.enc == Enc::Mimg && i.mimg_r128()).any(|i| {
                plan.inst_res.get(&i.pc).is_some_and(|&(r, _)| {
                    let r = &plan.resources[r];
                    r.kind == ResKind::ImageTable || r.dwords.iter().any(|p|matches!(p,Prov::Table(..)))
                })
            });
            let runtime = plan.resources.iter().filter(|r| r.kind == ResKind::RuntimeImage).count();
            if if unknown { runtime == 0 } else { !table } { continue; }
            tables += 1;
            let layout: Vec<_> = plan.resources.iter().enumerate().filter(|(_,r)| matches!(r.kind, ResKind::ImageTable | ResKind::RuntimeImage)).map(|(i,r)|format!("{i}:{:?}:{:?}",r.kind,r.layout)).collect();
            let status = if runtime > 0 && !plan.calls.is_empty() {
                format!("REFUSED_RUNTIME_CALLS {runtime} runtime images with {} function calls: executor safety guard",plan.calls.len())
            } else if !plan.errors.is_empty() {
                format!("REFUSED {}", plan.errors.join("; "))
            } else {
                if recorded.is_none() {
                    spec.resources = plan.resources.iter().enumerate().map(|(r,res)| match res.kind {
                        ResKind::Buffer => ResSpec::Buffer { format: 5, dst_sel: 0x204 },
                        ResKind::Sampler => ResSpec::Sampler,
                        ResKind::Global => ResSpec::Global,
                        _ => {
                            let dim = insts.iter().find(|i| i.enc == Enc::Mimg && plan.inst_res.get(&i.pc).is_some_and(|x| x.0 == r)).map_or(1,|i|i.mimg_dim());
                            ResSpec::Image { dim: match dim {0=>ImageDim::D1,2=>ImageDim::D3,3=>ImageDim::Cube,4=>ImageDim::D1Array,5=>ImageDim::D2Array,6=>ImageDim::D2Msaa,7=>ImageDim::D2MsaaArray,_=>ImageDim::D2}, class: NumClass::Float, depth: false, order: 0 }
                        }
                    }).collect();
                }
                match translate::translate(&insts, &plan, &spec) {
                    Ok(t) => {
                        let p = out.join(format!("{h:016x}-{variant}.spv"));
                        std::fs::write(&p, t.spirv.iter().flat_map(|w|w.to_le_bytes()).collect::<Vec<_>>()).unwrap();
                        format!("TRANSLATED {}",p.display())
                    },
                    Err(e) => format!("TRANSLATION_ERROR {e}"),
                }
            };
            *statuses.entry(status.split_whitespace().next().unwrap().to_owned()).or_default() += 1;
            println!("{h:016x}\t{variant}\t{}\t{}\t{status}",if recorded.is_some(){"recorded-spec"}else{"synthetic-spec"},layout.join(","));
        }
    }
    eprintln!("archive: {all} records, {r128} programs with R128, {tables} table variants: {statuses:?}");
}
