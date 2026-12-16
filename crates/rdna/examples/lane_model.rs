//! How a saved program is translated: its lane model, the reasons for it, and the SPIR-V.
//! cargo run -p rdna --example lane_model -- <shader-specs stem> <program hash> [out.spv]
//! (`<stem>.code` and `<stem>.txt`, as the runtime keeps them in its shaders folder).
use rdna::translate::{self, Spec};

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let hash = u64::from_str_radix(&args[1], 16).expect("hash");
    let store = std::fs::read(format!("{}.code", args[0])).expect("code");
    let (mut at, mut words) = (0, Vec::new());
    while at + 12 <= store.len() {
        let h = u64::from_le_bytes(store[at..at + 8].try_into().unwrap());
        let n = u32::from_le_bytes(store[at + 8..at + 12].try_into().unwrap()) as usize;
        if h == hash {
            words = store[at + 12..at + 12 + 4 * n].chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            break;
        }
        at += 12 + 4 * n;
    }
    let code = rdna::decode_program(&words).expect("decode");
    let text = std::fs::read_to_string(format!("{}.txt", args[0])).expect("specs");
    let line = text.lines().find(|l| l.contains(&args[1])).expect("spec");
    let t: Vec<_> = line.split_whitespace().collect();
    let from = t.iter().position(|w| *w == "s1").unwrap();
    let spec = Spec::from_words(&t[from..t.len() - 1].join(" ")).expect("spec words");
    translate::set_buffer_int64_atomics(true);
    translate::set_float64(true);
    println!("{} instructions; {:?} {:?} wave64 {} sg64 {}", code.len(), spec.stage, spec.cs_local_size, spec.wave64, spec.wave_sg64);
    println!("{}", translate::lockstep_census(&spec, &code));
    let plan = rdna::analysis::analyze_opts(&code, spec.user_sgprs, spec.user_base, true, false);
    let out = translate::translate(&code, &plan, &spec).expect("translate");
    println!("lockstep {} wave masks {}", out.lockstep, out.wave_masks);
    for w in &out.warnings {
        println!("{w}");
    }
    if let Some(f) = args.get(2) {
        std::fs::write(f, out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    }
}
